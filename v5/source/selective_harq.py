"""Receiver-driven FDE/FIR selection with CRC acceptance and soft combining.
Sender sees a serialized binary repair mask and shared FIR, not float risk.
Clean text and reference-based scores never enter selection or stop decisions.
"""
import torch
from transformers.modeling_outputs import BaseModelOutput
from receiver import Receiver,posterior
from harq_protocol import text_crc,frame_schedule
from selective_channel import SelectiveChannel,select_features,sender_selection,stable_top_mask,mask_to_hex,mask_from_hex
from selective_fde import SelectiveFDE

NEURAL_METHODS=('selective_fde_fir','selective_analytic_fir','selective_fde_uniform','whole_copy_crc_control')


class SelectiveHarqSession:
    def __init__(self,model,receiver_state,selective_state,initial_fraction=.75,capacity_fraction=.75,risk_threshold=.5):
        self.model=model;self.mean,self.variance=[receiver_state[k].to(model.device) for k in ('mean','variance')]
        self.receiver=Receiver(self.mean,self.variance).to(model.device)
        self.receiver.load_state_dict(receiver_state['receiver']);self.receiver.eval().requires_grad_(False)
        self.fde=SelectiveFDE().to(model.device);self.fde.load_state_dict(selective_state['fde']);self.fde.eval().requires_grad_(False)
        self.importance=selective_state['importance'].to(model.device)
        self.initial_fraction,self.capacity_fraction,self.risk_threshold=initial_fraction,capacity_fraction,risk_threshold

    @torch.inference_mode()
    def prepare(self,texts):
        tokens,a=self.model.batch(texts)
        return self.model.encode(tokens,a),a,[text_crc(t) for t in texts]

    @torch.inference_mode()
    def receive(self,z,attention,expected_crcs,snr_db,seeds,packet_loss=.3,max_rounds=3,method='selective_fde_fir'):
        if method not in NEURAL_METHODS or len(z)!=len(expected_crcs):raise ValueError('Invalid HARQ request')
        schedule=frame_schedule(snr_db,max_rounds);channel=SelectiveChannel(z,attention,snr_db,seeds,packet_loss)
        valid=channel.valid;sent=torch.zeros_like(valid);active=torch.ones(len(z),device=z.device,dtype=torch.bool)
        importance=self.importance[None,None,:].expand_as(valid)
        if method=='selective_fde_uniform':
            uniform=torch.rand(64,generator=torch.Generator().manual_seed(13579)).to(z.device)
            importance=uniform[None,None,:].expand_as(valid)
        risk=torch.ones_like(valid,dtype=z.dtype);request=torch.zeros_like(valid)
        pending_repair=torch.zeros_like(valid);pending_fallback=torch.zeros_like(valid);candidates=['']*len(z)
        rows=[{'method':method,'reconstruction':'','candidate_reconstruction':'','accepted_reconstruction':'',
            'delivery_verified':False,'crc_accepted':False,'status':'RETRY_LIMIT_REACHED',
            'data_complex_channel_uses':0,'physical_transmissions':0,'received_transmissions':0,'erased_transmissions':0,
            'rounds':0,'decoder_rounds':0,'feedback_bits':0,'feedback_mask_bits':0,'crc_manifest_bits':32,
            'gain_manifest_bits':0,'forward_control_bits':32,'retransmission_requests':0,'retransmitted_frames':0,
            'packet_loss_probability':packet_loss,'trace':[],'frame_trace':[],'feature_selection_active':method!='whole_copy_crc_control',
            'fde_active':method in ('selective_fde_fir','selective_fde_uniform'),
            'fir_active':method in ('selective_fde_fir','selective_analytic_fir'),
            'valid_complex_features':int(valid[i].sum()),'maximum_rounds':max_rounds} for i in range(len(z))]
        for round_index,copies in enumerate(schedule):
            fraction=self.initial_fraction if round_index==0 else self.capacity_fraction
            capacity=(valid.flatten(1).sum(-1)*fraction).ceil().long()
            if method=='whole_copy_crc_control':
                chosen=valid.clone();new=chosen&~sent;repair=chosen&sent;fallback=torch.zeros_like(chosen)
            elif round_index==0:
                chosen=stable_top_mask(importance,valid,capacity);new=chosen.clone();repair=fallback=torch.zeros_like(chosen)
            else:
                chosen=sender_selection(request,sent,valid,importance,capacity)
                new=chosen&~sent;repair=pending_repair;fallback=pending_fallback
            chosen&=active[:,None,None];part=channel.send(chosen,copies,active);sent|=chosen
            num,p=channel.statistics();q=posterior(num,p,self.mean,self.variance);recovered=self.receiver(q,p,attention)
            if method=='selective_analytic_fir':
                pv=(1/(1+p*self.variance)).reshape(*p.shape[:2],64,2).mean(-1);risk=(-.1/pv.clamp_min(1e-8)).exp()
            elif method!='whole_copy_crc_control':risk=self.fde(recovered,q,p,self.mean,self.variance)
            risk=torch.where((p.reshape(*p.shape[:2],64,2).sum(-1)==0)&sent,torch.ones_like(risk),risk)
            indices=[i for i,c in enumerate(part) if bool(active[i]) and c['received_transmissions']>0]
            if indices:
                idx=torch.tensor(indices,device=z.device);r=recovered[idx];a=attention[idx]
                h=self.model.codec.decode(r,torch.ones_like(r),a)
                ids=self.model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h),attention_mask=a,
                    max_new_tokens=self.model.max_tokens+16,num_beams=1,do_sample=False,use_cache=True)
                for j,i in enumerate(indices):
                    candidates[i]=self.model.tokenizer.decode(ids[j],skip_special_tokens=True);rows[i]['decoder_rounds']+=1
            if round_index+1<len(schedule) and method!='whole_copy_crc_control':
                cap=(valid.flatten(1).sum(-1)*self.capacity_fraction).ceil().long()
                next_choice,next_repair,_,next_fallback=select_features(sent,valid,risk,importance,cap,self.risk_threshold)
                next_request=next_choice&sent
            else:next_request=next_repair=next_fallback=torch.zeros_like(valid)
            for i,row in enumerate(rows):
                if not bool(active[i]):continue
                cost=part[i];row['rounds']+=1
                for key in ('data_complex_channel_uses','physical_transmissions','received_transmissions','erased_transmissions'):row[key]+=cost[key]
                row['frame_trace']+=cost['frames'];row['gain_manifest_bits']+=32;row['forward_control_bits']+=32;row['feedback_bits']+=1
                if round_index:row['retransmitted_frames']+=copies
                passed=bool(row['received_transmissions'] and candidates[i] and text_crc(candidates[i])==expected_crcs[i])
                retry=not passed and round_index+1<len(schedule)
                mask_bits=int(valid[i].sum()) if retry and method!='whole_copy_crc_control' else 0
                row['feedback_bits']+=mask_bits;row['feedback_mask_bits']+=mask_bits
                if retry:row['retransmission_requests']+=1
                row['trace'].append({'round':round_index+1,'frames_this_round':copies,'features_per_frame':cost['features_per_frame'],
                    'threshold_repair_features':int(repair[i].sum()),'new_features':int(new[i].sum()),'fallback_recheck_features':int(fallback[i].sum()),
                    'unique_features_sent':int(sent[i].sum()),'received_this_round':cost['received_transmissions'],'lost_this_round':cost['erased_transmissions'],
                    'cumulative_frames':row['physical_transmissions'],'cumulative_received':row['received_transmissions'],'cumulative_lost':row['erased_transmissions'],
                    'data_complex_channel_uses':cost['data_complex_channel_uses'],'cumulative_data_complex_channel_uses':row['data_complex_channel_uses'],
                    'feedback':'ACK' if passed else 'NACK','retry_triggered':retry,'request_mask_bits':mask_bits,
                    'requested_repair_mask_hex_next':mask_to_hex(next_request[i],valid[i]) if mask_bits else '',
                    'selected_mask_hex':mask_to_hex(chosen[i],valid[i])})
                row.update(reconstruction=candidates[i],candidate_reconstruction=candidates[i],accepted_reconstruction=candidates[i] if passed else '',
                    delivery_verified=passed,crc_accepted=passed,status='ACK_ACCEPTED' if passed else 'RETRY_LIMIT_REACHED')
                active[i]=retry
            request=torch.zeros_like(valid)
            for i in range(len(z)):
                if bool(active[i]) and method!='whole_copy_crc_control':
                    request[i]=mask_from_hex(rows[i]['trace'][-1]['requested_repair_mask_hex_next'],valid[i])
            pending_repair=next_repair;pending_fallback=next_fallback
            if not active.any():break
        return rows
