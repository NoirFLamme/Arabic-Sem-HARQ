"""V5 receiver-driven FDE/FIR HARQ with entropy/SNR stopping, not CRC.

Gate Eq19/21 is adapted to raw Arabic token-posterior entropy. Eq20 supports
the printed vector sum and an explicitly different per-symbol sensitivity mode.
The V4 text model, trained residual FDE/FIR and physical copy budgets are reused.
Consequently this is not the full vehicle-image multitask training reproduction.
"""
import math
import torch
from transformers.modeling_outputs import BaseModelOutput
from selective_harq import SelectiveHarqSession
from harq_protocol import frame_schedule
from receiver import posterior
from selective_channel import stable_top_mask,select_features,sender_selection,mask_to_hex,mask_from_hex
from entropy_channel import EntropyChannel
from entropy_gate import GateConfig,predictive_entropy,stop_decision

METHODS=('fde_fir','analytic_fir','fde_uniform','whole')


class EntropyHarqSession(SelectiveHarqSession):
    def __init__(self,*args,gate_config=GateConfig(),**kwargs):
        super().__init__(*args,**kwargs);self.gate_config=gate_config
        self.vocabulary_size=int(self.model.language.config.vocab_size)

    @torch.inference_mode()
    def prepare(self,texts):
        tokens,attention=self.model.batch(texts)
        return self.model.encode(tokens,attention),attention

    @torch.inference_mode()
    def receive(self,z,attention,snr_db,seeds,packet_loss=.3,max_rounds=3,method='fde_fir',collect_all_rounds=False):
        if method not in METHODS or len(z)!=len(seeds):raise ValueError('Invalid entropy-HARQ request')
        schedule=frame_schedule(snr_db,max_rounds);channel=EntropyChannel(z,attention,snr_db,seeds,packet_loss)
        valid=channel.valid;sent=torch.zeros_like(valid);active=torch.ones(len(z),device=z.device,dtype=torch.bool)
        importance=self.importance[None,None,:].expand_as(valid)
        if method=='fde_uniform':
            nonsemantic=torch.rand(64,generator=torch.Generator().manual_seed(13579)).to(z.device)
            importance=nonsemantic[None,None,:].expand_as(valid)
        risk=torch.ones_like(valid,dtype=z.dtype);request=torch.zeros_like(valid)
        pending_repair=torch.zeros_like(valid);pending_fallback=torch.zeros_like(valid)
        candidates=['']*len(z);uncertainty=torch.full((len(z),),math.log(self.vocabulary_size),device=z.device,dtype=torch.float64)
        entropy_steps=torch.zeros(len(z),device=z.device,dtype=torch.long)
        rows=[{'method':'v5_'+method,'reconstruction':'','candidate_reconstruction':'',
            'criterion_met':False,'delivery_verified':None,'crc_accepted':None,'status':'NACK_LIMIT_REACHED',
            'decision_rule':'SemHARQ Eq19 entropy/SNR; no CRC in neural decision','calibration_trace_only':collect_all_rounds,
            'snr_mode':self.gate_config.snr_mode,'theta0_db':self.gate_config.theta0_db,'vocabulary_size':self.vocabulary_size,
            'data_complex_channel_uses':0,'physical_transmissions':0,'received_transmissions':0,'erased_transmissions':0,
            'rounds':0,'decoder_rounds':0,'feedback_bits':0,'feedback_mask_bits':0,'crc_manifest_bits':0,
            'gain_manifest_bits':0,'forward_control_bits':0,'retransmission_requests':0,'retransmitted_frames':0,
            'packet_loss_probability':packet_loss,'trace':[],'frame_trace':[],'feature_selection_active':method!='whole',
            'fde_active':method in ('fde_fir','fde_uniform'),'fir_active':method in ('fde_fir','analytic_fir'),
            'valid_complex_features':int(valid[i].sum()),'maximum_rounds':max_rounds,
            'reconstruction_validity_guard':'one received frame and a nonempty decoded candidate'} for i in range(len(z))]
        for round_index,copies in enumerate(schedule):
            fraction=self.initial_fraction if round_index==0 else self.capacity_fraction
            capacity=(valid.flatten(1).sum(-1)*fraction).ceil().long()
            if method=='whole':
                chosen=valid.clone();new=chosen&~sent;repair=chosen&sent;fallback=torch.zeros_like(chosen)
            elif round_index==0:
                chosen=stable_top_mask(importance,valid,capacity);new=chosen.clone();repair=fallback=torch.zeros_like(chosen)
            else:
                chosen=sender_selection(request,sent,valid,importance,capacity)
                new=chosen&~sent;repair=pending_repair;fallback=pending_fallback
            chosen&=active[:,None,None];part=channel.send(chosen,copies,active);sent|=chosen
            num,precision=channel.statistics();q=posterior(num,precision,self.mean,self.variance)
            recovered=self.receiver(q,precision,attention)
            if method=='analytic_fir':
                pv=(1/(1+precision*self.variance)).reshape(*precision.shape[:2],64,2).mean(-1)
                risk=(-.1/pv.clamp_min(1e-8)).exp()
            elif method!='whole':risk=self.fde(recovered,q,precision,self.mean,self.variance)
            risk=torch.where((precision.reshape(*precision.shape[:2],64,2).sum(-1)==0)&sent,torch.ones_like(risk),risk)
            indices=[i for i,c in enumerate(part) if bool(active[i]) and c['received_transmissions']>0]
            if indices:
                idx=torch.tensor(indices,device=z.device);r=recovered[idx];a=attention[idx]
                hidden=self.model.codec.decode(r,torch.ones_like(r),a)
                generated=self.model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),attention_mask=a,
                    max_new_tokens=self.model.max_tokens+16,num_beams=1,do_sample=False,use_cache=True,
                    return_dict_in_generate=True,output_logits=True)
                h,steps,v= predictive_entropy(generated.sequences,generated.logits,
                    self.model.tokenizer.pad_token_id,self.model.tokenizer.eos_token_id)
                if v!=self.vocabulary_size:raise ValueError('Vocabulary size differs from receiver logits')
                for j,i in enumerate(indices):
                    candidates[i]=self.model.tokenizer.decode(generated.sequences[j],skip_special_tokens=True)
                    uncertainty[i]=h[j];entropy_steps[i]=steps[j];rows[i]['decoder_rounds']+=1
                del generated
            gamma=channel.snr_sum if self.gate_config.snr_mode=='paper_sum' else channel.snr_mean
            eligible=torch.tensor([bool(row['received_transmissions']+c['received_transmissions']) and bool(t.strip())
                for row,c,t in zip(rows,part,candidates)],device=z.device)
            passed,threshold,inequality=stop_decision(gamma,uncertainty,self.vocabulary_size,eligible,self.gate_config)
            if round_index+1<len(schedule) and method!='whole':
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
                ack=bool(passed[i]) and not collect_all_rounds;retry=not ack and round_index+1<len(schedule)
                mask_bits=int(valid[i].sum()) if retry and method!='whole' else 0
                row['feedback_bits']+=mask_bits;row['feedback_mask_bits']+=mask_bits
                if retry:row['retransmission_requests']+=1
                row['trace'].append({'round':round_index+1,'frames_this_round':copies,'features_per_frame':cost['features_per_frame'],
                    'threshold_repair_features':int(repair[i].sum()),'new_features':int(new[i].sum()),
                    'fallback_recheck_features':int(fallback[i].sum()),'unique_features_sent':int(sent[i].sum()),
                    'received_this_round':cost['received_transmissions'],'lost_this_round':cost['erased_transmissions'],
                    'cumulative_frames':row['physical_transmissions'],'cumulative_received':row['received_transmissions'],
                    'cumulative_lost':row['erased_transmissions'],'data_complex_channel_uses':cost['data_complex_channel_uses'],
                    'cumulative_data_complex_channel_uses':row['data_complex_channel_uses'],
                    'uncertainty_nats':float(uncertainty[i]),'entropy_steps':int(entropy_steps[i]),
                    'candidate_reconstruction':candidates[i],'would_meet_unforced_criterion':bool(passed[i]),
                    'combined_snr_linear':float(gamma[i]),'combined_snr_sum':cost['combined_snr_sum'],
                    'combined_snr_mean':cost['combined_snr_mean'],'threshold_linear':float(threshold[i]),
                    'inequality_met':bool(inequality[i]),'candidate_valid':bool(eligible[i]),
                    'feedback':'ACK' if ack else 'NACK','retry_triggered':retry,'request_mask_bits':mask_bits,
                    'requested_repair_mask_hex_next':mask_to_hex(next_request[i],valid[i]) if mask_bits else '',
                    'selected_mask_hex':mask_to_hex(chosen[i],valid[i]),'frames':cost['frames']})
                row.update(reconstruction=candidates[i],candidate_reconstruction=candidates[i],criterion_met=ack,
                    status='ACK_CRITERION_MET' if ack else 'NACK_LIMIT_REACHED',
                    uncertainty_nats=float(uncertainty[i]),combined_snr_linear=float(gamma[i]),threshold_linear=float(threshold[i]))
                active[i]=retry
            request=torch.zeros_like(valid)
            for i in range(len(z)):
                if bool(active[i]) and method!='whole':
                    request[i]=mask_from_hex(rows[i]['trace'][-1]['requested_repair_mask_hex_next'],valid[i])
            pending_repair=next_repair;pending_fallback=next_fallback
            if not active.any():break
        return rows
