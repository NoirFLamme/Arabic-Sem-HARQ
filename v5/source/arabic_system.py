import math,re
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSeq2SeqLM,T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from stable_codec import StableCodec
from core import RicianChannel,combine,FeatureDistortionEstimator,threshold_feedback,fir,plan_next,stopping

BASE='UBC-NLP/AraT5v2-base-1024'

def auxiliary_labels(texts,device):
    # Explicit weak labels for the Arabic adaptation, not vehicle task labels.
    number=[int(bool(re.search(r'\d',t))) for t in texts]
    negation=[int(bool(re.search(r'\b(?:لا|لم|لن|ليس|ليست|غير|بدون)\b',t))) for t in texts]
    return torch.tensor(number,device=device),torch.tensor(negation,device=device)

class ArabicSystem(nn.Module):
    def __init__(self,parent,device,max_tokens=96):
        import json
        from pathlib import Path
        super().__init__();parent=Path(parent);self.device=device;self.max_tokens=max_tokens
        cfg=json.loads((parent/'run_config.json').read_text())['configuration'];env=json.loads((parent/'environment.json').read_text())
        self.tokenizer=T5Tokenizer.from_pretrained(parent/'tokenizer')
        base=AutoModelForSeq2SeqLM.from_pretrained(BASE,revision=env['base_revision'])
        self.language=PeftModel.from_pretrained(base,parent/'adapter_best',is_trainable=True)
        self.language.config.use_cache=False
        self.codec=StableCodec(base.config.d_model,cfg['latent'])
        self.codec.load_state_dict(torch.load(parent/'codec_best.pt',map_location='cpu',weights_only=True))
        self.real_dim=cfg['latent'];self.complex_dim=self.real_dim//2
        self.fde=FeatureDistortionEstimator(self.real_dim)
        self.number=nn.Linear(base.config.d_model,2);self.negation=nn.Linear(base.config.d_model,2)
        self.channel=RicianChannel();self.register_buffer('importance',torch.zeros(max_tokens*self.complex_dim))
        self.task_weights=[1.,.125,.125];self.to(device)
    def batch(self,texts):
        encoded=self.tokenizer(texts,return_tensors='pt',padding=True,truncation=False).to(self.device)
        if encoded['input_ids'].shape[1]>self.max_tokens:raise ValueError('Sentence exceeds the declared token limit')
        return encoded['input_ids'],encoded['attention_mask']
    def encode(self,x,a):
        h=self.language.get_encoder()(input_ids=x,attention_mask=a).last_hidden_state
        return self.codec.compress(h)
    def restore(self,symbols,available,a):
        b,t=a.shape
        r=torch.view_as_real(symbols).reshape(b,t,self.real_dim)
        m=available.repeat_interleave(2,-1).reshape_as(r)
        return self.codec.decode(r,m,a),r,m
    def receiver_predictions(self,h,a,token_limit=12,with_grad=False):
        """Receiver-only probabilities: generated prefixes, never the reference.
        Reconstruction utility uses mean own-predicted token probability (an
        Arabic sequence adaptation of the paper's class-prediction score).
        Entropy is averaged over up to 12 generated tokens plus two auxiliaries.
        """
        was=self.language.training;self.language.eval()
        with torch.no_grad():
            ids=self.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h),attention_mask=a,
                max_new_tokens=token_limit,do_sample=False,num_beams=1,use_cache=True)
        try:
            if ids.shape[1]<2:raise RuntimeError('No receiver prediction tokens')
            with torch.set_grad_enabled(with_grad):
                out=self.language(encoder_outputs=BaseModelOutput(last_hidden_state=h),attention_mask=a,
                    decoder_input_ids=ids[:,:-1],use_cache=False)
                logits=out.logits.float();prob=logits.softmax(-1)
                valid=ids[:,1:]!=self.tokenizer.pad_token_id
                own=prob.gather(-1,ids[:,1:,None]).squeeze(-1)
                score=(own*valid).sum(-1)/valid.sum(-1).clamp_min(1)
                rec_entropy=(-(prob*prob.clamp_min(1e-12).log()).sum(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
                pooled=(h*a[:,:,None]).sum(1)/a.sum(1)[:,None].clamp_min(1)
                pn=self.number(pooled).softmax(-1);pg=self.negation(pooled).softmax(-1)
                ent=(rec_entropy-(pn*pn.clamp_min(1e-12).log()).sum(-1)-(pg*pg.clamp_min(1e-12).log()).sum(-1))/3
                scores=[score,pn.max(-1).values,pg.max(-1).values]
                return scores,ent,(pn,pg)
        finally:self.language.train(was)
    def rollout(self,z,a,snr_db,full=False,max_rounds=2,threshold=.5,tau=1.,seed=42,adaptive=True,snr_mode='per_symbol'):
        b,t,_=z.shape;n=t*self.complex_dim
        symbols=torch.view_as_complex(z.reshape(b,t,self.complex_dim,2).contiguous()).reshape(b,n)
        valid=a.bool().repeat_interleave(self.complex_dim,-1)
        # B(CSI) is an explicit adaptation, since the paper does not supply an
        # executable bandwidth-to-CSI schedule. Full Stage 2 always transmits all.
        fraction=1. if full else (.25 if snr_db<0 else (.5 if snr_db<6 else .75))
        budgets=(valid.sum(-1).float()*fraction).ceil().long().clamp_min(1)
        ranking=self.importance[:n].argsort(descending=True)[None].expand(b,-1)
        sent=torch.zeros_like(valid);request=torch.zeros_like(valid);observations=[];active=torch.ones(b,dtype=torch.bool,device=z.device)
        effective_snr=torch.zeros(b,device=z.device);data_uses=torch.zeros(b,device=z.device);feedback_bits=torch.zeros(b,device=z.device)
        manifest_bits=torch.zeros(b,device=z.device);trace=[]
        gen=torch.Generator(device=z.device);gen.manual_seed(seed)
        for round_id in range(max_rounds+1):
            chosen=plan_next(request,sent,ranking,budgets,valid)&active[:,None]
            if not chosen.any():break
            selected_st=chosen.to(z.dtype)
            if round_id>0:
                # Hard forward scheduling, feedback gradients through actual
                # selected repair transmissions. Quota and incremental sorting
                # remain discrete; FDE calibration supplies other gradients.
                soft=request_st*chosen*sent
                selected_st=selected_st+soft-soft.detach()
            o=self.channel(symbols,selected_st,snr_db,generator=gen)
            observations.append(o);sent=sent|chosen
            data_uses=data_uses+chosen.sum(-1);manifest_bits=manifest_bits+32*(chosen.any(-1))
            # Receiver receives only physical observations, masks, manifest and CSI.
            estimate,available,_=combine(observations)
            h,r,m=self.restore(estimate,available,a)
            conf=self.fde(r,m)
            distortion=1-conf.reshape(b,t,self.complex_dim,2).mean(-1)
            request_st=threshold_feedback(distortion,threshold,tau,self.training,generator=gen).reshape(b,n)
            request=(request_st.detach()>=.5)&sent
            if adaptive:_,uncertainty,_=self.receiver_predictions(h.detach(),a,with_grad=False)
            else:uncertainty=torch.zeros(b,device=z.device)
            energy=(o['h'].abs().square()*chosen).sum(-1)
            if snr_mode=='per_symbol':energy=energy/chosen.sum(-1).clamp_min(1)
            elif snr_mode!='paper_sum':raise ValueError('Unknown SNR interpretation')
            effective_snr=effective_snr+2*self.channel.power/o['noise_power']*energy
            maxent=(math.log(self.language.config.vocab_size)+math.log(2)*2)/3
            ack=stopping(effective_snr,uncertainty,max_snr_linear=10**(.1)*(1+maxent)) if adaptive else torch.zeros_like(active)
            if round_id<max_rounds:feedback_bits=feedback_bits+sent.sum(-1)*active
            trace.append({'round':round_id,'selected':chosen.sum(-1).detach().cpu().tolist(),
                'requested':request.sum(-1).detach().cpu().tolist(),'ack':ack.detach().cpu().tolist()})
            active=active&~ack
            if not active.any():break
        return {'restored':h,'recovered':r,'available':m,'trace':trace,
                'data_channel_uses':data_uses,'feedback_bits':feedback_bits,'gain_manifest_bits':manifest_bits,
                'effective_snr':effective_snr,'sent':sent,'rounds':len(observations)}
    def training_loss(self,texts,snr_db,full=False,seed=42,tau=1.,snr_mode='per_symbol'):
        x,a=self.batch(texts);z=self.encode(x,a)
        result=self.rollout(z,a,snr_db,full=full,seed=seed,tau=tau,snr_mode=snr_mode)
        labels=x.masked_fill(~a.bool(),-100)
        ce=self.language(encoder_outputs=BaseModelOutput(last_hidden_state=result['restored']),attention_mask=a,labels=labels,use_cache=False).loss
        pooled=(result['restored']*a[:,:,None]).sum(1)/a.sum(1)[:,None]
        num,neg=auxiliary_labels(texts,self.device)
        task=ce+.125*F.cross_entropy(self.number(pooled),num)+.125*F.cross_entropy(self.negation(pooled),neg)
        fde,metrics=self.fde.objective(z,result['recovered'],result['available'],a.bool())
        loss=task+.2*fde
        return loss,{'task_loss':float(task.detach()),'fde_loss':float(fde.detach()),'rounds':result['rounds'],**{k:float(v) for k,v in metrics.items()}}
    def fde_training_loss(self,texts,snr_db,seed=42):
        x,a=self.batch(texts)
        with torch.no_grad():z=self.encode(x,a)
        # The encoder/decoder stay frozen. FDE feedback still lies on a
        # differentiable repair path, so MI/MSE can train its distortion head
        # through subsequent physical observations, not just its critic.
        result=self.rollout(z.detach(),a,snr_db,full=True,seed=seed,adaptive=False)
        loss,metrics=self.fde.objective(z.detach(),result['recovered'],result['available'],a.bool())
        return loss,{k:float(v) for k,v in metrics.items()}
    def learn_importance(self,text_batches,snr_db=0.,snr_mode='per_symbol'):
        self.eval();total=torch.zeros_like(self.importance);count=torch.zeros_like(self.importance)
        for j,texts in enumerate(text_batches):
            x,a=self.batch(texts)
            with torch.no_grad():z=self.encode(x,a)
            z=z.detach().requires_grad_(True)
            result=self.rollout(z,a,snr_db,full=True,seed=18000+j,snr_mode=snr_mode)
            scores,_,_=self.receiver_predictions(result['restored'],a,with_grad=True)
            grad=fir(scores,z,self.task_weights)
            # Pair real/imaginary signed derivatives to rank complex channel units.
            grad=grad.reshape(z.shape[0],z.shape[1],self.complex_dim,2).sum(-1).reshape(z.shape[0],-1)
            mask=a.bool().repeat_interleave(self.complex_dim,-1)
            n=grad.shape[-1];total[:n]+=(grad*mask).sum(0);count[:n]+=mask.sum(0)
        self.importance.copy_(total/count.clamp_min(1));return self.importance
    def component_state(self):
        return {'language_adapter':get_peft_model_state_dict(self.language), 'codec':self.codec.state_dict(),
                'fde':self.fde.state_dict(),'number':self.number.state_dict(),'negation':self.negation.state_dict(),
                'importance':self.importance.detach().cpu()}
    def load_components(self,s):
        set_peft_model_state_dict(self.language,s['language_adapter'])
        for name in ['codec','fde','number','negation']:getattr(self,name).load_state_dict(s[name])
        self.importance.copy_(s['importance'].to(self.device))
