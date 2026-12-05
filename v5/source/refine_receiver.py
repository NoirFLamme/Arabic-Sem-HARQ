"""Decoder-guided receiver-only training; parent model stays byte-identical."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json,random,time
from pathlib import Path
import torch
from transformers.modeling_outputs import BaseModelOutput
from experiment import load_model,padded,dump,sha,evaluate
from receiver import Receiver,observe,posterior

@torch.no_grad()
def validation_ce(model,receiver,cache,mean,var,scores):
    receiver.eval();losses=[]
    for snr in [-6.,0.,6.]:
        for start in range(0,12,4):
            z,h,a,labels=padded(cache,list(range(start,start+4)),model.device)
            num,p,_=observe(z,a,snr,torch.Generator(device=model.device).manual_seed(11200+start),rounds=3,scores=scores)
            pred=receiver(posterior(num,p,mean,var),p,a)
            restored=model.codec.decode(pred,torch.ones_like(pred),a)
            ce=model.language(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,labels=labels,use_cache=False).loss
            losses.append(float(ce))
    return sum(losses)/len(losses)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--mse-run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--base-path',type=Path);ap.add_argument('--steps',type=int,default=100);args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(8107);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    model=load_model(args.parent,args.source,device,args.base_path)
    model.language.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.eval();model.requires_grad_(False)
    hashes={n:sha(args.parent/n) for n in ['codec_best.pt','adapter_best/adapter_model.safetensors']}
    train=torch.load(args.mse_run/'train_features.pt',map_location='cpu',weights_only=True)
    val=torch.load(args.mse_run/'validation_features.pt',map_location='cpu',weights_only=True)
    state=torch.load(args.mse_run/'receiver_best.pt',map_location=device,weights_only=True)
    mean,var,scores=[state[k].to(device) for k in ['mean','variance','scores']]
    receiver=Receiver(mean,var).to(device);receiver.load_state_dict(state['receiver'])
    opt=torch.optim.AdamW(receiver.parameters(),lr=1e-4,weight_decay=.01)
    rng=random.Random(8107);start=0;best=float('inf');history=[]
    config={'steps':args.steps,'train':len(train),'validation':len(val),'selection':'mean teacher-forced CE on first 12 development sentences at all 3 SNRs',
        'test_read':False,'parent_hashes':hashes,'initial_receiver_sha256':sha(args.mse_run/'receiver_best.pt'),
        'source_sha256':sha(Path(__file__)),'batch':2,'lr':1e-4}
    dump(out/'configuration.json',config)
    if (out/'last.pt').is_file():
        last=torch.load(out/'last.pt',map_location=device,weights_only=True)
        receiver.load_state_dict(last['receiver']);opt.load_state_dict(last['optimizer']);start=last['step'];best=last['best'];rng.setstate(last['rng']);history=last['history']
        if 'torch_rng' in last:torch.set_rng_state(last['torch_rng'].cpu())
    else:
        best=validation_ce(model,receiver,val,mean,var,scores)
        history.append({'step':0,'validation_ce':best});torch.save({**state,'ce_step':0},out/'receiver_best.pt')
        print('INITIAL CE',best,flush=True)
    started=time.time()
    for step in range(start,args.steps):
        receiver.train();z,h,a,labels=padded(train,rng.sample(range(len(train)),2),device)
        snr=[6.,0.,-6.][step%3]
        num,p,_=observe(z,a,snr,torch.Generator(device=device).manual_seed(810700+step),rounds=3,scores=scores)
        pred=receiver(posterior(num,p,mean,var),p,a)
        restored=model.codec.decode(pred,torch.ones_like(pred),a)
        ce=model.language(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,labels=labels,use_cache=False).loss
        mse=((((pred-z)/var.sqrt()).square().mean(-1))*a).sum()/a.sum()
        loss=ce+.1*mse
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters(),1.,error_if_nonfinite=True);opt.step()
        assert all(p.grad is None for p in model.parameters())
        print('CE RECEIVER',step+1,'/',args.steps,'loss',round(float(loss.detach()),5),'seconds',round(time.time()-started),flush=True)
        if (step+1)%10==0 or step+1==args.steps:
            v=validation_ce(model,receiver,val,mean,var,scores)
            history.append({'step':step+1,'train_ce':float(ce.detach()),'validation_ce':v})
            if v<best:
                best=v;torch.save({'receiver':receiver.state_dict(),'mean':mean,'variance':var,'scores':scores,'ce_step':step+1},out/'receiver_best.pt')
            torch.save({'receiver':receiver.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'best':best,'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'history':history},out/'last.pt')
            dump(out/'history.json',history);print('VALIDATION CE',step+1,v,'best',best,flush=True)
    receiver.load_state_dict(torch.load(out/'receiver_best.pt',map_location=device,weights_only=True)['receiver'])
    summary=evaluate(model,receiver,val,mean,var,scores,out,16,methods=['denoiser_full3'])
    assert hashes=={n:sha(args.parent/n) for n in hashes}
    dump(out/'RUN_FINISHED.json',{'execution_finished':True,'test_read':False,'parent_unchanged':True,'best_validation_ce':best,
        'quality_gate_all_snr_chrf80':len(summary)==3 and min(r['chrf'] for r in summary)>=80,'summary':summary})
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
