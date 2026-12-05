"""Fit FDE and prediction-gradient FIR on TRAIN; validation selects checkpoint.
The saved full-feature Arabic receiver/backbone/codec remain frozen. No test
split is read, and no vehicle multitask E2E reproduction is claimed.
"""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,hashlib,json,random,time
from pathlib import Path
import torch
from transformers.modeling_outputs import BaseModelOutput
from experiment import development,load_model,dump,sha
from receiver import Receiver,posterior
from selective_channel import SelectiveChannel,stable_top_mask
from selective_fde import SelectiveFDE


def record_key(row):return hashlib.sha256((str(row['article_id'])+'\0'+' '.join(row['text'].split())).encode()).hexdigest()[:20]


def pack(cache,indices,device):
    chosen=[cache[i] for i in indices];length=max(len(r['tokens']) for r in chosen)
    z=torch.zeros(len(chosen),length,128,device=device);a=torch.zeros(len(chosen),length,device=device,dtype=torch.long)
    for i,r in enumerate(chosen):
        n=len(r['tokens']);z[i,:n]=r['z'].to(device);a[i,:n]=1
    return z,a


@torch.no_grad()
def cache_rows(model,rows,path):
    if path.is_file():return torch.load(path,map_location='cpu',weights_only=True)
    result=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8];tokens,a=model.batch([r['text'] for r in batch]);z=model.encode(tokens,a)
        for i,row in enumerate(batch):
            n=int(a[i].sum());result.append({'text':row['text'],'id':record_key(row),'article_id':str(row['article_id']),
                'tokens':tokens[i,:n].cpu(),'z':z[i,:n].cpu()})
        if start%64==0:print('CACHED',start+len(batch),'/',len(rows),flush=True)
    torch.save(result,path);return result


def compute_fir(model,receiver,cache,mean,var,count):
    model.eval();receiver.eval();total=torch.zeros(64,device=model.device);denom=0
    for i in range(count):
        z,a=pack(cache,[i],model.device);z=z.detach().requires_grad_(True)
        channel=SelectiveChannel(z,a,0.,[810000+i],0.);channel.send(channel.valid,3)
        num,p=channel.statistics();q=posterior(num,p,mean,var);r=receiver(q,p,a)
        h=model.codec.decode(r,torch.ones_like(r),a)
        with torch.no_grad():
            ids=model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h.detach()),attention_mask=a,
                max_new_tokens=12,num_beams=1,do_sample=False,use_cache=True)
        if ids.shape[1]<2:raise RuntimeError('No FIR prediction tokens')
        output=model.language(encoder_outputs=BaseModelOutput(last_hidden_state=h),attention_mask=a,decoder_input_ids=ids[:,:-1],use_cache=False)
        prob=output.logits.float().softmax(-1);valid=ids[:,1:]!=model.tokenizer.pad_token_id
        own=prob.gather(-1,ids[:,1:,None]).squeeze(-1);score=(own*valid).sum()/valid.sum().clamp_min(1)
        grad,=torch.autograd.grad(score,z);magnitude=grad.reshape(1,z.shape[1],64,2).square().sum(-1).sqrt()
        if not torch.isfinite(magnitude).all():raise ValueError('Non-finite FIR')
        total+=(magnitude*a[:,:,None]).sum((0,1)).detach();denom+=int(a.sum())
        if (i+1)%8==0:print('GRADIENT FIR',i+1,'/',count,flush=True)
    importance=total/max(1,denom);importance/=importance.mean().clamp_min(1e-12)
    if float(importance.max()-importance.min())<1e-6:raise ValueError('Uninformative FIR')
    return importance.detach()


@torch.no_grad()
def observations(z,a,receiver,mean,var,snr,loss,seed,fraction,repetitions):
    c=SelectiveChannel(z,a,snr,[seed+13*i for i in range(len(z))],loss)
    g=torch.Generator(device=z.device).manual_seed(seed+300001)
    score=torch.rand(c.valid.shape,device=z.device,generator=g)
    mask=stable_top_mask(score,c.valid,(c.valid.flatten(1).sum(-1)*fraction).ceil().long())
    c.send(mask,repetitions);num,p=c.statistics();q=posterior(num,p,mean,var)
    return receiver(q,p,a),q,p


@torch.no_grad()
def validate(fde,receiver,cache,mean,var):
    fde.eval();sq=analytic_sq=hits=total=0
    for start in range(0,len(cache),8):
        z,a=pack(cache,list(range(start,min(start+8,len(cache)))),mean.device)
        r,q,p=observations(z,a,receiver,mean,var,[-6.,0.,6.][(start//8)%3],.3,910000+start,.75,3)
        risk=fde(r,q,p,mean,var)
        error=((r-z)/var.sqrt()).square().reshape(*z.shape[:2],64,2).mean(-1);target=(error>=.1).float()
        valid=a.bool()[:,:,None].expand_as(target)
        pv=(1/(1+p*var)).reshape(*z.shape[:2],64,2).mean(-1);analytic=(-.1/pv.clamp_min(1e-8)).exp()
        sq+=float((risk[valid]-target[valid]).square().sum());analytic_sq+=float((analytic[valid]-target[valid]).square().sum())
        hits+=int(((risk[valid]>=.5)==target[valid].bool()).sum());total+=int(valid.sum())
    return {'brier':sq/total,'analytic_brier':analytic_sq/total,'classification_accuracy':hits/total,'coordinates':total}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--base-path',type=Path)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--fir-sentences',type=int,default=64)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.manual_seed(20261113)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=load_model(args.root/'parent',args.root/'source',device,args.base_path)
    state=torch.load(args.root/'receiver/receiver_best.pt',map_location=device,weights_only=True)
    mean,var=state['mean'].to(device),state['variance'].to(device)
    receiver=Receiver(mean,var).to(device);receiver.load_state_dict(state['receiver']);receiver.eval().requires_grad_(False)
    splits=development(args.root/'parent',model.tokenizer,model.max_tokens,512,32)
    train=cache_rows(model,splits['train'],args.output/'train_cache.pt');val=cache_rows(model,splits['validation'],args.output/'validation_cache.pt')
    config={'version':'v4_selective_fde_fir','train_ids':[r['id'] for r in train],'validation_ids':[r['id'] for r in val],
        'train_sentences':len(train),'validation_sentences':len(val),'test_read':False,'steps':args.steps,'fir_sentences':args.fir_sentences,
        'fde_loss':'BCE(pair NMSE>=0.1)+0.2 reconstruction MSE-0.02 MINE bound',
        'fde_parameterization':'learned logit residual on analytic Gaussian posterior corruption probability',
        'fir':'predicted-token probability gradients through frozen full-feature receiver, complex gradient magnitude averaged over valid train tokens',
        'differences_from_paper':'Arabic single text task; frozen pretrained backbone/codec/full receiver reused; supervised FDE calibration; global FIR; CRC stop; spare-budget risk rechecks; no original vehicle multitask E2E/Gumbel training',
        'receiver_sha256':sha(args.root/'receiver/receiver_best.pt'),'dataset_sha256':sha(args.root/'parent/dataset_source.zip'),
        'seed':20261113,'device':str(device),'torch':str(torch.__version__)}
    dump(args.output/'training_config.json',config);fir_path=args.output/'fir.pt'
    if fir_path.is_file():importance=torch.load(fir_path,map_location=device,weights_only=True)
    else:importance=compute_fir(model,receiver,train,mean,var,args.fir_sentences);torch.save(importance.cpu(),fir_path)
    del model
    fde=SelectiveFDE().to(device);opt=torch.optim.AdamW(fde.parameters(),lr=4e-4,weight_decay=.01)
    rng=random.Random(20261113);log=[];best=float('inf');start=time.monotonic()
    for step in range(args.steps):
        z,a=pack(train,rng.sample(range(len(train)),8),device)
        r,q,p=observations(z,a,receiver,mean,var,rng.choice([-6.,0.,6.]),rng.choice([0.,.1,.3,.5]),1000000+step*107,
                           rng.choice([.5,.75,1.]),rng.choice([1,2,3,4,7,14,26]))
        fde.train();loss,metrics=fde.objective(z,r,q,p,a,mean,var)
        if not torch.isfinite(loss):raise ValueError('Non-finite loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(fde.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0 or step+1==args.steps:
            score=validate(fde,receiver,val,mean,var)
            entry={'step':step+1,'loss':float(loss.detach()),**metrics,'validation':score,'elapsed_seconds':time.monotonic()-start}
            log.append(entry);dump(args.output/'training_log.json',log);print('FDE',json.dumps(entry),flush=True)
            if score['brier']<best:
                best=score['brier'];torch.save({'fde':fde.state_dict(),'importance':importance.cpu(),'step':step+1,
                    'mean':mean.cpu(),'variance':var.cpu(),'config':config,'validation':score},args.output/'selective_best.pt')
            torch.save({'fde':fde.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'python_rng':rng.getstate()},args.output/'selective_last.pt')
    dump(args.output/'TRAINING_COMPLETE.json',{'finished':True,'test_read':False,'selected_by':'lowest validation Brier',
        'best_validation_brier':best,'weight_sha256':sha(args.output/'selective_best.pt'),'fir_sha256':sha(fir_path)})
    print('SELECTIVE_TRAINING_COMPLETE',flush=True)


if __name__=='__main__':main()
