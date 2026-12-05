"""Train only receiver; preserve old work. Writes all measured development rows."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,csv,hashlib,json,random,sys,time,zipfile
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput
from sacrebleu.metrics import CHRF
from receiver import Receiver,observe,posterior

HERE=Path(__file__).resolve().parent

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_model(parent,source,device,base_path=None):
    sys.path.insert(0,str(source))
    import arabic_system
    if base_path:arabic_system.BASE=str(base_path)
    model=arabic_system.ArabicSystem(parent,device)
    model.eval();model.requires_grad_(False)
    return model

def development(parent,tokenizer,max_tokens,train_n,val_n):
    rows={}
    with zipfile.ZipFile(parent/'dataset_source.zip') as z:
        for split in ['train','validation']:
            names=[n for n in z.namelist() if Path(n).name==split+'.jsonl']
            if len(names)!=1:raise ValueError('Ambiguous development split')
            data=[json.loads(line) for line in z.read(names[0]).decode().splitlines() if line.strip()]
            random.Random(402 if split=='train' else 403).shuffle(data)
            rows[split]=[r for r in data if 4<=len(tokenizer(r['text'])['input_ids'])<=max_tokens][:(train_n if split=='train' else val_n)]
    assert {r['article_id'] for r in rows['train']}.isdisjoint({r['article_id'] for r in rows['validation']})
    assert {r['text'] for r in rows['train']}.isdisjoint({r['text'] for r in rows['validation']})
    return rows

@torch.no_grad()
def cache_features(model,rows,path):
    if path.is_file():return torch.load(path,map_location='cpu',weights_only=True)
    cache=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8];x,a=model.batch([r['text'] for r in batch])
        h=model.language.get_encoder()(input_ids=x,attention_mask=a).last_hidden_state
        z=model.codec.compress(h)
        for i,row in enumerate(batch):
            n=int(a[i].sum());cache.append({'text':row['text'],'article_id':str(row['article_id']),
                'z':z[i,:n].float().cpu(),'h':h[i,:n].half().cpu(),'tokens':x[i,:n].cpu()})
        if start%64==0:print('CACHED',start+len(batch),'/',len(rows),flush=True)
    torch.save(cache,path);return cache

def padded(cache,indices,device):
    chosen=[cache[i] for i in indices];n=max(len(r['tokens']) for r in chosen)
    z=torch.zeros(len(chosen),n,chosen[0]['z'].shape[-1],device=device)
    h=torch.zeros(len(chosen),n,chosen[0]['h'].shape[-1],device=device)
    a=torch.zeros(len(chosen),n,device=device,dtype=torch.long)
    labels=torch.full((len(chosen),n),-100,device=device,dtype=torch.long)
    for i,r in enumerate(chosen):
        m=len(r['tokens']);z[i,:m]=r['z'].to(device);h[i,:m]=r['h'].to(device);a[i,:m]=1;labels[i,:m]=r['tokens'].to(device)
    return z,h,a,labels

def stats(cache,codec):
    values=torch.cat([r['z'] for r in cache]);mean=values.mean(0);var=values.var(0,unbiased=False).clamp_min(1e-4)
    importance=var*codec.scale.detach().cpu().square()*codec.expand.weight.detach().cpu().square().sum(0)
    return mean,var,importance.reshape(-1,2).sum(-1)

@torch.no_grad()
def validate_feature(receiver,cache,mean,var,scores,device):
    receiver.eval();loss=[]
    for snr in [-6.,0.,6.]:
        for start in range(0,len(cache),8):
            z,h,a,_=padded(cache,list(range(start,min(start+8,len(cache)))),device)
            num,p,_=observe(z,a,snr,torch.Generator(device=device).manual_seed(912+start),rounds=3,scores=scores)
            q=posterior(num,p,mean,var);pred=receiver(q,p,a)
            loss.append(float((((pred-z)/var.sqrt()).square().mean(-1)*a).sum()/a.sum()))
    return sum(loss)/len(loss)

def train_receiver(model,cache,val,out,steps,ce_steps,batch):
    device=model.device;mean,var,scores=stats(cache,model.codec);mean,var,scores=[v.to(device) for v in [mean,var,scores]]
    torch.manual_seed(7107);receiver=Receiver(mean,var).to(device)
    opt=torch.optim.AdamW(receiver.parameters(),lr=6e-4,weight_decay=.01)
    best=float('inf');log=[];rng=random.Random(7107);start=time.time()
    checkpoint=out/'receiver_last.pt';done=0
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        receiver.load_state_dict(state['receiver']);opt.load_state_dict(state['optimizer']);done=state['step'];best=state['best'];rng.setstate(state['python_rng'])
    for step in range(done,steps):
        receiver.train();indices=rng.sample(range(len(cache)),batch)
        z,h,a,_=padded(cache,indices,device)
        snr=[-6.,0.,6.][step%3];fraction=[1.,1.,.75][(step//3)%3];rounds=[1,2,3][(step//9)%3]
        num,p,_=observe(z,a,snr,torch.Generator(device=device).manual_seed(710700+step),fraction=fraction,rounds=rounds,scores=scores)
        q=posterior(num,p,mean,var);pred=receiver(q,p,a)
        error=(pred-z).square()/var
        loss=(error.mean(-1)*a).sum()/a.sum()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0 or step+1==steps:
            v=validate_feature(receiver,val,mean,var,scores,device)
            print('RECEIVER',step+1,'/',steps,'train',round(float(loss),5),'validation',round(v,5),'seconds',round(time.time()-start),flush=True)
            log.append({'step':step+1,'train_loss':float(loss.detach()),'validation_latent_nmse':v})
            if v<best:
                best=v;torch.save({'receiver':receiver.state_dict(),'mean':mean,'variance':var,'scores':scores,'step':step+1},out/'receiver_best.pt')
            torch.save({'receiver':receiver.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'best':best,'python_rng':rng.getstate()},checkpoint)
            dump(out/'receiver_training.json',log)
    selected=torch.load(out/'receiver_best.pt',map_location=device,weights_only=True);receiver.load_state_dict(selected['receiver'])
    if ce_steps:
        model.language.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.language.eval();model.codec.eval();opt=torch.optim.AdamW(receiver.parameters(),lr=1e-4)
        for step in range(ce_steps):
            receiver.train();z,h,a,labels=padded(cache,rng.sample(range(len(cache)),2),device)
            snr=[-6.,0.,6.][step%3]
            num,p,_=observe(z,a,snr,torch.Generator(device=device).manual_seed(810700+step),rounds=3,scores=scores)
            q=posterior(num,p,mean,var);pred=receiver(q,p,a)
            restored=model.codec.decode(pred,torch.ones_like(pred),a)
            ce=model.language(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,labels=labels,use_cache=False).loss
            mse=((((pred-z)/var.sqrt()).square().mean(-1))*a).sum()/a.sum()
            loss=ce+.1*mse
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters(),1.,error_if_nonfinite=True);opt.step()
            print('DECODER-GUIDED RECEIVER',step+1,'/',ce_steps,'loss',round(float(loss.detach()),5),flush=True)
        torch.save({'receiver':receiver.state_dict(),'mean':mean,'variance':var,'scores':scores,'ce_steps':ce_steps},out/'receiver_ce.pt')
    return receiver,mean,var,scores

@torch.no_grad()
def evaluate(model,receiver,cache,mean,var,scores,out,limit=16,methods=None):
    receiver.eval();metric=CHRF(word_order=0)
    methods=methods or ['intact_clean','lmmse_full3','denoiser_full3']
    file=out/'development_trials.csv';rows=list(csv.DictReader(file.open())) if file.is_file() else []
    seen={(r['method'],float(r['snr_db']),int(r['position'])) for r in rows}
    for snr in [6.,0.,-6.]:
        for start in range(0,min(limit,len(cache)),4):
            indices=list(range(start,min(start+4,limit,len(cache))));z,h,a,_=padded(cache,indices,model.device)
            num,p,base_cost=observe(z,a,snr,torch.Generator(device=model.device).manual_seed(99100+start),rounds=3,scores=scores)
            q=posterior(num,p,mean,var)
            for name in methods:
                if all((name,snr,i) in seen for i in indices):continue
                cost={k:v.clone() if torch.is_tensor(v) else v for k,v in base_cost.items()}
                if name=='intact_clean':latent=z
                elif name=='lmmse_full3':latent=q
                elif name=='denoiser_full3':latent=receiver(q,p,a)
                elif name in ['lmmse_reliable','denoiser_reliable']:
                    # Explicit high-cost sensitivity control. This is not the
                    # original three-symbol-copy budget and does not establish
                    # a bandwidth gain. Target nominal combined SNR is 14 dB.
                    import math
                    copies=math.ceil(10**(14/10)/10**(snr/10))
                    rn,rp,cost=observe(z,a,snr,torch.Generator(device=model.device).manual_seed(99100+start),rounds=copies,scores=scores)
                    rq=posterior(rn,rp,mean,var)
                    latent=receiver(rq,rp,a) if name=='denoiser_reliable' else rq
                    # One fixed train-declared repetition burst: no feedback;
                    # a single scale manifest reused for every symbol copy.
                    cost['feedback_bits'].zero_();cost['gain_manifest_bits'].fill_(32)
                else:raise ValueError(name)
                restored=model.codec.decode(latent,torch.ones_like(latent),a)
                generated=model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,
                    max_new_tokens=model.max_tokens+16,num_beams=1,do_sample=False,use_cache=True)
                for j,i in enumerate(indices):
                    if (name,snr,i) in seen:continue
                    text=cache[i]['text'];hyp=model.tokenizer.decode(generated[j],skip_special_tokens=True)
                    row={'method':name,'snr_db':snr,'position':i,'article_id':cache[i]['article_id'],'reference':text,'reconstruction':hyp,
                        'chrf':metric.sentence_score(hyp,[text]).score,'exact_match':text==hyp,
                        'data_complex_channel_uses':0 if name=='intact_clean' else int(cost['data_complex_channel_uses'][j]),
                        'feedback_bits':0 if name=='intact_clean' else int(cost['feedback_bits'][j]),
                        'gain_manifest_bits':0 if name=='intact_clean' else int(cost['gain_manifest_bits'][j]),
                        'rounds':0 if name=='intact_clean' else (1 if name in ['lmmse_reliable','denoiser_reliable'] else 3)}
                    with file.open('a',encoding='utf-8',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        if f.tell()==0:writer.writeheader()
                        writer.writerow(row)
                    rows.append(row);seen.add((name,snr,i))
                print('EVALUATED',snr,name,start+len(indices),'/',limit,flush=True)
            dump(out/'development_summary.json',summarize(rows))
    return summarize(rows)

def summarize(rows):
    result=[]
    for name in sorted({r['method'] for r in rows}):
        for snr in [-6.,0.,6.]:
            group=[r for r in rows if r['method']==name and float(r['snr_db'])==snr]
            if group:result.append({'method':name,'snr_db':snr,'sentences':len(group),**{k:sum(float(r[k]) for r in group)/len(group) for k in ['chrf','data_complex_channel_uses','feedback_bits','gain_manifest_bits','rounds']}})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--base-path',type=Path)
    ap.add_argument('--train-n',type=int,default=512);ap.add_argument('--val-n',type=int,default=32)
    ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--ce-steps',type=int,default=0);ap.add_argument('--limit',type=int,default=16)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4);torch.manual_seed(7107)
    before={n:sha(args.parent/n) for n in ['codec_best.pt','adapter_best/adapter_model.safetensors']}
    model=load_model(args.parent,args.source,device,args.base_path)
    data=development(args.parent,model.tokenizer,model.max_tokens,args.train_n,args.val_n)
    config={'version':'frozen_arabic_receiver_v3','train_n':args.train_n,'val_n':args.val_n,'steps':args.steps,'ce_steps':args.ce_steps,
        'test_read':False,'frozen_parent_hashes':before,'dataset_sha256':sha(args.parent/'dataset_source.zip'),'torch':torch.__version__,'device':str(device)}
    if (out/'configuration.json').is_file():assert json.loads((out/'configuration.json').read_text())==config,'Use a separate run folder for a changed plan.'
    dump(out/'configuration.json',config)
    train=cache_features(model,data['train'],out/'train_features.pt');val=cache_features(model,data['validation'],out/'validation_features.pt')
    receiver,mean,var,scores=train_receiver(model,train,val,out,args.steps,args.ce_steps,16)
    summary=evaluate(model,receiver,val,mean,var,scores,out,args.limit)
    assert before=={n:sha(args.parent/n) for n in before}
    selected=[r for r in summary if r['method']=='denoiser_full3']
    dump(out/'RUN_FINISHED.json',{'execution_finished':True,'test_read':False,'parent_unchanged':True,
        'quality_gate_all_snr_chrf80':len(selected)==3 and min(r['chrf'] for r in selected)>=80,'summary':summary})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
