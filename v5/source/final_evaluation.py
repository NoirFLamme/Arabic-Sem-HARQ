"""Frozen independent evaluation; old 64 test records explicitly excluded.

No hyperparameter updates or training after reading this selection are allowed.
Failed neural development gates block neural test use.
"""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,csv,hashlib,json,math,random,sys,zipfile
from pathlib import Path
import torch
from transformers import T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput
from sacrebleu.metrics import CHRF
from experiment import load_model,padded,cache_features,dump,sha
from receiver import Receiver,observe,posterior
from digital_channel import transmit
from evaluate_digital import payload_for,recover
from subword_codec import SubwordCodec

def record_key(row):
    return hashlib.sha256((str(row['article_id'])+'\0'+' '.join(row['text'].split())).encode()).hexdigest()[:20]

def summarize(rows):
    result=[]
    for method in sorted({r['method'] for r in rows}):
        for snr in [-6.,0.,6.]:
            group=[r for r in rows if r['method']==method and float(r['snr_db'])==snr]
            if group:result.append({'method':method,'snr_db':snr,'rows':len(group),
                **{k:sum(float(r[k]) for r in group)/len(group) for k in ['chrf','exact_match','data_complex_channel_uses','feedback_bits','gain_manifest_bits']}})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--development-run',type=Path,required=True)
    ap.add_argument('--exclude-protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--base-path',type=Path);ap.add_argument('--limit',type=int,default=32);ap.add_argument('--trials',type=int,default=2)
    ap.add_argument('--reserved-test',action='store_true');ap.add_argument('--digital-only',action='store_true');args=ap.parse_args()
    if not args.reserved_test:raise ValueError('Explicit --reserved-test required.')
    status=json.loads((args.development_run/'RUN_FINISHED.json').read_text())
    if not args.digital_only and not status['quality_gate_all_snr_chrf80']:raise ValueError('Neural receiver failed its development quality gate.')
    torch.set_num_threads(4);tokenizer=T5Tokenizer.from_pretrained(args.parent/'tokenizer')
    exclusion=json.loads(args.exclude_protocol.read_text());excluded=set(exclusion['selected_ids'])
    digital_methods=['utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']
    methods=digital_methods if args.digital_only else ['neural_protected','lmmse_protected']+digital_methods
    subword=SubwordCodec(args.parent/'tokenizer/spiece.model')
    names=['final_evaluation.py','receiver.py','experiment.py','digital_channel.py','evaluate_digital.py','subword_codec.py']
    sources={name:sha(Path(__file__).parent/name) for name in names}
    protocol={'scope':'fresh fixed test subset excluding all 64 previously examined test records','seed':20261107,
        'limit':args.limit,'trials':args.trials,'snr_db':[-6.,0.,6.],'methods':methods,
        'receiver_sha256':sha(args.checkpoint),'development_status_sha256':sha(args.development_run/'RUN_FINISHED.json'),
        'parent_hashes':{name:sha(args.parent/name) for name in ['codec_best.pt','adapter_best/adapter_model.safetensors']},
        'source_hashes':sources,'dataset_sha256':sha(args.parent/'dataset_source.zip'),'excluded_ids':sorted(excluded),
        'test_used_for_training':False,'neural_target_combined_snr_db':14,'digital_initial_repetitions':[4,2,1],
        'neural_seed_rule':'401000 + trial*1000 + batch starting position','digital_seed_rule':'501000 + trial*1000 + test position',
        'side_information':'Perfect CSI for all. Reliable 32-bit scale manifest and token-length/attention metadata for neural. Ideal digital framing and one-bit ACK/NACK. CSI/pilot/synchronization/attention-header acquisition costs excluded.',
        'shared_subword_vocabulary_bytes':subword.shared_vocabulary_bytes,
        'limits':'Small test subset and two noise trials; no universal reliability guarantee; high-cost neural repetition control is not the paper budget. Shared subword vocabulary is an additional setup cost.'}
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    # Freeze the selected algorithm and hashes BEFORE reading test text.
    if (out/'protocol.json').is_file():
        old=json.loads((out/'protocol.json').read_text());assert old==protocol,'Frozen protocol changed; do not reuse test results.'
    else:dump(out/'protocol.json',protocol)
    with zipfile.ZipFile(args.parent/'dataset_source.zip') as z:
        names=[n for n in z.namelist() if Path(n).name=='test.jsonl']
        if len(names)!=1:raise ValueError('Ambiguous test file')
        raw=[json.loads(x) for x in z.read(names[0]).decode().splitlines() if x.strip()]
    eligible=[r for r in raw if record_key(r) not in excluded and 4<=len(tokenizer(r['text'])['input_ids'])<=96]
    random.Random(20261107).shuffle(eligible);chosen=eligible[:args.limit]
    if len(chosen)!=args.limit:raise ValueError('Not enough fresh test examples')
    assert not excluded.intersection(record_key(r) for r in chosen)
    dump(out/'selection.json',{'ids':[record_key(r) for r in chosen],'article_ids':[str(r['article_id']) for r in chosen],
        'references':[r['text'] for r in chosen],'eligible_unexamined':len(eligible),'excluded_old_count':len(excluded)})
    file=out/'trials.csv';rows=list(csv.DictReader(file.open())) if file.is_file() else []
    seen={(r['method'],float(r['snr_db']),int(r['position']),int(r['trial'])) for r in rows}
    metric=CHRF(word_order=0)
    def write(method,snr,i,trial,hyp,cost):
        if (method,snr,i,trial) in seen:return
        row={'method':method,'snr_db':snr,'position':i,'trial':trial,'record_id':record_key(chosen[i]),
            'article_id':str(chosen[i]['article_id']),'reference':chosen[i]['text'],'reconstruction':hyp,
            'chrf':metric.sentence_score(hyp,[chosen[i]['text']]).score if hyp else 0.,'exact_match':int(hyp==chosen[i]['text']),**cost}
        with file.open('a',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if f.tell()==0:writer.writeheader()
            writer.writerow(row)
        rows.append(row);seen.add((method,snr,i,trial));dump(out/'summary.json',summarize(rows))
    for snr in protocol['snr_db']:
        for trial in range(args.trials):
            for i,r in enumerate(chosen):
                for method in digital_methods:
                    if (method,snr,i,trial) in seen:continue
                    payload,kind=payload_for(r['text'],method,subword);res=transmit(payload,snr,501000+trial*1000+i,kind=kind)
                    write(method,snr,i,trial,recover(res,subword),{'data_complex_channel_uses':res['data_complex_channel_uses'],
                        'feedback_bits':res['feedback_bits'],'gain_manifest_bits':0,'trace':json.dumps(res['trace'])})
            print('FRESH TEST DIGITAL',snr,'trial',trial+1,'/',args.trials,flush=True)
    if not args.digital_only:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=load_model(args.parent,args.source,device,args.base_path)
        cache=cache_features(model,chosen,out/'test_features.pt')
        state=torch.load(args.checkpoint,map_location=device,weights_only=True)
        mean,var,scores=[state[k].to(device) for k in ['mean','variance','scores']]
        receiver=Receiver(mean,var).to(device);receiver.load_state_dict(state['receiver']);receiver.eval()
        with torch.no_grad():
            for snr in [6.,0.,-6.]:
                copies=math.ceil(10**(14/10)/10**(snr/10))
                for trial in range(args.trials):
                    for start in range(0,len(chosen),4):
                        indices=list(range(start,min(start+4,len(chosen))))
                        z,h,a,_=padded(cache,indices,device)
                        num,p,cost=observe(z,a,snr,torch.Generator(device=device).manual_seed(401000+trial*1000+start),rounds=copies,scores=scores)
                        q=posterior(num,p,mean,var)
                        for method in ['lmmse_protected','neural_protected']:
                            if all((method,snr,i,trial) in seen for i in indices):continue
                            latent=q if method=='lmmse_protected' else receiver(q,p,a)
                            restored=model.codec.decode(latent,torch.ones_like(latent),a)
                            generated=model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,
                                max_new_tokens=112,do_sample=False,num_beams=1,use_cache=True)
                            for j,i in enumerate(indices):
                                hyp=model.tokenizer.decode(generated[j],skip_special_tokens=True)
                                write(method,snr,i,trial,hyp,{'data_complex_channel_uses':int(cost['data_complex_channel_uses'][j]),
                                    'feedback_bits':0,'gain_manifest_bits':32,'trace':json.dumps({'physical_copies':copies,'single_burst':True})})
                            print('FRESH TEST NEURAL',snr,method,'trial',trial+1,'sentences',start+len(indices),'/',len(chosen),flush=True)
    expected=len(methods)*3*args.trials*len(chosen)
    assert len(rows)==expected
    assert sha(args.checkpoint)==protocol['receiver_sha256']
    assert protocol['parent_hashes']=={name:sha(args.parent/name) for name in protocol['parent_hashes']}
    dump(out/'COMPLETE.json',{'completed':True,'expected_rows':expected,'actual_rows':len(rows),
        'weights_unchanged':True,'excluded_all_previous64':True,'no_test_training_or_tuning':True,'small_subset_only':True})
    print(json.dumps(summarize(rows),indent=2),flush=True)

if __name__=='__main__':main()
