"""Frozen development check: identical frame-erasure probabilities for all paths.

No reserved test text is read, no optimizer exists and no weights are changed.
Whole frames have different physical lengths; this is a frame-loss sensitivity
check, not a fixed-packet-size efficiency comparison.
"""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,csv,json,math,time
from pathlib import Path
import torch
from transformers.modeling_outputs import BaseModelOutput
from sacrebleu.metrics import CHRF
from experiment import load_model,padded,dump,sha
from receiver import Receiver,posterior
from erasure_receiver import observe_with_packet_loss
from digital_channel import transmit
from evaluate_digital import payload_for,recover
from subword_codec import SubwordCodec

def summarize(rows):
    result=[]
    for loss in [.1,.3]:
        for snr in [-6.,0.,6.]:
            for method in ['neural_protected','utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']:
                group=[r for r in rows if float(r['packet_loss'])==loss and float(r['snr_db'])==snr and r['method']==method]
                if group:result.append({'packet_loss':loss,'snr_db':snr,'method':method,'rows':len(group),
                    **{k:sum(float(r[k]) for r in group)/len(group) for k in ['chrf','exact_match','data_complex_channel_uses','feedback_bits','gain_manifest_bits','physical_transmissions','erased_transmissions','received_transmissions']}})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--validation-cache',type=Path,required=True)
    ap.add_argument('--base-path',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=16);ap.add_argument('--trials',type=int,default=2);args=ap.parse_args()
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    checkpoint_hash=sha(args.checkpoint)
    parent_hashes={n:sha(args.parent/n) for n in ['codec_best.pt','adapter_best/adapter_model.safetensors']}
    model=load_model(args.parent,args.source,device,args.base_path)
    state=torch.load(args.checkpoint,map_location=device,weights_only=True)
    mean,var,scores=[state[k].to(device) for k in ['mean','variance','scores']]
    receiver=Receiver(mean,var).to(device);receiver.load_state_dict(state['receiver']);receiver.eval()
    cache=torch.load(args.validation_cache,map_location='cpu',weights_only=True)[:args.limit]
    codec=SubwordCodec(args.parent/'tokenizer/spiece.model');metric=CHRF(word_order=0)
    protocol={'scope':'development-only extension; frozen model; no new training or reserved-test access',
        'limit':len(cache),'trials':args.trials,'loss_probability':[.1,.3],'snr_db':[-6,0,6],
        'receiver_sha256':checkpoint_hash,'parent_hashes':parent_hashes,
        'source_hashes':{n:sha(Path(__file__).parent/n) for n in ['receiver.py','erasure_receiver.py','evaluate_neural_packet_loss.py','digital_channel.py','subword_codec.py']},
        'loss_unit':'one independent whole physical frame per repetition per message; different frame lengths not normalized',
        'neural_seed':'771000 + trial*1000 + batch_start','digital_seed':'881000 + trial*1000 + position',
        'neural_copies':{'-6':100,'0':26,'6':7},'neural_retry_policy':'fixed protected burst; no adaptive ARQ, no source-reference feedback',
        'lost_transmission_cost':'all transmitted symbols charged, including erased frames','test_read':False,
        'zero_observation_policy':'empty neural output and chrF zero; no text is accepted from an all-erased burst',
        'side_information':'Perfect CSI, ideal loss detection/framing, reliable feedback and neural gain/length metadata retained.',
        'training_performed':False}
    if (out/'protocol.json').is_file():assert json.loads((out/'protocol.json').read_text())==protocol
    dump(out/'protocol.json',protocol)
    file=out/'trials.csv';rows=list(csv.DictReader(file.open())) if file.is_file() else []
    seen={(r['method'],float(r['packet_loss']),float(r['snr_db']),int(r['trial']),int(r['position'])) for r in rows}
    def write(method,loss,snr,trial,i,hyp,cost):
        key=(method,loss,snr,trial,i)
        if key in seen:return
        row={'method':method,'packet_loss':loss,'snr_db':snr,'trial':trial,'position':i,
            'reference':cache[i]['text'],'reconstruction':hyp,'chrf':metric.sentence_score(hyp,[cache[i]['text']]).score if hyp else 0.,
            'exact_match':int(hyp==cache[i]['text']),**cost}
        with file.open('a',encoding='utf-8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(row))
            if handle.tell()==0:writer.writeheader()
            writer.writerow(row)
        rows.append(row);seen.add(key);dump(out/'summary.json',summarize(rows))
    for loss in [.1,.3]:
        for snr in [6.,0.,-6.]:
            for trial in range(args.trials):
                for start in range(0,len(cache),4):
                    indices=list(range(start,min(start+4,len(cache))))
                    if not all(('neural_protected',loss,snr,trial,i) in seen for i in indices):
                        with torch.no_grad():
                            z,h,a,_=padded(cache,indices,device);copies=math.ceil(10**(14/10)/10**(snr/10))
                            num,p,cost=observe_with_packet_loss(z,a,snr,torch.Generator(device=device).manual_seed(771000+trial*1000+start),rounds=copies,scores=scores,packet_loss=loss)
                            q=receiver(posterior(num,p,mean,var),p,a)
                            restored=model.codec.decode(q,torch.ones_like(q),a)
                            generated=model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,
                                max_new_tokens=112,num_beams=1,do_sample=False,use_cache=True)
                        for j,i in enumerate(indices):
                            received=int(cost['received_transmissions'][j]);hyp=model.tokenizer.decode(generated[j],skip_special_tokens=True) if received else ''
                            write('neural_protected',loss,snr,trial,i,hyp,{'data_complex_channel_uses':int(cost['data_complex_channel_uses'][j]),
                                'feedback_bits':0,'gain_manifest_bits':32,'physical_transmissions':copies,
                                'erased_transmissions':int(cost['erased_transmissions'][j]),'received_transmissions':received,
                                'trace':json.dumps([{'copy':t['copy'],'erased':t['erased'][j]} for t in cost['frame_trace']])})
                    for i in indices:
                        for method in ['utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']:
                            if (method,loss,snr,trial,i) in seen:continue
                            payload,kind=payload_for(cache[i]['text'],method,codec)
                            result=transmit(payload,snr,881000+trial*1000+i,kind=kind,packet_loss=loss)
                            sent=sum(t['physical_repetitions'] for t in result['trace']);lost=sum(t['erased_transmissions'] for t in result['trace'])
                            write(method,loss,snr,trial,i,recover(result,codec),{'data_complex_channel_uses':result['data_complex_channel_uses'],
                                'feedback_bits':result['feedback_bits'],'gain_manifest_bits':0,'physical_transmissions':sent,
                                'erased_transmissions':lost,'received_transmissions':sent-lost,'trace':json.dumps(result['trace'])})
                    print('PACKET LOSS',loss,'SNR',snr,'trial',trial+1,'sentences',start+len(indices),'/',len(cache),flush=True)
    assert sha(args.checkpoint)==checkpoint_hash and parent_hashes=={n:sha(args.parent/n) for n in parent_hashes}
    expected=2*3*args.trials*len(cache)*4;assert len(rows)==expected
    dump(out/'COMPLETE.json',{'completed':True,'expected_rows':expected,'rows':len(rows),'weights_unchanged':True,'test_read':False,'training_performed':False})
    print(json.dumps(summarize(rows),indent=2))

if __name__=='__main__':main()
