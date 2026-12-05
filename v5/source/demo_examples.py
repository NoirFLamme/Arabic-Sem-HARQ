"""Frozen demonstrations after the final protocol, no selection or training."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json
from pathlib import Path
import torch
from sacrebleu.metrics import CHRF
from experiment import load_model,dump,sha
from infer import reconstruct_neural
from subword_codec import SubwordCodec
from evaluate_digital import payload_for,recover
from digital_channel import transmit

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--base-path',type=Path);args=ap.parse_args()
    torch.set_num_threads(4);model=load_model(args.parent,args.source,torch.device('cpu'),args.base_path)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);codec=SubwordCodec(args.parent/'tokenizer/spiece.model')
    metric=CHRF(word_order=0);cases=['شمسان لا ياكل الحرام','درجة حرارة الجهاز 85 ولا يجب تشغيله.'];results=[]
    for i,text in enumerate(cases):
        for snr in [6.,-6.]:
            row=reconstruct_neural(model,state,text,snr,44,protected=True)
            row['chrf']=metric.sentence_score(row['reconstruction'],[text]).score
            row['exact_match']=row['reconstruction']==text
            entry={'scope':'illustrative user-input demonstration only','reference':text,'snr_db':snr,'seed':44,'rows':[row]}
            for packet_loss in [0.,.3]:
                for method in ['utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']:
                    payload,kind=payload_for(text,method,codec)
                    channel=transmit(payload,snr,44,kind=kind,packet_loss=packet_loss)
                    hyp=recover(channel,codec)
                    entry['rows'].append({'method':method,'packet_loss':packet_loss,'reconstruction':hyp,
                        'chrf':metric.sentence_score(hyp,[text]).score if hyp else 0.,'exact_match':hyp==text,
                        'delivered':channel['delivered'],'data_complex_channel_uses':channel['data_complex_channel_uses'],
                        'feedback_bits':channel['feedback_bits'],'gain_manifest_bits':0,'trace':channel['trace']})
            results.append(entry);dump(args.output,{'training_performed':False,'receiver_sha256':sha(args.checkpoint),'examples':results})
            print(text,snr,[(r['method'],round(r['chrf'],2)) for r in entry['rows']],flush=True)

if __name__=='__main__':main()
