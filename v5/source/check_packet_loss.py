"""Additional development-only whole-frame erasure check for coded methods."""
import argparse,csv,json
from pathlib import Path
from digital_channel import transmit
from evaluate_digital import payload_for,recover,summarize
from subword_codec import SubwordCodec

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--development-protocol',type=Path,required=True)
    ap.add_argument('--vocabulary',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--trials',type=int,default=3);args=ap.parse_args()
    from sacrebleu.metrics import CHRF
    source=json.loads(args.development_protocol.read_text());texts=source['references'];codec=SubwordCodec(args.vocabulary)
    out=args.output;out.mkdir(exist_ok=True,parents=True);rows=[];metric=CHRF(word_order=0)
    methods=['utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']
    protocol={'scope':'additional development check only; conventional coded methods','packet_loss_probability':.3,
        'loss_model':'each physical repeated frame erased independently with probability .3; all erased transmissions charged',
        'snr_db':[-6,0,6],'trials':args.trials,'sentences':len(texts),'test_read':False,'methods':methods,
        'seed_rule':'601000 + position*100 + trial','same_code_and_harq_as_main_evaluation':True}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with (out/'trials.csv').open('w',encoding='utf-8',newline='') as f:
        writer=None
        for snr in [-6.,0.,6.]:
            for i,text in enumerate(texts):
                for trial in range(args.trials):
                    for method in methods:
                        payload,kind=payload_for(text,method,codec)
                        result=transmit(payload,snr,601000+i*100+trial,kind=kind,packet_loss=.3)
                        hyp=recover(result,codec)
                        row={'method':method,'snr_db':snr,'position':i,'trial':trial,'reference':text,'reconstruction':hyp,
                            'chrf':metric.sentence_score(hyp,[text]).score if hyp else 0.,'exact_match':int(hyp==text),
                            'delivered':int(result['delivered']),'data_complex_channel_uses':result['data_complex_channel_uses'],
                            'feedback_bits':result['feedback_bits'],'rounds':result['rounds'],'trace':json.dumps(result['trace'])}
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);f.flush();rows.append(row)
            print('PACKET LOSS CHECK',snr,'complete',flush=True)
    (out/'summary.json').write_text(json.dumps(summarize(rows),indent=2))
    (out/'COMPLETE.json').write_text(json.dumps({'completed':True,'trial_rows':len(rows),'failure_rows_retained':True,'test_read':False},indent=2))
    print(json.dumps(summarize(rows),indent=2))

if __name__=='__main__':main()
