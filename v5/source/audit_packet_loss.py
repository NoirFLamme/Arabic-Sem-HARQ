"""Independent score and erased-frame accounting audit of the new extension."""
import argparse,csv,json,math
from pathlib import Path
from sacrebleu.metrics import CHRF
from transformers import T5Tokenizer
from experiment import sha
from subword_codec import SubwordCodec
from evaluate_digital import payload_for

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);args=ap.parse_args()
    p=json.loads((args.run/'protocol.json').read_text());status=json.loads((args.run/'COMPLETE.json').read_text())
    rows=list(csv.DictReader((args.run/'trials.csv').open()));assert len(rows)==status['expected_rows']==768
    keys={(r['method'],r['packet_loss'],r['snr_db'],r['trial'],r['position']) for r in rows};assert len(keys)==len(rows)
    assert sha(args.checkpoint)==p['receiver_sha256']
    for name,expected in p['parent_hashes'].items():assert sha(args.parent/name)==expected
    for name,expected in p['source_hashes'].items():assert sha(Path(__file__).parent/name)==expected
    tokenizer=T5Tokenizer.from_pretrained(args.parent/'tokenizer');codec=SubwordCodec(args.parent/'tokenizer/spiece.model');metric=CHRF(word_order=0)
    for r in rows:
        hyp=r['reconstruction'];score=metric.sentence_score(hyp,[r['reference']]).score if hyp else 0.
        assert abs(score-float(r['chrf']))<1e-8
        assert int(r['exact_match'])==int(hyp==r['reference'])
        snr=float(r['snr_db']);trace=json.loads(r['trace']);sent=int(r['physical_transmissions']);lost=int(r['erased_transmissions']);received=int(r['received_transmissions'])
        assert sent==lost+received
        if r['method']=='neural_protected':
            copies=math.ceil(10**(14/10)/10**(snr/10));n=len(tokenizer(r['reference'])['input_ids'])
            assert len(trace)==copies==sent and lost==sum(t['erased'] for t in trace)
            assert int(r['data_complex_channel_uses'])==n*64*copies
            assert int(r['gain_manifest_bits'])==32 and int(r['feedback_bits'])==0
            if received==0:assert not hyp and score==0.
        else:
            payload,_=payload_for(r['reference'],r['method'],codec);bits=2*(8*(len(payload)+10)+6)
            assert sent==sum(t['physical_repetitions'] for t in trace)
            assert lost==sum(t['erased_transmissions'] for t in trace)
            assert int(r['data_complex_channel_uses'])==bits*sent
            assert int(r['feedback_bits'])==len(trace) and int(r['gain_manifest_bits'])==0
    result={'passed':True,'rows':len(rows),'all_chrf_recomputed':True,'every_lost_transmission_charged':True,
        'all_erasure_traces_reconciled':True,'frozen_parent_and_receiver_hashes_match':True,
        'development_only':True,'test_read':False,'training_performed':False,
        'loss_unit':'whole frame per physical repetition; unequal frame lengths, not fixed-size-packet efficiency evidence'}
    (args.run/'VERIFIED.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
