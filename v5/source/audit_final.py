"""Independent score, split, frozen-file and physical-budget audit."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from sacrebleu.metrics import CHRF
from transformers import T5Tokenizer
from subword_codec import SubwordCodec
from evaluate_digital import payload_for

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);args=ap.parse_args()
    out=args.run;protocol=json.loads((out/'protocol.json').read_text());selection=json.loads((out/'selection.json').read_text())
    status=json.loads((out/'COMPLETE.json').read_text());assert status['completed']
    rows=list(csv.DictReader((out/'trials.csv').open()));assert len(rows)==32*2*3*5
    assert len({(r['method'],r['snr_db'],r['position'],r['trial']) for r in rows})==len(rows)
    assert not set(selection['ids']).intersection(protocol['excluded_ids'])
    assert len(set(selection['ids']))==32 and len(protocol['excluded_ids'])==64
    assert sha(args.checkpoint)==protocol['receiver_sha256']
    assert sha(args.parent/'dataset_source.zip')==protocol['dataset_sha256']
    for name,expected in protocol['source_hashes'].items():assert sha(Path(__file__).parent/name)==expected,name
    for name,expected in protocol['parent_hashes'].items():assert sha(args.parent/name)==expected,name
    tokenizer=T5Tokenizer.from_pretrained(args.parent/'tokenizer');codec=SubwordCodec(args.parent/'tokenizer/spiece.model');metric=CHRF(word_order=0)
    costs=0;groups=defaultdict(list)
    for r in rows:
        pos=int(r['position']);text=r['reference'];hyp=r['reconstruction'];snr=float(r['snr_db'])
        assert text==selection['references'][pos] and r['record_id']==selection['ids'][pos]
        measured=metric.sentence_score(hyp,[text]).score if hyp else 0.
        assert abs(measured-float(r['chrf']))<1e-8
        assert int(r['exact_match'])==int(text==hyp)
        if r['method'] in ['neural_protected','lmmse_protected']:
            copies=math.ceil(10**(14/10)/10**(snr/10));tokens=len(tokenizer(text)['input_ids'])
            assert int(r['data_complex_channel_uses'])==tokens*64*copies
            assert int(r['feedback_bits'])==0 and int(r['gain_manifest_bits'])==32
            assert json.loads(r['trace'])['physical_copies']==copies
        else:
            payload,kind=payload_for(text,r['method'],codec);coded_bits=2*((len(payload)+10)*8+6)
            trace=json.loads(r['trace']);assert 1<=len(trace)<=3
            initial=4 if snr<0 else (2 if snr<6 else 1)
            for j,event in enumerate(trace):
                assert event['physical_repetitions']==initial*2**j
                assert event['data_complex_channel_uses']==coded_bits*event['physical_repetitions']
                assert not event['erased_transmissions']
                if j<len(trace)-1:assert not event['crc_passed']
            assert int(r['data_complex_channel_uses'])==sum(t['data_complex_channel_uses'] for t in trace)
            assert int(r['feedback_bits'])==len(trace) and int(r['gain_manifest_bits'])==0
            assert trace[-1]['crc_passed']==bool(hyp)
        costs+=1;groups[(r['method'],snr)].append(r)
    summary=[]
    for (method,snr),group in sorted(groups.items()):
        assert len(group)==64
        summary.append({'method':method,'snr_db':snr,'rows':len(group),
            **{k:sum(float(r[k]) for r in group)/len(group) for k in ['chrf','exact_match','data_complex_channel_uses','feedback_bits','gain_manifest_bits']}})
    stored=json.loads((out/'summary.json').read_text())
    for expected in stored:
        match=next(r for r in summary if r['method']==expected['method'] and r['snr_db']==expected['snr_db'])
        for k in ['chrf','exact_match','data_complex_channel_uses','feedback_bits','gain_manifest_bits']:assert abs(expected[k]-match[k])<1e-8
    rng=np.random.default_rng(77108);paired=[]
    for snr in [-6.,0.,6.]:
        means={}
        for method in ['neural_protected','lmmse_protected']:
            means[method]=np.array([np.mean([float(r['chrf']) for r in groups[(method,snr)] if int(r['position'])==i]) for i in range(32)])
        delta=means['neural_protected']-means['lmmse_protected']
        draws=delta[rng.integers(0,32,(2000,32))].mean(1)
        paired.append({'snr_db':snr,'neural_minus_lmmse_mean_chrf':float(delta.mean()),
            'sentence_cluster_bootstrap_95_interval':[float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]})
    savings=[]
    for snr in [-6.,0.,6.]:
        values={r['method']:r for r in summary if r['snr_db']==snr}
        a=values['adaptive_subword_coded_harq']['data_complex_channel_uses']
        savings.append({'snr_db':snr,'adaptive_vs_raw_symbol_reduction_percent':100*(1-a/values['utf8_coded_harq']['data_complex_channel_uses']),
            'adaptive_vs_zlib_symbol_reduction_percent':100*(1-a/values['compressed_utf8_coded_harq']['data_complex_channel_uses'])})
    source_saving=np.mean([len(t.encode('utf-8'))-len(codec.choose_payload(t)[0]) for t in selection['references']])
    audit={'passed':True,'row_count':len(rows),'fresh_test_sentences':32,'noise_trials':2,'previous_test_ids_excluded':64,
        'all_chrf_scores_recomputed':True,'all_physical_budgets_reconciled':costs,'frozen_hashes_match':True,
        'paired_receiver_comparison':paired,'per_message_savings':savings,
        'shared_vocabulary_bytes_not_in_message_totals':codec.shared_vocabulary_bytes,
        'source_byte_saving_vs_raw_mean':float(source_saving),
        'raw_source_byte_break_even_messages_for_vocabulary':math.ceil(codec.shared_vocabulary_bytes/source_saving) if source_saving>0 else None,
        'break_even_scope':'source-byte arithmetic only; vocabulary distribution channel coding, retransmissions and setup protocol are not simulated',
        'limits':'All selected results retained. Finite subset, perfect CSI, independent symbol fading, ideal synchronization and feedback, neural attention metadata excluded. No exact paper reproduction or universal reliability/efficiency claim.'}
    (out/'VERIFIED.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
