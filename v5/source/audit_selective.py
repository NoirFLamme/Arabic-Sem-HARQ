"""Independent score/cost/mask audit and article-clustered paired intervals."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
from sacrebleu.metrics import CHRF
from transformers import T5Tokenizer
from harq_protocol import text_crc,frame_schedule
from experiment import dump
from evaluate_selective import verify_freeze,summary


def unpack(payload,n):
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(payload),dtype=np.uint8)).astype(bool)
    assert len(bits)==n
    return bits


def paired_intervals(rows):
    result=[];rng=np.random.default_rng(40132)
    for snr,loss in sorted({(r['snr_db'],r['packet_loss_probability']) for r in rows}):
        subset=[r for r in rows if r['snr_db']==snr and r['packet_loss_probability']==loss]
        index={(r['method'],r['position'],r['trial']):r for r in subset}
        keys=sorted({(r['position'],r['trial']) for r in subset})
        for control in ['selective_analytic_fir','selective_fde_uniform','whole_copy_crc_control']:
            if not any(r['method']==control for r in subset):continue
            pairs=[(index['selective_fde_fir',*k],index[control,*k]) for k in keys]
            articles=sorted({a['article_id'] for a,b in pairs})
            groups=[[i for i,(a,b) in enumerate(pairs) if a['article_id']==article] for article in articles]
            samples=[np.concatenate([groups[j] for j in draw]) for draw in rng.integers(0,len(groups),(1000,len(groups)))]
            item={'snr_db':snr,'packet_loss_probability':loss,'candidate':'selective_fde_fir','control':control,
                  'paired_rows':len(pairs),'article_clusters':len(articles),'bootstrap_replicates':1000}
            for name in ['chrf','delivery_verified','data_complex_channel_uses','feedback_bits']:
                a=np.array([float(x[name]) for x,y in pairs]);b=np.array([float(y[name]) for x,y in pairs])
                distribution=np.array([(a[s]-b[s]).mean() for s in samples])
                item[name+'_difference']={'mean':float((a-b).mean()),'ci95':np.quantile(distribution,[.025,.975]).tolist()}
            a=np.array([x['data_complex_channel_uses'] for x,y in pairs]);b=np.array([y['data_complex_channel_uses'] for x,y in pairs])
            distribution=np.array([100*(1-a[s].mean()/b[s].mean()) for s in samples])
            item['data_symbol_reduction_percent']={'mean':100*(1-float(a.mean()/b.mean())),'ci95':np.quantile(distribution,[.025,.975]).tolist()}
            result.append(item)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();root=args.root;out=args.run
    done=json.loads((out/'COMPLETE.json').read_text());assert done['completed']
    selection=json.loads((out/'selection.json').read_text());rows=[json.loads(s) for s in (out/'trials.jsonl').read_text().splitlines() if s]
    assert len(rows)==done['actual_rows']==done['expected_rows']
    keys={(r['method'],r['snr_db'],r['packet_loss_probability'],r['position'],r['trial']) for r in rows};assert len(keys)==len(rows)
    tokenizer=T5Tokenizer.from_pretrained(root/'parent/tokenizer');metric=CHRF(word_order=0)
    cfg=json.loads((root/'selective/PROTOCOL.json').read_text())['protocol']
    for r in rows:
        pos=r['position'];reference=selection['references'][pos]
        assert r['reference']==reference and r['record_id']==selection['ids'][pos]
        hyp=r['reconstruction'];score=metric.sentence_score(hyp,[reference]).score if hyp else 0.
        assert abs(score-r['chrf'])<1e-8 and r['exact_match']==(hyp==reference)
        assert r['accepted_chrf']==(score if r['delivery_verified'] else 0.)
        if r['method'].startswith('selective_') or r['method']=='whole_copy_crc_control':
            n=len(tokenizer(reference)['input_ids'])*64
            assert n==r['valid_complex_features'] and len(r['trace'])==r['rounds']
            sent=np.zeros(n,dtype=bool);request=None;uses=frames=received=lost=0
            for j,t in enumerate(r['trace']):
                chosen=unpack(t['selected_mask_hex'],n);assert int(chosen.sum())==t['features_per_frame']
                if r['method']=='whole_copy_crc_control':assert chosen.all()
                else:
                    fraction=cfg['initial_fraction'] if j==0 else cfg['round_capacity_fraction']
                    assert int(chosen.sum())==int(np.ceil(n*fraction))
                    if request is not None:assert ((chosen&sent)==request).all()
                assert t['new_features']==int((chosen&~sent).sum())
                assert t['threshold_repair_features']+t['fallback_recheck_features']==int((chosen&sent).sum())
                sent|=chosen;assert t['unique_features_sent']==int(sent.sum())
                copies=frame_schedule(r['snr_db'])[j];assert t['frames_this_round']==copies
                assert t['received_this_round']+t['lost_this_round']==copies
                assert t['data_complex_channel_uses']==int(chosen.sum())*copies
                uses+=t['data_complex_channel_uses'];frames+=copies;received+=t['received_this_round'];lost+=t['lost_this_round']
                assert t['cumulative_data_complex_channel_uses']==uses and t['cumulative_frames']==frames
                if t['retry_triggered']:
                    assert t['feedback']=='NACK' and j+1<len(frame_schedule(r['snr_db']))
                    if r['method']!='whole_copy_crc_control':
                        request=unpack(t['requested_repair_mask_hex_next'],n);assert not (request&~sent).any()
                        assert t['request_mask_bits']==n
                else:assert j==len(r['trace'])-1
            assert uses==r['data_complex_channel_uses'] and frames==r['physical_transmissions']
            assert received==r['received_transmissions'] and lost==r['erased_transmissions']
            mask_bits=0 if r['method']=='whole_copy_crc_control' else n*(r['rounds']-1)
            assert r['feedback_mask_bits']==mask_bits and r['feedback_bits']==r['rounds']+mask_bits
            assert r['forward_control_bits']==32+32*r['rounds']
            assert r['delivery_verified']==bool(received and hyp and text_crc(hyp)==text_crc(reference))
            assert r['accepted_reconstruction']==(hyp if r['delivery_verified'] else '')
        else:
            assert sum(t['data_complex_channel_uses'] for t in r['trace'])==r['data_complex_channel_uses']
            assert r['feedback_bits']==r['rounds']
    if selection['scope']=='fresh_test':
        freeze=json.loads((root/'selective/FROZEN_FOR_TEST.json').read_text());verify_freeze(root,freeze)
        assert set(selection['ids']).isdisjoint(freeze['excluded_test_ids'])
        assert len(selection['ids'])==32 and len(freeze['excluded_test_ids'])==96 and len(rows)==32*2*3*2*7
        with zipfile.ZipFile(root/'parent/dataset_source.zip') as archive:
            training_articles=set();training_texts=set()
            for split in ['train.jsonl','validation.jsonl']:
                name=next(n for n in archive.namelist() if Path(n).name==split)
                for line in archive.read(name).decode().splitlines():
                    if line.strip():
                        item=json.loads(line);training_articles.add(str(item['article_id']));training_texts.add(item['text'])
        assert set(selection['article_ids']).isdisjoint(training_articles)
        assert set(selection['references']).isdisjoint(training_texts)
    result={'passed':True,'rows':len(rows),'scope':selection['scope'],'chrF_recomputed':True,
        'masks_incremental_repair_and_feedback_audited':True,'all_lost_frames_charged':True,'no_neural_digital_fallback':True,
        'freeze_verified':selection['scope']=='fresh_test','summary':summary(rows),'article_clustered_paired_intervals':paired_intervals(rows)}
    dump(out/'VERIFIED.json',result);print('SELECTIVE_AUDIT_PASSED',len(rows),flush=True)


if __name__=='__main__':main()
