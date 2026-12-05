"""Validation-only threshold selection using recorded receiver prefixes.

Full three-round collection is diagnostic and is never the interactive default.
References score cached candidates OFFLINE to select one global text threshold;
they never enter FDE/FIR, the decoder prefix, SNR calculation or runtime gate.
The old/new independent test sets are not opened by this script.
"""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json,math,time
from pathlib import Path
import torch
from sacrebleu.metrics import CHRF
from experiment import development,load_model,dump,sha
from evaluate_selective import record_key,verify_freeze
from entropy_harq import EntropyHarqSession
from entropy_gate import GateConfig


def replay(row,theta0_db,mode):
    for t in row['trace']:
        threshold=10**(theta0_db/10.)*min(1+t['uncertainty_nats'],1+math.log(row['vocabulary_size']))
        gamma=t['combined_snr_sum'] if mode=='paper_sum' else t['combined_snr_mean']
        ack=bool(t['candidate_valid'] and gamma>threshold)
        if ack or t['round']==len(row['trace']):break
    n=row['valid_complex_features'];rounds=t['round']
    return {'position':row['position'],'article_id':row['article_id'],'record_id':row['record_id'],
        'snr_db':row['snr_db'],'packet_loss_probability':row['packet_loss_probability'],'seed':row['seed'],
        'snr_mode':mode,'theta0_db':theta0_db,'scope':'validation_prefix_replay',
        'reference':row['reference'],'reconstruction':t['candidate_reconstruction'],'chrf':t['candidate_chrf'],
        'exact_match':t['candidate_exact_match'],'criterion_met':ack,'rounds':rounds,
        'physical_transmissions':t['cumulative_frames'],'erased_transmissions':t['cumulative_lost'],
        'data_complex_channel_uses':t['cumulative_data_complex_channel_uses'],
        'feedback_bits':rounds+n*(rounds-1),'forward_control_bits':32*rounds,'crc_manifest_bits':0}


def average(rows):
    keys=['chrf','exact_match','criterion_met','rounds','physical_transmissions','erased_transmissions',
          'data_complex_channel_uses','feedback_bits','forward_control_bits']
    return {k:sum(float(r[k]) for r in rows)/len(rows) for k in keys}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--base-path',type=Path)
    args=ap.parse_args();root=args.root;torch.set_num_threads(4)
    cfg=json.loads((root/'entropy/PROTOCOL.json').read_text());plan=cfg['calibration_plan']
    out=root/'results/v5_calibration';out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():raise ValueError('Calibration is already recorded; reuse the saved threshold')
    freeze=json.loads((root/'selective/FROZEN_FOR_TEST.json').read_text());verify_freeze(root,freeze)
    source_hashes={n:sha(root/'source'/n) for n in ['entropy_gate.py','entropy_channel.py','entropy_harq.py','calibrate_entropy.py']}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(root/'parent',root/'source',device,args.base_path)
    selected=development(root/'parent',model.tokenizer,model.max_tokens,0,plan['sentences'])['validation']
    selection={'scope':'validation_calibration','ids':[record_key(r) for r in selected],
        'article_ids':[str(r['article_id']) for r in selected],'references':[r['text'] for r in selected],
        'new_test_opened':False,'source_hashes':source_hashes,'predeclared_plan':plan}
    if (out/'selection.json').exists():assert json.loads((out/'selection.json').read_text())==selection
    else:dump(out/'selection.json',selection)
    state=torch.load(root/'receiver/receiver_best.pt',map_location=device,weights_only=True)
    learned=torch.load(root/'selective/selective_best.pt',map_location=device,weights_only=True)
    session=EntropyHarqSession(model,state,learned,gate_config=GateConfig(snr_mode='per_symbol'),
        initial_fraction=cfg['initial_fraction'],capacity_fraction=cfg['round_capacity_fraction'],risk_threshold=cfg['risk_threshold'])
    texts=selection['references'];z,a=session.prepare(texts);metric=CHRF(word_order=0)
    path=out/'full_prefix_traces.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []
    seen={(r['snr_db'],r['packet_loss_probability'],r['position']) for r in rows};started=time.monotonic()
    with path.open('a',encoding='utf-8') as handle:
        for loss in plan['frame_loss']:
            for snr in plan['snr_db']:
                if all((snr,loss,i) in seen for i in range(len(texts))):continue
                seeds=[720144+13*i for i in range(len(texts))]
                batch=session.receive(z,a,snr,seeds,loss,3,'fde_fir',collect_all_rounds=True)
                for i,row in enumerate(batch):
                    if (snr,loss,i) in seen:continue
                    row.update(position=i,article_id=selection['article_ids'][i],record_id=selection['ids'][i],
                        reference=texts[i],snr_db=snr,packet_loss_probability=loss,seed=seeds[i],scope='validation_calibration_forced_trace')
                    for t in row['trace']:
                        hyp=t['candidate_reconstruction'];t['candidate_chrf']=metric.sentence_score(hyp,[texts[i]]).score if hyp else 0.
                        t['candidate_exact_match']=hyp==texts[i]
                    handle.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');handle.flush();rows.append(row)
                print('CALIBRATION',len(rows),'/',len(texts)*len(plan['frame_loss'])*len(plan['snr_db']),
                    'SNR',snr,'loss',loss,'seconds',round(time.monotonic()-started,1),flush=True)
    assert len(rows)==48 and len(seen)<=len(rows)
    baseline=[replay(r,100.,'per_symbol') for r in rows]
    full=average(baseline);conditions=sorted({(r['snr_db'],r['packet_loss_probability']) for r in rows})
    candidates=[]
    for theta in plan['theta0_grid_db']:
        replayed=[replay(r,theta,'per_symbol') for r in rows];means=average(replayed)
        differences=[]
        for snr,loss in conditions:
            current=average([r for r in replayed if (r['snr_db'],r['packet_loss_probability'])==(snr,loss)])
            reference=average([r for r in baseline if (r['snr_db'],r['packet_loss_probability'])==(snr,loss)])
            differences.append({'snr_db':snr,'packet_loss_probability':loss,'chrf_delta':current['chrf']-reference['chrf']})
        feasible=means['chrf']>=full['chrf']-.5 and all(d['chrf_delta']>=-2. for d in differences)
        candidates.append({'theta0_db':theta,'mean':means,'feasible':feasible,'condition_chrf_differences':differences})
    feasible=[r for r in candidates if r['feasible']]
    chosen=min(feasible,key=lambda r:(r['mean']['data_complex_channel_uses'],r['theta0_db'])) if feasible else candidates[-1]
    cfg['calibrated_theta0_db']=chosen['theta0_db']
    dump(root/'entropy/PROTOCOL.json',cfg)
    pilot=[]
    for mode,theta,name in [('per_symbol',chosen['theta0_db'],'calibrated_text'),('paper_sum',1.,'literal_published_reference')]:
        for row in rows:
            r=replay(row,theta,mode);r['mode']=name;pilot.append(r)
    (out/'prefix_replay.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in pilot))
    summary=[]
    for mode in ['calibrated_text','literal_published_reference']:
        for snr,loss in conditions:
            group=[r for r in pilot if r['mode']==mode and (r['snr_db'],r['packet_loss_probability'])==(snr,loss)]
            summary.append({'mode':mode,'snr_db':snr,'packet_loss_probability':loss,'rows':len(group),**average(group)})
    for n,value in source_hashes.items():assert sha(root/'source'/n)==value
    verify_freeze(root,freeze)
    done={'completed':True,'scope':'validation_calibration_and_prefix_replay','full_trace_rows':len(rows),'replayed_rows':len(pilot),
        'validation_sentences':8,'independent_test_performed':False,'V4_test_reused_for_tuning':False,
        'calibrated_theta0_db':chosen['theta0_db'],'constraints_satisfied':bool(feasible),
        'full_budget_mean':full,'grid':candidates,'summary':summary,'elapsed_seconds':time.monotonic()-started,
        'interpretation':'One global theta0 chosen offline on eight validation sentences. This is calibration, not held-out performance or exact paper reproduction. Prefix replay uses cached full-batch trajectories; interactive early-stop batch shapes can differ numerically.'}
    dump(out/'COMPLETE.json',done);print('CALIBRATION_COMPLETE',json.dumps({'theta0_db':chosen['theta0_db'],'full_mean_chrf':full['chrf'],'selected_mean_chrf':chosen['mean']['chrf'],'constraints_satisfied':bool(feasible)}),flush=True)


if __name__=='__main__':main()
