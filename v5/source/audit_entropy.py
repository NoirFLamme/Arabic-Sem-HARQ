"""Independent validation-prefix score, accounting and equation audit."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from sacrebleu.metrics import CHRF
from experiment import dump,sha
from evaluate_selective import verify_freeze


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root
    folder=root/'results/v5_calibration';done=json.loads((folder/'COMPLETE.json').read_text());assert done['completed']
    selection=json.loads((folder/'selection.json').read_text());assert selection['scope']=='validation_calibration' and not selection['new_test_opened']
    rows=[json.loads(x) for x in (folder/'full_prefix_traces.jsonl').read_text().splitlines() if x]
    assert len(rows)==48
    keys={(r['position'],r['snr_db'],r['packet_loss_probability']) for r in rows}
    assert keys=={(p,s,l) for p in range(8) for s in [-6,0,6] for l in [0.,.3]}
    score=CHRF(word_order=0)
    for r in rows:
        reference=selection['references'][r['position']];assert r['reference']==reference
        assert r['calibration_trace_only'] and r['crc_accepted'] is None and r['delivery_verified'] is None
        assert r['crc_manifest_bits']==0 and r['forward_control_bits']==32*r['rounds']
        n=r['valid_complex_features'];sent=np.zeros(n,dtype=bool);request=None;uses=frames=lost=received=0
        gamma_sum=gamma_mean=0.
        for t in r['trace']:
            bits=np.unpackbits(np.frombuffer(bytes.fromhex(t['selected_mask_hex']),dtype=np.uint8)).astype(bool)
            assert len(bits)==n and bits.sum()==t['features_per_frame']==math.ceil(n*.75)
            assert t['new_features']==int((bits&~sent).sum())
            assert t['threshold_repair_features']+t['fallback_recheck_features']==int((bits&sent).sum())
            if request is not None:assert np.array_equal(bits&sent,request)
            sent|=bits;assert t['unique_features_sent']==int(sent.sum())
            uses+=t['features_per_frame']*t['frames_this_round'];frames+=t['frames_this_round']
            lost+=t['lost_this_round'];received+=t['received_this_round']
            assert t['lost_this_round']+t['received_this_round']==t['frames_this_round']
            assert t['cumulative_data_complex_channel_uses']==uses and t['cumulative_frames']==frames and t['cumulative_lost']==lost
            assert len(t['frames'])==t['frames_this_round']
            for f in t['frames']:
                if f['erased']:assert f['received_h_energy_sum'] is None
                else:
                    inc=2*f['received_h_energy_sum']/10**(-r['snr_db']/10.)
                    gamma_sum+=inc;gamma_mean+=inc/f['selected_features']
            assert math.isclose(gamma_sum,t['combined_snr_sum'],rel_tol=1e-12)
            assert math.isclose(gamma_mean,t['combined_snr_mean'],rel_tol=1e-12)
            threshold=10**.1*min(1+t['uncertainty_nats'],1+math.log(r['vocabulary_size']))
            assert math.isclose(threshold,t['threshold_linear'],rel_tol=1e-12)
            assert t['would_meet_unforced_criterion']==bool(t['candidate_valid'] and gamma_mean>threshold)
            candidate=t['candidate_reconstruction'];chrf=score.sentence_score(candidate,[reference]).score if candidate else 0.
            assert abs(chrf-t['candidate_chrf'])<1e-8 and t['candidate_exact_match']==(candidate==reference)
            if t['retry_triggered']:
                request=np.unpackbits(np.frombuffer(bytes.fromhex(t['requested_repair_mask_hex_next']),dtype=np.uint8)).astype(bool)
                assert len(request)==n and not (request&~sent).any() and t['request_mask_bits']==n
        assert r['feedback_bits']==r['rounds']+n*(r['rounds']-1)
        assert r['data_complex_channel_uses']==uses and r['physical_transmissions']==frames
        assert r['received_transmissions']==received and r['erased_transmissions']==lost
    replay=[json.loads(x) for x in (folder/'prefix_replay.jsonl').read_text().splitlines() if x]
    assert len(replay)==96
    for r in replay:
        full=next(x for x in rows if (x['position'],x['snr_db'],x['packet_loss_probability'])==(r['position'],r['snr_db'],r['packet_loss_probability']))
        for t in full['trace']:
            gamma=t['combined_snr_sum'] if r['snr_mode']=='paper_sum' else t['combined_snr_mean']
            bound=10**(r['theta0_db']/10.)*min(1+t['uncertainty_nats'],1+math.log(full['vocabulary_size']))
            passed=bool(t['candidate_valid'] and gamma>bound)
            if passed or t['round']==3:break
        assert r['rounds']==t['round'] and r['reconstruction']==t['candidate_reconstruction'] and r['criterion_met']==passed
        assert r['data_complex_channel_uses']==t['cumulative_data_complex_channel_uses']
        assert r['feedback_bits']==r['rounds']+full['valid_complex_features']*(r['rounds']-1)
    verify_freeze(root,json.loads((root/'selective/FROZEN_FOR_TEST.json').read_text()))
    result={'passed':True,'validation_sentences':8,'forced_diagnostic_trajectories':48,'prefix_replays':96,
        'independent_test_performed':False,'reference_only_in_offline_scoring':True,
        'entropy_snr_equations_accounting_and_feature_masks_checked':True,'all_erased_costs_charged':True,
        'V4_frozen_source_and_weights_preserved':True,'calibration_constraints_met':done['constraints_satisfied'],
        'chosen_theta0_db':done['calibrated_theta0_db']}
    dump(folder/'VERIFIED.json',result);print('V5_VALIDATION_AUDIT_PASSED',json.dumps(result),flush=True)


if __name__=='__main__':main()
