"""Easy V5 worker. Scores are computed after the completed receiver protocol."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json,time
from pathlib import Path
import torch
from sacrebleu.metrics import CHRF
from experiment import load_model,dump,sha
from infer import check_manifest
from infer_harq import digital_rows
from evaluate_selective import verify_freeze
from entropy_harq import EntropyHarqSession,METHODS
from entropy_gate import GateConfig


def score_after_protocol(rows,reference):
    metric=CHRF(word_order=0)
    for row in rows:
        text=row['reconstruction']
        row['chrf']=metric.sentence_score(text,[reference]).score if text else 0.
        row['candidate_chrf']=row['chrf'];row['exact_match']=text==reference
        row['reference_used_for_scoring_only']=True
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--text',required=True)
    ap.add_argument('--snr',type=float,choices=[-6,0,6],default=6);ap.add_argument('--packet-loss',type=float,default=.3)
    ap.add_argument('--seed',type=int,default=44);ap.add_argument('--max-rounds',type=int,choices=[1,2,3],default=3)
    ap.add_argument('--mode',choices=['text','paper_formula'],default='text')
    ap.add_argument('--snr-mode',choices=['paper_sum','per_symbol'],default=None)
    ap.add_argument('--theta0-db',type=float,default=None)
    ap.add_argument('--method',choices=METHODS,default='fde_fir');ap.add_argument('--compare',action='store_true')
    ap.add_argument('--digital-only',action='store_true');ap.add_argument('--base-path',type=Path);ap.add_argument('--output',type=Path)
    args=ap.parse_args();torch.set_num_threads(4)
    if not args.text.strip() or not 0<=args.packet_loss<=1:raise ValueError('Enter Arabic text and valid frame-loss probability')
    check_manifest(args.root)
    verify_freeze(args.root,json.loads((args.root/'selective/FROZEN_FOR_TEST.json').read_text()))
    v5_freeze=args.root/'entropy/V5_POLICY_FREEZE.json'
    if v5_freeze.is_file():verify_freeze(args.root,json.loads(v5_freeze.read_text()))
    cfg=json.loads((args.root/'entropy/PROTOCOL.json').read_text())
    selected_theta=1. if args.mode=='paper_formula' else cfg.get('calibrated_theta0_db')
    if args.theta0_db is not None:selected_theta=args.theta0_db
    selected_snr_mode=args.snr_mode or ('paper_sum' if args.mode=='paper_formula' else 'per_symbol')
    if selected_theta is None and not args.digital_only:raise ValueError('The packaged text threshold is missing. Use a completed V5 release.')
    rows=[];started=time.monotonic()
    if not args.digital_only:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=load_model(args.root/'parent',args.root/'source',device,args.base_path)
        state=torch.load(args.root/'receiver/receiver_best.pt',map_location=device,weights_only=True)
        selected=torch.load(args.root/'selective/selective_best.pt',map_location=device,weights_only=True)
        session=EntropyHarqSession(model,state,selected,initial_fraction=cfg['initial_fraction'],
            capacity_fraction=cfg['round_capacity_fraction'],risk_threshold=cfg['risk_threshold'],
            gate_config=GateConfig(theta0_db=selected_theta,snr_mode=selected_snr_mode))
        z,a=session.prepare([args.text]);methods=[args.method]
        if args.compare:methods+=[m for m in ['analytic_fir','fde_uniform','whole'] if m not in methods]
        for method in methods:rows+=session.receive(z,a,args.snr,[args.seed],args.packet_loss,args.max_rounds,method)
    if args.compare or args.digital_only:
        rows+=digital_rows(args.root,args.text,args.snr,args.seed,args.packet_loss,args.max_rounds)
    result={'protocol_version':'v5_entropy_snr_fde_fir','reference':args.text,'snr_db':args.snr,
        'packet_loss_probability':args.packet_loss,'seed':args.seed,'mode':args.mode,'snr_mode':selected_snr_mode,'theta0_db':selected_theta,
        'training_performed':False,'scope':'one demonstration, not an independent-test result',
        'decision_uses_reference':False,'neural_crc_used':False,
        'meaning_of_ACK':'Neural ACK means the entropy/SNR stopping criterion was met, not verified wording or meaning. Coded references retain their separately labelled CRC decisions.',
        'assumptions':'Perfect CSI and reliable binary feedback/gain header. Known attention/length. Pilots, control-channel coding, real delays and shared model setup excluded. Frame sizes differ. Raw Eq20 vector-sum is dimension-dependent; default text mode uses explicitly adapted per-symbol SNR with one validation-calibrated theta0. Literal1dB/vector-sum reference is a separate selectable mode. V4 learned FDE/FIR and copy schedules reused, not full vehicle multitask training.',
        'device':None if args.digital_only else str(device),'torch':str(torch.__version__),
        'elapsed_seconds':time.monotonic()-started,'rows':score_after_protocol(rows,args.text)}
    output=args.output or args.root/'user_examples'/('v5_'+str(time.time_ns())+'.json')
    dump(output,result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
