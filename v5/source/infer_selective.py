"""V4 interactive backend: selective FDE/FIR and separately coded references."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json,time
from pathlib import Path
import torch
from experiment import load_model,dump,sha
from infer import check_manifest
from infer_harq import score_rows,digital_rows
from selective_harq import SelectiveHarqSession,NEURAL_METHODS
from evaluate_selective import verify_freeze


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--text',required=True)
    ap.add_argument('--snr',type=float,choices=[-6,0,6],default=6);ap.add_argument('--packet-loss',type=float,default=.3)
    ap.add_argument('--seed',type=int,default=44);ap.add_argument('--max-rounds',type=int,choices=[1,2,3],default=3)
    ap.add_argument('--method',choices=NEURAL_METHODS,default='selective_fde_fir');ap.add_argument('--compare',action='store_true')
    ap.add_argument('--digital-only',action='store_true');ap.add_argument('--base-path',type=Path);ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if not args.text.strip() or not 0<=args.packet_loss<=1:raise ValueError('Enter text and valid loss probability')
    torch.set_num_threads(4);check_manifest(args.root)
    freeze=args.root/'selective/FROZEN_FOR_TEST.json'
    if freeze.is_file():verify_freeze(args.root,json.loads(freeze.read_text()))
    rows=[];start=time.monotonic()
    if not args.digital_only:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=load_model(args.root/'parent',args.root/'source',device,args.base_path)
        state=torch.load(args.root/'receiver/receiver_best.pt',map_location=device,weights_only=True)
        learned=torch.load(args.root/'selective/selective_best.pt',map_location=device,weights_only=True)
        p=json.loads((args.root/'selective/PROTOCOL.json').read_text())['protocol']
        session=SelectiveHarqSession(model,state,learned,p['initial_fraction'],p['round_capacity_fraction'],p['risk_threshold'])
        z,a,crc=session.prepare([args.text]);methods=[args.method]
        if args.compare:methods+=[m for m in ['selective_analytic_fir','whole_copy_crc_control'] if m not in methods]
        for m in methods:rows+=session.receive(z,a,crc,args.snr,[args.seed],args.packet_loss,args.max_rounds,m)
    rows+=digital_rows(args.root,args.text,args.snr,args.seed,args.packet_loss,args.max_rounds)
    result={'protocol_version':'v4_selective_fde_fir','reference':args.text,'snr_db':args.snr,'packet_loss_probability':args.packet_loss,
        'seed':args.seed,'training_performed':False,'scope':'one demonstration; not a test performance estimate',
        'elapsed_seconds':time.monotonic()-start,'assumptions':'Perfect CSI, reliable CRC32 once and gain32 per round; reliable ACK/NACK and binary selective repair masks. Length, attention, pilots, synchronization, control-channel coding and shared-model setup costs omitted. Frame sizes differ. CRC is byte-level error detection, not semantic similarity. Source reference and chrF never enter receiver decisions.',
        'selective_checkpoint_sha256':None if args.digital_only else sha(args.root/'selective/selective_best.pt'),
        'rows':score_rows(rows,args.text)}
    output=args.output or args.root/'user_examples'/('selective_'+str(time.time_ns())+'.json')
    dump(output,result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
