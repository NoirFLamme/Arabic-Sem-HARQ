"""High-cost analog control: fixed nominal combined SNR 14 dB, not a free gain."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib
from pathlib import Path
import torch
from experiment import load_model,evaluate,dump,sha
from receiver import Receiver

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--validation-cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--base-path',type=Path);args=ap.parse_args()
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(args.parent,args.source,device,args.base_path)
    state=torch.load(args.checkpoint,map_location=device,weights_only=True)
    mean,var,scores=[state[k].to(device) for k in ['mean','variance','scores']]
    receiver=Receiver(mean,var).to(device);receiver.load_state_dict(state['receiver']);receiver.eval()
    cache=torch.load(args.validation_cache,map_location='cpu',weights_only=True)
    args.output.mkdir(exist_ok=True,parents=True)
    protocol={'scope':'development high-cost analog sensitivity control','test_read':False,
        'receiver_checkpoint_sha256':sha(args.checkpoint),'source_sha256':sha(Path(__file__)),
        'methods':['lmmse_reliable','denoiser_reliable'],'snr_db':[-6,0,6],
        'physical_repetitions':{'-6':100,'0':26,'6':7},'nominal_combined_snr_target_db':14,
        'budget_note':'Every repeated symbol charged. Single preplanned burst, no free extra energy or side-information.',
        'perfect_receiver_csi':True,'gain_manifest_bits':32,'feedback_bits':0,
        'original_three_stage_paper_budget':False,'validation_rows':len(cache[:16])}
    dump(args.output/'protocol.json',protocol)
    summary=evaluate(model,receiver,cache,mean,var,scores,args.output,16,methods=protocol['methods'])
    selected=[r for r in summary if r['method']=='denoiser_reliable']
    dump(args.output/'RUN_FINISHED.json',{'execution_finished':True,'test_read':False,
        'quality_gate_all_snr_chrf80':len(selected)==3 and min(r['chrf'] for r in selected)>=80,'summary':summary})
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
