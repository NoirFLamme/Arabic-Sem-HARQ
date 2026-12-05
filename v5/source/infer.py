"""One Arabic sentence, actual noisy-channel reconstruction, labelled methods."""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,hashlib,json,math,time
from pathlib import Path
import torch
from transformers.modeling_outputs import BaseModelOutput
from sacrebleu.metrics import CHRF
from experiment import load_model,sha,dump
from receiver import Receiver,observe,posterior
from erasure_receiver import observe_with_packet_loss
from digital_channel import transmit
from evaluate_digital import payload_for,recover
from subword_codec import SubwordCodec

def check_manifest(root):
    manifest=root/'MANIFEST.json'
    if not manifest.is_file():return
    for name,expected in json.loads(manifest.read_text())['sha256'].items():
        if name.startswith(('parent/','source/','receiver/')):
            if sha(root/name)!=expected:raise ValueError('Package file changed: '+name)

@torch.no_grad()
def reconstruct_neural(model,state,text,snr,seed,protected=True,packet_loss=0.):
    mean,var,scores=[state[k].to(model.device) for k in ['mean','variance','scores']]
    receiver=Receiver(mean,var).to(model.device);receiver.load_state_dict(state['receiver']);receiver.eval()
    x,a=model.batch([text]);z=model.encode(x,a)
    copies=math.ceil(10**(14/10)/10**(snr/10)) if protected else 3
    num,p,cost=observe_with_packet_loss(z,a,snr,torch.Generator(device=model.device).manual_seed(seed),
        rounds=copies,scores=scores,packet_loss=packet_loss)
    observed=bool(cost['received_transmissions'][0]>0)
    if observed:
        latent=receiver(posterior(num,p,mean,var),p,a)
        restored=model.codec.decode(latent,torch.ones_like(latent),a)
        ids=model.language.generate(encoder_outputs=BaseModelOutput(last_hidden_state=restored),attention_mask=a,
            max_new_tokens=model.max_tokens+16,num_beams=1,do_sample=False,use_cache=True)
        hyp=model.tokenizer.decode(ids[0],skip_special_tokens=True)
    else:hyp=''
    return {'method':'neural_protected' if protected else 'neural_three_copies','reconstruction':hyp,
        'data_complex_channel_uses':int(cost['data_complex_channel_uses'][0]),
        'feedback_bits':0 if protected else 2,'gain_manifest_bits':32 if protected else 96,
        'physical_repetitions':copies,'decoder_rounds':1 if protected else 3,
        'packet_loss_probability':packet_loss,'erased_transmissions':int(cost['erased_transmissions'][0]),
        'received_transmissions':int(cost['received_transmissions'][0]),'physical_transmissions':copies,
        'frame_trace':cost['frame_trace'],'delivery_observed':observed,
        'delivery_verified':False,'note':'Experimental neural reconstruction. No checksum verifies its meaning or wording.'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--text',required=True)
    ap.add_argument('--snr',type=float,choices=[-6,0,6],default=6);ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--packet-loss',type=float,default=0.);ap.add_argument('--digital-only',action='store_true');ap.add_argument('--base-path',type=Path)
    ap.add_argument('--output',type=Path);args=ap.parse_args()
    if not args.text.strip():raise ValueError('Enter a nonempty Arabic sentence.')
    if not 0<=args.packet_loss<=1:raise ValueError('Packet-loss probability must be between zero and one.')
    root=args.root;check_manifest(root);torch.set_num_threads(4)
    metric=CHRF(word_order=0);rows=[]
    if not args.digital_only:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=load_model(root/'parent',root/'source',device,args.base_path)
        state=torch.load(root/'receiver'/'receiver_best.pt',map_location=device,weights_only=True)
        rows.append(reconstruct_neural(model,state,args.text,args.snr,args.seed,packet_loss=args.packet_loss))
    subword=SubwordCodec(root/'parent/tokenizer/spiece.model')
    for method in ['utf8_coded_harq','compressed_utf8_coded_harq','adaptive_subword_coded_harq']:
        payload,kind=payload_for(args.text,method,subword)
        channel=transmit(payload,args.snr,args.seed,kind=kind,packet_loss=args.packet_loss)
        rows.append({'method':method,'reconstruction':recover(channel,subword),'data_complex_channel_uses':channel['data_complex_channel_uses'],
            'feedback_bits':channel['feedback_bits'],'gain_manifest_bits':0,'decoder_rounds':channel['rounds'],
            'delivery_verified':channel['delivered'],'trace':channel['trace'],
            'packet_loss_probability':args.packet_loss,
            'physical_transmissions':sum(r['physical_repetitions'] for r in channel['trace']),
            'erased_transmissions':sum(r['erased_transmissions'] for r in channel['trace']),
            'received_transmissions':sum(r['physical_repetitions']-r['erased_transmissions'] for r in channel['trace']),
            'note':'Conventional coded text, independently labelled; no neural reconstruction or training.'})
    for row in rows:
        hyp=row['reconstruction'];row['chrf']=metric.sentence_score(hyp,[args.text]).score if hyp else 0.
        row['exact_match']=hyp==args.text
    result={'reference':args.text,'snr_db':args.snr,'seed':args.seed,'packet_loss_probability':args.packet_loss,
        'neural_packet_loss':args.packet_loss,'digital_packet_loss':args.packet_loss,
        'loss_model':'independent whole-frame loss per physical transmission; neural frame is a complete feature copy, coded frame is its coded payload; unequal frame lengths are explicitly not normalized',
        'scope':'one demonstration, not an independent performance estimate','training_performed':False,
        'receiver_checkpoint_sha256':None if args.digital_only else sha(root/'receiver'/'receiver_best.pt'),
        'side_information':'Perfect CSI. Neural path additionally uses reliable scale and attention/length metadata. Digital frame boundaries and ACK/NACK are ideal. CSI acquisition and synchronization pilots omitted.',
        'rows':rows}
    output=args.output or root/'user_examples'/('sentence_'+str(time.time_ns())+'.json');dump(output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
