"""Validation and prospectively frozen fresh-test assessment. Never trains.
Fresh test requires a freeze written before opening the test split. All planned
methods/conditions, including unsuccessful candidates, are retained.
"""
import os
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import argparse,copy,hashlib,json,random,re,sys,time,zipfile
from pathlib import Path
import torch
from experiment import development,load_model,dump,sha
from selective_harq import SelectiveHarqSession,NEURAL_METHODS
from infer_harq import score_rows
from digital_channel import transmit
from evaluate_digital import payload_for,recover
from subword_codec import SubwordCodec


def record_key(row):return hashlib.sha256((str(row['article_id'])+'\0'+' '.join(row['text'].split())).encode()).hexdigest()[:20]


def summary(rows):
    output=[]
    fields=['chrf','accepted_chrf','exact_match','delivery_verified','data_complex_channel_uses','feedback_bits',
            'feedback_mask_bits','forward_control_bits','rounds','decoder_rounds','physical_transmissions',
            'erased_transmissions','numbers_equal','negation_equal']
    for method,snr,loss in sorted({(r['method'],r['snr_db'],r['packet_loss_probability']) for r in rows}):
        group=[r for r in rows if (r['method'],r['snr_db'],r['packet_loss_probability'])==(method,snr,loss)]
        output.append({'method':method,'snr_db':snr,'packet_loss_probability':loss,'rows':len(group),
                       **{k:sum(float(r.get(k,0)) for r in group)/len(group) for k in fields}})
    return output


def verify_freeze(root,freeze):
    for name,value in freeze['source_hashes'].items():
        if sha(root/name)!=value:raise ValueError('Frozen source changed: '+name)
    for name,value in freeze['weight_hashes'].items():
        if sha(root/name)!=value:raise ValueError('Frozen asset changed: '+name)


def score_record(row,reference):
    score_rows([row],reference)
    numbers=r'\d+(?:[.,]\d+)?';negation=r'\b(?:لا|لم|لن|ليس|ليست|غير|بدون)\b'
    row['numbers_equal']=re.findall(numbers,reference)==re.findall(numbers,row['reconstruction'])
    row['negation_equal']=re.findall(negation,reference)==re.findall(negation,row['reconstruction'])
    return row


def single_digital(codec,text,method,snr,seed,loss):
    payload,kind=payload_for(text,method,codec);ch=transmit(payload,snr,seed,kind=kind,packet_loss=loss,max_rounds=3)
    return {'method':method,'reconstruction':recover(ch,codec),'delivery_verified':ch['delivered'],
        'crc_accepted':ch['delivered'],'status':'ACK_ACCEPTED' if ch['delivered'] else 'RETRY_LIMIT_REACHED',
        'data_complex_channel_uses':ch['data_complex_channel_uses'],'feedback_bits':ch['feedback_bits'],
        'feedback_mask_bits':0,'forward_control_bits':0,'gain_manifest_bits':0,'crc_manifest_bits':0,
        'rounds':ch['rounds'],'decoder_rounds':ch['rounds'],'retransmission_requests':ch['rounds']-1,
        'retransmitted_frames':sum(t['physical_repetitions'] for t in ch['trace'][1:]),'trace':ch['trace'],
        'packet_loss_probability':loss,'physical_transmissions':sum(t['physical_repetitions'] for t in ch['trace']),
        'erased_transmissions':sum(t['erased_transmissions'] for t in ch['trace']),
        'received_transmissions':sum(t['physical_repetitions']-t['erased_transmissions'] for t in ch['trace']),
        'crc_note':'CRC inside coded data; already counted. Ideal ACK/NACK one bit per round.'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--base-path',type=Path)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--validation-n',type=int,default=16)
    ap.add_argument('--reserved-test',action='store_true');ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--shard-snr',type=float,choices=[-6,0,6],help='Independent predeclared SNR shard; merge all three afterwards')
    args=ap.parse_args();torch.set_num_threads(4);root=args.root;out=args.output;out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'selective/PROTOCOL.json').read_text())
    if args.reserved_test:
        freeze=json.loads((root/'selective/FROZEN_FOR_TEST.json').read_text());verify_freeze(root,freeze)
        if (out/'COMPLETE.json').is_file():raise ValueError('Test completed: audit the saved rows, do not rerun to select outcomes.')
        dump(out/'protocol.json',freeze);intent=copy.deepcopy(freeze['test_intent']);excluded=set(freeze['excluded_test_ids'])
        if args.shard_snr is not None:
            assert args.shard_snr in intent['snr_db'];intent['snr_db']=[args.shard_snr]
        # First test-text access happens only after the prospective freeze.
        with zipfile.ZipFile(root/'parent/dataset_source.zip') as archive:
            name=next(n for n in archive.namelist() if Path(n).name=='test.jsonl')
            all_test=[json.loads(s) for s in archive.read(name).decode().splitlines() if s.strip()]
        training_articles=set(freeze['excluded_trainval_article_ids']);training_texts=set(freeze['excluded_trainval_text_hashes'])
        pool=[r for r in all_test if record_key(r) not in excluded and str(r['article_id']) not in training_articles
              and hashlib.sha256(' '.join(r['text'].split()).encode()).hexdigest() not in training_texts]
        random.Random(intent['selection_seed']).shuffle(pool)
    else:
        freeze=None;pool=None
        intent={'trials':1,'snr_db':[-6,0,6],'packet_loss':[.3],'methods':list(NEURAL_METHODS),'sentences':args.validation_n}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=load_model(root/'parent',root/'source',device,args.base_path)
    if pool is None:selected=development(root/'parent',model.tokenizer,model.max_tokens,0,args.validation_n)['validation']
    else:
        selected=[r for r in pool if 4<=len(model.tokenizer(r['text'])['input_ids'])<=model.max_tokens][:intent['sentences']]
        if len(selected)!=intent['sentences']:raise ValueError('Not enough eligible fresh test sentences')
    selection={'ids':[record_key(r) for r in selected],'article_ids':[str(r['article_id']) for r in selected],
               'references':[r['text'] for r in selected],'scope':'fresh_test' if args.reserved_test else 'validation'}
    if args.reserved_test:
        training=json.loads((root/'selective/training_config.json').read_text())
        assert set(selection['ids']).isdisjoint(training['train_ids']+training['validation_ids']+list(excluded))
    if (out/'selection.json').is_file():assert json.loads((out/'selection.json').read_text())==selection
    else:dump(out/'selection.json',selection)
    state=torch.load(root/'receiver/receiver_best.pt',map_location=device,weights_only=True)
    learned=torch.load(root/'selective/selective_best.pt',map_location=device,weights_only=True);cfg=protocol['protocol']
    session=SelectiveHarqSession(model,state,learned,cfg['initial_fraction'],cfg['round_capacity_fraction'],cfg['risk_threshold'])
    codec=SubwordCodec(root/'parent/tokenizer/spiece.model');rows=[];path=out/'trials.jsonl'
    if path.is_file():rows=[json.loads(s) for s in path.read_text().splitlines() if s]
    seen={(r['method'],r['snr_db'],r['packet_loss_probability'],r['position'],r['trial']) for r in rows}
    start_time=time.monotonic();batches=[]
    for start in range(0,len(selected),args.batch_size):
        texts=[r['text'] for r in selected[start:start+args.batch_size]];z,a,crc=session.prepare(texts);batches.append((start,z,a,crc))
    with path.open('a',encoding='utf-8') as handle:
        for loss in intent['packet_loss']:
            for snr in intent['snr_db']:
                for trial in range(intent['trials']):
                    for method in intent['methods']:
                        for start,z,a,crc in batches:
                            positions=list(range(start,start+len(z)))
                            missing=[i for i,pos in enumerate(positions) if (method,snr,loss,pos,trial) not in seen]
                            if not missing:continue
                            indices=torch.tensor(missing,device=device);seeds=[61044+100003*trial+13*positions[i] for i in missing]
                            if method in NEURAL_METHODS:
                                measured=session.receive(z[indices],a[indices],[crc[i] for i in missing],snr,seeds,loss,3,method)
                            else:
                                measured=[single_digital(codec,selected[positions[i]]['text'],method,snr,seeds[j],loss) for j,i in enumerate(missing)]
                            for local,row in zip(missing,measured):
                                pos=positions[local];reference=selected[pos]['text']
                                row.update(position=pos,trial=trial,snr_db=snr,seed=61044+100003*trial+13*pos,packet_loss_probability=loss,
                                    reference=reference,record_id=record_key(selected[pos]),article_id=str(selected[pos]['article_id']),scope=selection['scope'])
                                score_record(row,reference);handle.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');handle.flush()
                                rows.append(row);seen.add((method,snr,loss,pos,trial))
                            print(selection['scope'],method,'loss',loss,'SNR',snr,'trial',trial,'through',positions[-1]+1,
                                  'rows',len(rows),'seconds',round(time.monotonic()-start_time,1),flush=True)
                        dump(out/'summary.json',summary(rows))
    expected=len(selected)*intent['trials']*len(intent['snr_db'])*len(intent['packet_loss'])*len(intent['methods']);assert len(rows)==expected
    if args.reserved_test:verify_freeze(root,freeze)
    dump(out/'COMPLETE.json',{'completed':True,'actual_rows':len(rows),'expected_rows':expected,'scope':selection['scope'],
        'test_used_for_training':False,'elapsed_seconds':time.monotonic()-start_time,'device':str(device),'torch':torch.__version__,
        'python':sys.version.split()[0],'batch_size':args.batch_size,'shard_snr':args.shard_snr,
        'model_selection_after_test':False,'summary':summary(rows)})
    print('SELECTIVE_EVALUATION_COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
