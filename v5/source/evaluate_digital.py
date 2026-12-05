"""Conventional raw/compressed text references on exactly the same dev rows.

No neural scores are substituted. Failure gets empty output and zero chrF.
"""
import argparse,csv,json,sys,zlib,hashlib
from pathlib import Path
import numpy as np
from digital_channel import transmit

def load_development(dataset,limit):
    import zipfile,random
    with zipfile.ZipFile(dataset) as z:
        name=next(n for n in z.namelist() if Path(n).name=='validation.jsonl')
        rows=[json.loads(x) for x in z.read(name).decode().splitlines() if x.strip()]
    random.Random(403).shuffle(rows)
    return rows[:limit]

def payload_for(text,method,subword=None):
    if method=='adaptive_subword_coded_harq':
        if subword is None:raise ValueError('Shared subword vocabulary required')
        return subword.choose_payload(text)
    raw=text.encode('utf-8')
    return (raw,0) if method=='utf8_coded_harq' else (zlib.compress(raw,9),1)

def recover(result,subword=None):
    if not result['delivered']:return ''
    try:
        if result['kind'] in [2,3]:
            if subword is None:return ''
            return subword.recover(result['payload'],result['kind'])
        raw=result['payload'] if result['kind']==0 else zlib.decompress(result['payload'])
        return raw.decode('utf-8',errors='strict')
    except (UnicodeDecodeError,zlib.error,ValueError):return ''

def summarize(rows):
    summary=[]
    for method in sorted({r['method'] for r in rows}):
        for snr in [-6.,0.,6.]:
            group=[r for r in rows if r['method']==method and float(r['snr_db'])==snr]
            if group:summary.append({'method':method,'snr_db':snr,'trials':len(group),
                **{k:sum(float(r[k]) for r in group)/len(group) for k in ['chrf','exact_match','delivered','data_complex_channel_uses','feedback_bits','rounds']}})
    return summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validation-cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--trials',type=int,default=3);ap.add_argument('--limit',type=int,default=32)
    ap.add_argument('--vocabulary',type=Path)
    args=ap.parse_args()
    import torch
    from sacrebleu.metrics import CHRF
    cache=torch.load(args.validation_cache,map_location='cpu',weights_only=True)[:args.limit]
    metric=CHRF(word_order=0);out=args.output;out.mkdir(parents=True,exist_ok=True)
    methods=['utf8_coded_harq','compressed_utf8_coded_harq']
    subword=None
    if args.vocabulary:
        from subword_codec import SubwordCodec
        subword=SubwordCodec(args.vocabulary);methods.append('adaptive_subword_coded_harq')
    protocol={'scope':'development conventional references; fixed before reserved evaluation','methods':methods,'snr_db':[-6,0,6],
        'trials':args.trials,'references':[r['text'] for r in cache],'seed_rule':'301000 + position*100 + trial',
        'channel':'Rician K=2 per complex channel use, complex AWGN; unit symbol energy; coherent BPSK',
        'code':'constraint length 7, rate 1/2, octal 171/133, zero termination, full-block soft Viterbi',
        'harq':'up to 3 decoder rounds; initial independent repetitions 4/2/1 at -6/0/6 dB; double per next round; cumulative LLR',
        'packet_loss':0,'frame':'AS magic, version, kind, uint16 payload length, payload, CRC32; all transmitted coded',
        'side_information':'Perfect receiver CSI, known frame boundaries, ideal synchronization and reliable 1-bit ACK/NACK per decoder round. These costs omit CSI acquisition and synchronization pilots.',
        'test_read':False,'no_training':True,'failure_scoring':'empty output, zero chrF; no removal of failed trials'}
    if subword:protocol['shared_vocabulary_bytes_excluded_from_per_message_totals']=subword.shared_vocabulary_bytes
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    rows=[];file=out/'trials.csv'
    with file.open('w',encoding='utf-8',newline='') as f:
        writer=None
        for snr in [-6.,0.,6.]:
            for i,r in enumerate(cache):
                for trial in range(args.trials):
                    for method in methods:
                        payload,kind=payload_for(r['text'],method,subword)
                        result=transmit(payload,snr,seed=301000+i*100+trial,kind=kind)
                        hyp=recover(result,subword)
                        row={'method':method,'snr_db':snr,'position':i,'trial':trial,'article_id':r['article_id'],
                            'reference':r['text'],'reconstruction':hyp,'chrf':metric.sentence_score(hyp,[r['text']]).score if hyp else 0.,
                            'exact_match':int(hyp==r['text']),'delivered':int(result['delivered']),
                            'data_complex_channel_uses':result['data_complex_channel_uses'],'feedback_bits':result['feedback_bits'],
                            'gain_manifest_bits':0,'rounds':result['rounds'],'frame_bytes':result['frame_bytes'],
                            'trace':json.dumps(result['trace'])}
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);f.flush();rows.append(row)
                if (i+1)%8==0:print('DIGITAL',snr,i+1,'/',len(cache),flush=True)
            (out/'summary.json').write_text(json.dumps(summarize(rows),indent=2))
    (out/'COMPLETE.json').write_text(json.dumps({'completed':True,'rows':len(rows),'test_read':False,'failed_rows_included':True},indent=2))
    print(json.dumps(summarize(rows),indent=2))

if __name__=='__main__':main()
