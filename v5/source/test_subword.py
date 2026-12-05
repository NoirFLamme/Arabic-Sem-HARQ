"""Exact original text must survive normalization, unknown symbols and spacing."""
import argparse,json,random,string
from pathlib import Path
from subword_codec import SubwordCodec,put_int,get_int

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--vocabulary',type=Path,required=True);args=ap.parse_args()
    codec=SubwordCodec(args.vocabulary)
    cases=['شمسان لا ياكل الحرام','درجة حرارة الجهاز 85 ولا يجب تشغيله.','  نص  بمسافات\nمتعددة\t  ',
        'لا تفتح الصمام رقم ٣ قبل الساعة 12:30.','عربي English こんにちは 😀 🛰️','', '<extra_id_0> & <script>', 'أ إ آ ا ة ه ى ي']
    rng=random.Random(176)
    for _ in range(100):cases.append(''.join(rng.choice('ابجد هوزحطي\n\t0123456789'+string.punctuation+'🙂') for _ in range(rng.randrange(1,180))))
    for text in cases:
        payload=codec.encode(text);assert codec.decode(payload)==text
        selected,kind=codec.choose_payload(text);assert codec.recover(selected,kind)==text
        assert len(selected)<=len(text.encode('utf-8'))
    for n in [0,1,127,128,16383,16384,2**31-1]:
        b=put_int(n);value,pos=get_int(b,0);assert value==n and pos==len(b)
    try:codec.decode(b'BAD!'+codec.encode('عربي')[4:]);raise AssertionError('Wrong codebook accepted')
    except ValueError:pass
    print(json.dumps({'exact_text_roundtrips':len(cases),'normalization_corrections_transmitted':True,
        'unknown_unicode_preserved':True,'wrong_codebook_rejected':True,'shared_vocabulary_bytes':codec.shared_vocabulary_bytes},indent=2))

if __name__=='__main__':main()
