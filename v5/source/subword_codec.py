"""Lossless Arabic subword reference with explicitly transmitted text corrections.

The shared 2.35 MB SentencePiece vocabulary is an amortized setup cost, not free
compression. This is source coding, not neural semantic feature recovery.
"""
import difflib,hashlib,zlib
from pathlib import Path
import sentencepiece as spm

def put_int(value):
    if value<0:raise ValueError('Negative integer')
    out=bytearray()
    while value>=128:out.append((value&127)|128);value>>=7
    out.append(value);return bytes(out)

def get_int(data,pos):
    value=0
    for shift in range(0,35,7):
        if pos>=len(data):raise ValueError('Truncated integer')
        byte=data[pos];pos+=1;value|=(byte&127)<<shift
        if byte<128:return value,pos
    raise ValueError('Oversized integer')

class SubwordCodec:
    def __init__(self,path):
        path=Path(path);self.processor=spm.SentencePieceProcessor(model_file=str(path))
        self.tag=hashlib.sha256(path.read_bytes()).digest()[:4]
        self.shared_vocabulary_bytes=path.stat().st_size

    def encode(self,text):
        ids=self.processor.encode(text,out_type=int);base=self.processor.decode(ids)
        out=bytearray(self.tag);out+=put_int(len(ids))
        for token in ids:out+=put_int(token)
        edits=[op for op in difflib.SequenceMatcher(None,base,text,autojunk=False).get_opcodes() if op[0]!='equal']
        out+=put_int(len(edits));previous=0
        for _,i,j,k,l in edits:
            raw=text[k:l].encode('utf-8')
            out+=put_int(i-previous)+put_int(j-i)+put_int(len(raw))+raw;previous=j
        return bytes(out)

    def decode(self,data):
        if data[:4]!=self.tag:raise ValueError('Shared Arabic vocabulary differs')
        n,pos=get_int(data,4)
        if n>65535:raise ValueError('Too many tokens')
        ids=[]
        for _ in range(n):
            token,pos=get_int(data,pos)
            if token>=self.processor.vocab_size():raise ValueError('Unknown token ID')
            ids.append(token)
        base=self.processor.decode(ids);count,pos=get_int(data,pos);parts=[];previous=0
        for _ in range(count):
            delta,pos=get_int(data,pos);deleted,pos=get_int(data,pos);size,pos=get_int(data,pos)
            start=previous+delta;end=start+deleted
            if not previous<=start<=end<=len(base) or pos+size>len(data):raise ValueError('Bad correction span')
            parts.append(base[previous:start]);parts.append(data[pos:pos+size].decode('utf-8'));pos+=size;previous=end
        parts.append(base[previous:])
        if pos!=len(data):raise ValueError('Trailing bytes')
        return ''.join(parts)

    def choose_payload(self,text):
        raw=text.encode('utf-8');tokens=self.encode(text)
        candidates=[(raw,0),(zlib.compress(raw,9),1),(tokens,2),(zlib.compress(tokens,9),3)]
        return min(candidates,key=lambda x:len(x[0]))

    def recover(self,payload,kind):
        if kind==0:return payload.decode('utf-8')
        if kind==1:return zlib.decompress(payload).decode('utf-8')
        if kind==2:return self.decode(payload)
        if kind==3:return self.decode(zlib.decompress(payload))
        raise ValueError('Unknown source-coding kind')
