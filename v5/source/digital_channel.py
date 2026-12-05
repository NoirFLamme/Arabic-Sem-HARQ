"""Explicit conventional reference: CRC, K=7 rate-1/2 code, soft Viterbi HARQ.

This is a separately labelled digital baseline, never a silent semantic repair.
One BPSK symbol uses one complex channel use at unit energy. Perfect CSI,
ideal frame synchronization and reliable one-bit ACK/NACK are declared.
References: MathWorks convolutional-code documentation; Sionna Viterbi docs.
"""
import math
import struct
import zlib
import numpy as np

GENERATORS=(0o171,0o133)
_NEXT=np.arange(64,dtype=np.int64)
_PREV=np.stack([_NEXT>>1,(_NEXT>>1)|32],axis=1)
_INPUT=(_NEXT&1)[:,None]
_REG=(_PREV<<1)|_INPUT
_BRANCH=np.empty((64,2,2),dtype=np.int8)
for _s in range(64):
    for _p in range(2):
        for _g,generator in enumerate(GENERATORS):
            _BRANCH[_s,_p,_g]=(int(_REG[_s,_p])&generator).bit_count()%2
_SIGNS=1-2*_BRANCH


def encode(bits):
    bits=np.asarray(bits,dtype=np.uint8)
    if np.any(bits>1):raise ValueError('Expected binary bits')
    data=np.concatenate([bits,np.zeros(6,dtype=np.uint8)])
    output=np.empty(len(data)*2,dtype=np.uint8);state=0
    for i,b in enumerate(data):
        register=(state<<1)|int(b)
        output[2*i:2*i+2]=[(register&g).bit_count()%2 for g in GENERATORS]
        state=register&63
    assert state==0
    return output


def decode(llr):
    """Positive LLR means bit zero. Terminated full-block ML sequence."""
    llr=np.asarray(llr,dtype=np.float64)
    if llr.ndim!=1 or len(llr)%2 or not np.isfinite(llr).all():raise ValueError('Bad LLR vector')
    llr=llr.reshape(-1,2);metric=np.full(64,-np.inf);metric[0]=0
    history=np.empty((len(llr),64),dtype=np.uint8)
    for i,pair in enumerate(llr):
        candidates=metric[_PREV]+np.sum(_SIGNS*pair,axis=-1)
        chosen=np.argmax(candidates,axis=1)
        metric=candidates[np.arange(64),chosen]
        metric-=metric.max()
        history[i]=chosen
    bits=np.empty(len(llr),dtype=np.uint8);state=0
    for i in range(len(llr)-1,-1,-1):
        bits[i]=state&1;state=int(_PREV[state,history[i,state]])
    if state!=0:raise RuntimeError('Invalid starting state')
    return bits[:-6]


def frame(payload,kind=0):
    if not isinstance(payload,bytes) or len(payload)>65535:raise ValueError('Bad payload')
    body=b'AS'+bytes([1,kind])+struct.pack('!H',len(payload))+payload
    return body+struct.pack('!I',zlib.crc32(body)&0xffffffff)


def parse_frame(data):
    if len(data)<10 or data[:3]!=b'AS\x01':return None
    n=struct.unpack('!H',data[4:6])[0]
    if len(data)!=n+10:return None
    if zlib.crc32(data[:-4])&0xffffffff!=struct.unpack('!I',data[-4:])[0]:return None
    return {'kind':data[3],'payload':data[6:-4]}


def channel_llr(codeword,snr_db,rng,repetitions=1,packet_loss=0.,noiseless=False):
    """Independent per-symbol Rician K=2 fading and complex Gaussian noise.
    Full-frame erasure is an optional additional experiment, default zero.
    Repetitions are independent physical transmissions and all are charged.
    """
    codeword=np.asarray(codeword,dtype=np.uint8)
    if repetitions<1 or not 0<=packet_loss<=1:raise ValueError('Bad channel setting')
    tx=1-2*codeword.astype(np.float64)
    n0=10.**(-float(snr_db)/10.)
    llr=np.zeros(len(tx));erased=0
    for _ in range(repetitions):
        lost=rng.random()<packet_loss
        h=math.sqrt(2/3)+(rng.standard_normal(len(tx))+1j*rng.standard_normal(len(tx)))/math.sqrt(6)
        noise=np.zeros(len(tx),dtype=np.complex128) if noiseless else (rng.standard_normal(len(tx))+1j*rng.standard_normal(len(tx)))*math.sqrt(n0/2)
        y=h*tx+noise
        if lost:erased+=1
        else:llr+=4*np.real(h.conj()*y)/n0
    return llr,{'data_complex_channel_uses':len(tx)*repetitions,'erased_transmissions':erased}


def transmit(payload,snr_db,seed=44,kind=0,max_rounds=3,packet_loss=0.,noiseless=False):
    """Receiver accepts only parsed CRC-valid frames. Failed delivery stays None.

    The repetition rule is fixed before evaluation, not tuned per test sentence.
    Cumulative soft combining; every frame, termination bit and ACK is charged.
    """
    raw=frame(payload,kind);bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8));coded=encode(bits)
    rng=np.random.default_rng(seed);llr=np.zeros(len(coded));uses=0;feedback=0;trace=[];result=None
    initial=4 if snr_db<0 else (2 if snr_db<6 else 1)
    for r in range(max_rounds):
        repetitions=initial*(2**r)
        part,cost=channel_llr(coded,snr_db,rng,repetitions,packet_loss,noiseless)
        llr+=part;uses+=cost['data_complex_channel_uses']
        candidate=np.packbits(decode(llr)).tobytes()
        parsed=parse_frame(candidate)
        feedback+=1
        trace.append({'round':r+1,'physical_repetitions':repetitions,**cost,'crc_passed':parsed is not None})
        if parsed is not None:result=parsed;break
    return {'payload':None if result is None else result['payload'],'kind':None if result is None else result['kind'],
        'delivered':result is not None,'data_complex_channel_uses':uses,'feedback_bits':feedback,
        'gain_manifest_bits':0,'rounds':len(trace),'trace':trace,'frame_bytes':len(raw),
        'coded_bits':len(coded),'packet_loss_probability':packet_loss,'snr_db':float(snr_db)}
