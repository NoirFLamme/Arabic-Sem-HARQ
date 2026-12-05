"""Arbitrary-coordinate Rician K=2 / AWGN link with charged frame erasures.
Per-message generators give padding-independent, paired-policy noise streams.
Only received sufficient statistics, CSI, masks and gains reach the decoder.
"""
import math
import numpy as np
import torch


class SelectiveChannel:
    def __init__(self,z,attention,snr_db,seeds,packet_loss):
        if not 0<=packet_loss<=1 or len(seeds)!=len(z):raise ValueError('Invalid channel configuration')
        self.symbols=torch.view_as_complex(z.reshape(*z.shape[:2],-1,2).contiguous())
        self.valid=attention.bool()[:,:,None].expand_as(self.symbols)
        self.lengths=attention.sum(-1).tolist()
        self.generators=[torch.Generator(device=z.device).manual_seed(int(s)) for s in seeds]
        self.packet_loss,self.n0=packet_loss,10.**(-float(snr_db)/10.)
        self.numerator=torch.zeros_like(self.symbols);self.precision=torch.zeros_like(self.symbols.real)
        self.frame_counts=[0]*len(z)

    def send(self,selected,repetitions,active=None):
        selected=selected.bool()&self.valid
        active=selected.flatten(1).any(-1) if active is None else active.bool()
        if (selected.flatten(1).sum(-1)[active]==0).any():raise ValueError('Empty active frame')
        report=[]
        for i,length in enumerate(self.lengths):
            count=int(selected[i].sum()) if bool(active[i]) else 0
            received=lost_count=0;frames=[]
            if count:
                tx=self.symbols[i,:length];mask=selected[i,:length]
                scale=(count/(tx.abs().square()*mask).sum().clamp_min(1e-12)).sqrt();gen=self.generators[i]
                for _ in range(repetitions):
                    lost=bool(torch.rand((),device=tx.device,generator=gen)<self.packet_loss) if self.packet_loss else False
                    def rand():return torch.randn(tx.shape,device=tx.device,generator=gen)
                    h=math.sqrt(2/3)+torch.complex(rand(),rand())/math.sqrt(6)
                    noise=torch.complex(rand(),rand())*math.sqrt(self.n0/2);gain=h*scale
                    y=(gain*tx+noise)*mask
                    if not lost:
                        self.numerator[i,:length]+=gain.conj()*y/self.n0
                        self.precision[i,:length]+=gain.abs().square()*mask/self.n0;received+=1
                    else:lost_count+=1
                    self.frame_counts[i]+=1;frames.append({'copy':self.frame_counts[i],'erased':lost})
            report.append({'physical_transmissions':repetitions if count else 0,'received_transmissions':received,
                'erased_transmissions':lost_count,'features_per_frame':count,'data_complex_channel_uses':count*repetitions,'frames':frames})
        return report

    def statistics(self):
        return torch.view_as_real(self.numerator).flatten(-2)*2,self.precision.repeat_interleave(2,-1)*2


def stable_top_mask(scores,eligible,counts):
    values=scores.expand_as(eligible).flatten(1).masked_fill(~eligible.flatten(1),-torch.inf)
    rank=values.argsort(dim=-1,descending=True,stable=True).argsort(dim=-1)
    return ((rank<counts[:,None])&eligible.flatten(1)).reshape(eligible.shape)


def select_features(sent,valid,risk,importance,capacity,threshold=.5,initial=False):
    """Receiver: damaged repairs first, then unseen FIR; spare slots recheck risk.
    Spare-capacity rechecks are an explicit practical adaptation of the paper.
    """
    if initial:
        chosen=stable_top_mask(importance,valid,capacity)
        return chosen,torch.zeros_like(chosen),chosen,torch.zeros_like(chosen)
    repair=stable_top_mask(risk+importance*1e-6,sent&valid&(risk>=threshold),capacity)
    left=(capacity-repair.flatten(1).sum(-1)).clamp_min(0)
    new=stable_top_mask(importance,~sent&valid,left)
    left=(left-new.flatten(1).sum(-1)).clamp_min(0)
    fallback=stable_top_mask(risk+importance*1e-6,sent&valid&~repair,left)
    return repair|new|fallback,repair,new,fallback


def sender_selection(requested,sent,valid,importance,capacity):
    """Transmitter gets binary feedback, never receiver's float distortion."""
    if requested.dtype!=torch.bool or (requested&(~sent|~valid)).any():raise ValueError('Bad binary request mask')
    n=requested.flatten(1).sum(-1)
    if (n>capacity).any():raise ValueError('Request exceeds capacity')
    return requested|stable_top_mask(importance,valid&~sent,capacity-n)


def mask_to_hex(mask,valid):
    return np.packbits(mask[valid].detach().cpu().numpy().astype(np.uint8)).tobytes().hex()


def mask_from_hex(payload,valid):
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(payload),dtype=np.uint8))
    if len(bits)!=int(valid.sum()):raise ValueError('Bad feedback length')
    out=torch.zeros_like(valid);out[valid]=torch.from_numpy(bits.copy()).to(device=valid.device,dtype=torch.bool)
    return out
