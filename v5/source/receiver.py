"""Frozen-language receiver experiment. No access to source tokens at inference."""
import math
import torch
from torch import nn


class Receiver(nn.Module):
    def __init__(self, mean, variance, width=128, layers=2, max_tokens=96):
        super().__init__()
        dim=mean.numel()
        self.register_buffer('mean',mean.float().clone())
        self.register_buffer('std',variance.float().clamp_min(1e-4).sqrt())
        self.input=nn.Linear(dim*2,width)
        self.position=nn.Embedding(max_tokens,width)
        layer=nn.TransformerEncoderLayer(width,4,width*3,dropout=.05,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output=nn.Linear(width,dim)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self, posterior, precision, attention):
        reliability=precision*self.std.square()
        x=torch.cat([(posterior-self.mean)/self.std,torch.log1p(reliability).clamp_max(12)],-1)
        h=self.input(x)+self.position(torch.arange(x.shape[1],device=x.device))[None]
        h=self.context(h,src_key_padding_mask=~attention.bool())
        # Exact clean-input bypass in the infinite precision limit. It prevents
        # changing the already working intact feature path.
        uncertainty=(1+reliability).reciprocal().sqrt()
        return posterior+self.output(h)*self.std*uncertainty


def observe(z, attention, snr_db, generator, fraction=1., rounds=1, scores=None, noiseless=False):
    """Rician K=2, unit mean transmit symbol energy, perfect receiver CSI.

    Return sufficient statistics only. The receiver never gets clean features.
    All active rounds repeat the selected coordinates; fixed-budget benchmark.
    """
    b,t,d=z.shape
    symbols=torch.view_as_complex(z.reshape(b,t,d//2,2).contiguous())
    valid=attention.bool()[:,:,None].expand(b,t,d//2)
    if scores is None: scores=torch.ones(d//2,device=z.device)
    ranking=scores.argsort(descending=True)
    count=max(1,math.ceil(d//2*fraction))
    selected=torch.zeros_like(valid);selected[:,:,ranking[:count]]=valid[:,:,ranking[:count]]
    energy=(symbols.abs().square()*selected).sum((1,2),keepdim=True)
    n=selected.sum((1,2),keepdim=True)
    scale=(n/energy.clamp_min(1e-12)).sqrt()
    num=torch.zeros_like(symbols);p=torch.zeros_like(symbols.real)
    n0=10.**(-float(snr_db)/10)
    for _ in range(rounds):
        def rand():return torch.randn(symbols.shape,device=z.device,generator=generator)
        h=math.sqrt(2/3)+torch.complex(rand(),rand())/math.sqrt(6)
        noise=torch.zeros_like(symbols) if noiseless else torch.complex(rand(),rand())*math.sqrt(n0/2)
        gain=h*scale
        y=(gain*symbols+noise)*selected
        num+=gain.conj()*y/n0
        p+=gain.abs().square()*selected/n0
    return torch.view_as_real(num).flatten(-2)*2,p.repeat_interleave(2,-1)*2,{
        'data_complex_channel_uses':n.flatten()*rounds,
        'feedback_bits':torch.full((b,),max(0,rounds-1),device=z.device),
        'gain_manifest_bits':torch.full((b,),32*rounds,device=z.device),
        'rounds':rounds}


def posterior(numerator,precision,mean,variance):
    inv=variance.clamp_min(1e-4).reciprocal()
    return (numerator+mean*inv)/(precision+inv)
