"""Four-dense receiver-only FDE with calibrated corruption probabilities.
Auxiliary four-dense MINE critic and clean reconstruction are training-only.
Supervised calibration and analytic-prior residual are Arabic adaptations;
this is not a bit-identical reproduction of paper FDE/Gumbel training.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SelectiveFDE(nn.Module):
    def __init__(self,real_dim=128,width=128):
        super().__init__();self.real_dim=real_dim
        self.trunk=nn.Sequential(nn.Linear(real_dim*3,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.risk_head=nn.Linear(width,real_dim//2)
        nn.init.zeros_(self.risk_head.weight);nn.init.zeros_(self.risk_head.bias)
        self.reconstruction_head=nn.Linear(width,real_dim)
        self.critic=nn.Sequential(nn.Linear(real_dim+width,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,64),nn.GELU(),nn.Linear(64,1))

    def hidden(self,recovered,q,precision,mean,variance):
        std=variance.clamp_min(1e-4).sqrt()
        observed=precision.reshape(*precision.shape[:2],-1,2).mean(-1)
        reliability=(precision*variance).reshape(*precision.shape[:2],-1,2).mean(-1)
        x=torch.cat([((recovered-mean)/std).clamp(-10,10),((q-mean)/std).clamp(-10,10),
            torch.log1p(reliability).clamp_max(12),(observed>0).float()],-1)
        if not torch.isfinite(x).all():raise ValueError('Non-finite FDE observation')
        return self.trunk(x)

    def risk_logits(self,hidden,precision,variance):
        pv=(1/(1+precision*variance)).reshape(*precision.shape[:2],-1,2).mean(-1)
        prior=(-.1/pv.clamp_min(1e-8)).exp().clamp(1e-5,1-1e-5)
        return torch.logit(prior)+self.risk_head(hidden)

    def forward(self,recovered,q,precision,mean,variance):
        return self.risk_logits(self.hidden(recovered,q,precision,mean,variance),precision,variance).sigmoid()

    def objective(self,clean,recovered,q,precision,attention,mean,variance,error_threshold=.1):
        std=variance.clamp_min(1e-4).sqrt();target=(clean-mean)/std
        hidden=self.hidden(recovered,q,precision,mean,variance)
        error=((recovered-clean)/std).square().reshape(*clean.shape[:2],-1,2).mean(-1)
        corrupted=(error.detach()>=error_threshold).float();valid=attention.bool()
        bce=F.binary_cross_entropy_with_logits(self.risk_logits(hidden,precision,variance)[valid],corrupted[valid])
        mse=F.mse_loss(self.reconstruction_head(hidden)[valid],target[valid])
        paired=valid&valid.roll(1,0)
        t=self.critic(torch.cat([target,hidden],-1)[paired]).squeeze(-1).clamp(-15,15)
        u=self.critic(torch.cat([target,hidden.roll(1,0)],-1)[paired]).squeeze(-1).clamp(-15,15)
        mi=t.mean()-(torch.logsumexp(u,0)-math.log(u.numel()))
        return bce+.2*mse-.02*mi,{'bce':float(bce.detach()),'mse':float(mse.detach()),'mi_bound':float(mi.detach()),'mean_corrupted':float(corrupted[valid].mean())}
