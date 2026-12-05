"""Arabic SemHARQ mechanisms. Equations refer to arXiv:2404.08490v2.
This is a documented adaptation, not the authors' implementation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def require_finite(value,name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(name+' contains NaN or infinity; no optimizer update is permitted')

class RicianChannel(nn.Module):
    """Eq 1/2: per-message selected-symbol power control, K=2 complex fading.
    Perfect receiver CSI and a reliable scalar gain manifest are explicit extras.
    snr_db=P/E|n|^2, before fading; complex noise components have variance N0/2.
    """
    def __init__(self,power=1.,k_factor=2.):
        super().__init__();self.power=power;self.k_factor=k_factor
    def forward(self,z,selected,snr_db,generator=None,noiseless=False,unit_fading=False):
        if not torch.is_complex(z):raise ValueError('Expected complex symbols')
        require_finite(z,'Channel symbols');require_finite(selected,'Channel selection')
        m=selected.to(z.real.dtype);n=m.sum(-1,keepdim=True)
        energy=(z.abs().square()*m).sum(-1,keepdim=True)
        # A stopped message has n=0. Mask BEFORE sqrt: masking sqrt(0)
        # afterwards still gives 0*inf -> NaN in straight-through mask gradients.
        active=(n>0)&(energy>1e-12)
        ratio=torch.where(active,self.power*n/energy.clamp_min(1e-12),torch.ones_like(n))
        scale=torch.where(active,ratio.sqrt(),torch.zeros_like(n))
        # Realized inverse scaling travels in the manifest; never use hidden clean
        # features at the receiver to estimate it.
        tx=z*scale*m
        def randn():return torch.randn(z.shape,device=z.device,dtype=z.real.dtype,generator=generator)
        if unit_fading:h=torch.ones_like(z)
        else:
            h=math.sqrt(self.k_factor/(self.k_factor+1))+torch.complex(randn(),randn())/math.sqrt(2*(self.k_factor+1))
        n0=self.power*10.**(-float(snr_db)/10.)
        noise=torch.zeros_like(z) if noiseless else torch.complex(randn(),randn())*math.sqrt(n0/2)
        return {'received':(h*tx+noise)*m,'gain':h*scale,'selected':selected,
                'scale_manifest':scale,'noise_power':n0,'channel_uses':n.squeeze(-1),'tx':tx,'h':h}

def combine(observations):
    """MRC using only received symbols, known mask/scale and assumed CSI."""
    num=torch.zeros_like(observations[0]['received']);precision=torch.zeros_like(num.real)
    for o in observations:
        m=o['selected'].to(precision.dtype);w=1./o['noise_power']
        num=num+o['gain'].conj()*o['received']*m*w
        precision=precision+o['gain'].abs().square()*m*w
    estimate=num/precision.clamp_min(1e-12)
    return estimate,precision>0,precision

class FeatureDistortionEstimator(nn.Module):
    """Received-only confidence plus a four-dense-layer MINE critic.
    Added supervised confidence calibration resolves the paper's unspecified
    joint/marginal fusion and confidence-head training for this Arabic adapter.
    Never describe this architecture as a bit-identical FDE reproduction.
    """
    def __init__(self,real_dim):
        super().__init__();self.real_dim=real_dim
        self.confidence=nn.Sequential(nn.Linear(real_dim*2,real_dim),nn.ReLU(),nn.Linear(real_dim,256),nn.ReLU(),nn.Linear(256,real_dim),nn.Sigmoid())
        self.critic=nn.Sequential(nn.Linear(real_dim*2,real_dim),nn.ReLU(),nn.Linear(real_dim,256),nn.ReLU(),nn.Linear(256,real_dim),nn.Sigmoid(),nn.Linear(real_dim,1))
    def confidence_logits(self,received,available):
        require_finite(received,'FDE received features')
        x=torch.cat([received*available,available.to(received.dtype)],-1)
        # Keep original Sequential parameter names for saved Stage 1 weights.
        for layer in list(self.confidence.children())[:-1]:x=layer(x)
        require_finite(x,'FDE confidence logits')
        return x
    def forward(self,received,available):
        return self.confidence_logits(received,available).sigmoid()
    def mi_bound(self,clean,recovered,valid):
        if clean.shape[0]<2:raise ValueError('MINE needs at least two different messages per batch')
        # Marginal samples pair features from different messages, never merely
        # neighboring tokens in the same message. Padding is excluded.
        ok=valid & valid.roll(1,0)
        if ok.sum()<2:raise ValueError('Insufficient valid joint/marginal pairs')
        joint=torch.cat([clean,recovered],-1)[ok]
        marginal=torch.cat([clean,recovered.roll(1,0)],-1)[ok]
        t=self.critic(joint).squeeze(-1);u=self.critic(marginal).squeeze(-1)
        require_finite(t,'MINE joint scores');require_finite(u,'MINE marginal scores')
        t=t.clamp(-20,20);u=u.clamp(-20,20)
        return t.mean()-(torch.logsumexp(u,0)-math.log(u.numel()))
    def objective(self,clean,recovered,available,valid):
        require_finite(clean,'FDE clean features')
        logits=self.confidence_logits(recovered,available)
        # Per-coordinate confidence labels are Arabic-specific auxiliary targets.
        target=torch.exp(-(recovered-clean).square().detach()).clamp(.001,.999)
        cal=F.binary_cross_entropy_with_logits(logits[valid],target[valid])
        mse=F.mse_loss(recovered[valid],clean[valid])
        mi=self.mi_bound(clean,recovered,valid)
        return mse-mi+cal,{'mse':mse.detach(),'mi_bound':mi.detach(),'confidence_bce':cal.detach()}

def threshold_feedback(distortion,threshold=.5,tau=1.,training=True,generator=None):
    """Eq 11 hard threshold forward with Eq 13-15 multi-rank Gumbel proxy.
    Highest r-1 entries are EXCLUDED with -inf instead of reset to numeric zero.
    This explicit numerical correction prevents excluded entries receiving mass.
    The hard forward mask is binary with no duplicated coordinates.
    """
    if not 0<threshold<1 or tau<=0:raise ValueError('Bad threshold/temperature')
    hard=(distortion>=threshold).to(distortion.dtype)
    if not training:return hard
    shape=distortion.shape;d=distortion.reshape(-1,shape[-1]);count=hard.reshape_as(d).sum(-1).long()
    width=d.shape[-1];rank=d.argsort(-1,descending=True).argsort(-1)
    r=torch.arange(width,device=d.device)
    keep=rank[:,None,:]>=r[None,:,None]
    logits=d[:,None,:].expand(-1,width,-1).masked_fill(~keep,-torch.inf)
    u=torch.rand(logits.shape,device=d.device,dtype=d.dtype,generator=generator).clamp(1e-6,1-1e-6)
    soft=((logits-torch.log(-torch.log(u)))/tau).softmax(-1)
    soft=(soft*(r[None,:]<count[:,None]).unsqueeze(-1)).sum(1).reshape(shape)
    return hard+soft-soft.detach()

def fir(task_scores,features,weights,retain_graph=True):
    """Eq 16/17: weighted signed task-prediction gradients, no grad*input.
    Scores must be predicted-class probabilities, not ground-truth losses.
    """
    if len(task_scores)!=len(weights) or not task_scores:raise ValueError('Task weights do not match')
    total=torch.zeros_like(features)
    for score,weight in zip(task_scores,weights):
        grad=torch.autograd.grad(score.sum(),features,retain_graph=True,create_graph=False)[0]
        total=total+float(weight)*grad
    # Real and imaginary derivatives are combined as a documented Arabic channel
    # mapping. Signed ordering is preserved, unlike absolute loss saliency.
    return total.detach()

def plan_next(requested,sent,ranking,budget,valid):
    """Repair requested received features first; fill unused slots incrementally.
    If requests exceed budget, honor FIR order. Never use clean distortion here.
    """
    repair=(sent & requested & valid).gather(1,ranking)
    take_repair=repair & (repair.long().cumsum(1)<=budget[:,None])
    left=(budget-take_repair.sum(1)).clamp_min(0)
    new=(~sent & valid).gather(1,ranking)
    take_new=new & (new.long().cumsum(1)<=left[:,None])
    result=torch.zeros_like(sent,dtype=torch.bool)
    return result.scatter(1,ranking,take_repair|take_new)

def entropy(scores):
    return torch.stack([-(p.clamp_min(1e-12)*p.clamp_min(1e-12).log()).sum(-1) for p in scores],-1).mean(-1)

def stopping(snr_linear,uncertainty,theta0_linear=10**(.1),max_snr_linear=10.):
    """Eq 19 in linear units. theta0 defaults to the paper's 1 dB converted."""
    return snr_linear>torch.minimum(theta0_linear*(1+uncertainty),torch.full_like(uncertainty,max_snr_linear))
