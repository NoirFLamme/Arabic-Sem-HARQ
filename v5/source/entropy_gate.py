"""Published SemHARQ Eq19--21, with an explicit single-task text adapter.

The raw vector sum in Eq20 is the default, exactly as printed. A separately
labelled per-symbol mean is available for sensitivity analysis and is not
presented as the same numerical SNR. All threshold comparisons use linear
units; theta0=1dB is converted to 10**0.1. Entropy uses natural logarithms.
No source sentence, reference quality score or checksum enters this module.
"""
import math
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class GateConfig:
    theta0_db: float = 1.0
    snr_mode: str = 'paper_sum'

    def __post_init__(self):
        if not math.isfinite(self.theta0_db) or self.snr_mode not in ('paper_sum','per_symbol'):
            raise ValueError('Invalid stopping criterion configuration')


def predictive_entropy(sequences, raw_logits, pad_token_id, eos_token_id):
    """Mean own-prefix token-posterior entropy through first EOS, no gold text.

    Raw generate logits are used, rather than processed beam scores. PAD steps
    and all positions after the first EOS are excluded. EOS itself is included.
    This is one Arabic generation-task adapter, not the paper's vehicle-task
    posterior average. Random/untrained auxiliary classifiers are never used.
    """
    if not raw_logits or sequences.ndim != 2 or sequences.shape[1] < len(raw_logits)+1:
        raise ValueError('Missing or misaligned receiver generation logits')
    b=sequences.shape[0];v=raw_logits[0].shape[-1]
    total=torch.zeros(b,device=sequences.device,dtype=torch.float64)
    count=torch.zeros_like(total);alive=torch.ones(b,device=sequences.device,dtype=torch.bool)
    eos=[] if eos_token_id is None else ([eos_token_id] if isinstance(eos_token_id,int) else list(eos_token_id))
    for step,logits in enumerate(raw_logits):
        if logits.shape != (b,v) or torch.isnan(logits).any() or torch.isposinf(logits).any() or not torch.isfinite(logits).any(-1).all():
            raise ValueError('Invalid receiver logits')
        lp=logits.double().log_softmax(-1);p=lp.exp()
        h=-torch.where(p>0,p*lp,torch.zeros_like(lp)).sum(-1)
        token=sequences[:,step+1];valid=alive & (token!=pad_token_id)
        total+=h*valid;count+=valid
        for end in eos:alive &= token!=end
    mean=torch.where(count>0,total/count.clamp_min(1),torch.full_like(total,math.log(v)))
    return mean.clamp(0,math.log(v)),count.long(),v


def stop_decision(combined_snr, uncertainty, vocabulary_size, eligible, config=GateConfig()):
    """Eq19 strict > with thetaSNR=theta0*(1+ln M), as in section V-B.

    eligible means at least one received observation and a nonempty candidate;
    text generation needs this validity guard. Meeting this rule is not proof
    of byte-exact delivery, meaning preservation or correctness of the task.
    """
    if vocabulary_size<2 or combined_snr.shape!=uncertainty.shape or eligible.shape!=uncertainty.shape:
        raise ValueError('Invalid gate dimensions')
    if not torch.isfinite(combined_snr).all() or not torch.isfinite(uncertainty).all() or (combined_snr<0).any():
        raise ValueError('Invalid SNR or uncertainty')
    max_entropy=math.log(vocabulary_size)
    if (uncertainty<0).any() or (uncertainty>max_entropy+1e-6).any():raise ValueError('Entropy outside vocabulary bound')
    theta0=10.**(config.theta0_db/10.)
    threshold=torch.minimum(theta0*(1+uncertainty),torch.full_like(uncertainty,theta0*(1+max_entropy)))
    inequality=combined_snr>threshold
    return inequality & eligible.bool(),threshold,inequality
