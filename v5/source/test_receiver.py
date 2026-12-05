"""Meaningful receiver invariants, finite masked channel and isolated gradients."""
import json
from pathlib import Path
import torch
from receiver import Receiver,observe,posterior

def main():
    torch.set_num_threads(2);torch.manual_seed(88)
    mean=torch.randn(128);var=torch.rand(128)+.2
    receiver=Receiver(mean,var);receiver.eval()
    q=torch.randn(2,7,128);precision=torch.ones_like(q);attention=torch.ones(2,7,dtype=torch.long);attention[1,5:]=0
    torch.testing.assert_close(receiver(q,precision,attention),q)
    # Analytic prior and Gaussian posterior cases, independent of channel draws.
    torch.testing.assert_close(posterior(torch.zeros_like(q),torch.zeros_like(q),mean,var),mean.expand_as(q))
    torch.testing.assert_close(posterior(torch.ones(1,1,128),torch.ones(1,1,128),torch.zeros(128),torch.ones(128)),torch.ones(1,1,128)/2)
    z=torch.randn_like(q)
    n,p,cost=observe(z,attention,6,torch.Generator().manual_seed(19),rounds=3)
    assert torch.isfinite(n).all() and torch.isfinite(p).all() and (p[1,5:]==0).all()
    assert cost['data_complex_channel_uses'].tolist()==[7*64*3,5*64*3]
    assert cost['gain_manifest_bits'].tolist()==[96,96]
    target=receiver(posterior(n,p,mean,var),p,attention)
    loss=(target-z).square().mean();loss.backward()
    assert all(x.grad is None or torch.isfinite(x.grad).all() for x in receiver.parameters())
    # Learned residual vanishes continuously at clean/infinite precision.
    with torch.no_grad():receiver.output.weight.fill_(.001);receiver.output.bias.fill_(.001)
    near_clean=receiver(q,torch.full_like(q,1e16),attention)
    torch.testing.assert_close(near_clean,q,atol=1e-5,rtol=1e-5)
    report={'zero_initialized_receiver_equals_lmmse':True,'analytic_gaussian_posterior':True,
        'padding_excluded_from_physical_budget':True,'finite_receiver_gradients':True,'clean_limit_preserved':True}
    # Checks never edit the immutable shipped package; print their outcome only.
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
