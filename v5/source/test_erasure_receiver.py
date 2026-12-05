"""Zero loss equivalence, total-loss isolation, deterministic traces and budgets."""
import json
import torch
from receiver import observe
from erasure_receiver import observe_with_packet_loss

def main():
    torch.set_num_threads(2);torch.manual_seed(91)
    z=torch.randn(3,5,128);a=torch.ones(3,5,dtype=torch.long);a[1,3:]=0
    baseline=observe(z,a,6,torch.Generator().manual_seed(44),rounds=7)
    same=observe_with_packet_loss(z,a,6,torch.Generator().manual_seed(44),rounds=7,packet_loss=0.)
    torch.testing.assert_close(baseline[0],same[0],rtol=0,atol=0)
    torch.testing.assert_close(baseline[1],same[1],rtol=0,atol=0)
    all_lost=observe_with_packet_loss(z,a,6,torch.Generator().manual_seed(44),rounds=7,packet_loss=1.)
    assert not all_lost[0].any() and not all_lost[1].any()
    assert all_lost[2]['erased_transmissions'].tolist()==[7,7,7]
    assert all_lost[2]['received_transmissions'].tolist()==[0,0,0]
    assert all_lost[2]['data_complex_channel_uses'].tolist()==[5*64*7,3*64*7,5*64*7]
    x=observe_with_packet_loss(z,a,0,torch.Generator().manual_seed(52),rounds=10,packet_loss=.3)
    y=observe_with_packet_loss(z,a,0,torch.Generator().manual_seed(52),rounds=10,packet_loss=.3)
    torch.testing.assert_close(x[0],y[0],atol=0,rtol=0);assert x[2]['frame_trace']==y[2]['frame_trace']
    reconstructed=torch.tensor([event['erased'] for event in x[2]['frame_trace']]).sum(0)
    torch.testing.assert_close(reconstructed,x[2]['erased_transmissions'])
    large=observe_with_packet_loss(torch.randn(2048,1,128),torch.ones(2048,1,dtype=torch.long),
        6,torch.Generator().manual_seed(83),rounds=10,packet_loss=.3)
    rate=float(large[2]['erased_transmissions'].float().mean()/10)
    assert abs(rate-.3)<.015
    assert torch.isfinite(large[0]).all() and torch.isfinite(large[1]).all()
    print(json.dumps({'passed':True,'zero_loss_bitwise_matches_old_channel':True,
        'total_loss_excludes_all_source_observations':True,'lost_frames_fully_charged':True,
        'padding_excluded':True,'deterministic_erasure_traces':True,'empirical_loss_rate':rate},indent=2))

if __name__=='__main__':main()
