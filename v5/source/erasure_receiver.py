"""Additional independent whole-frame erasures on the frozen neural receiver.

One physical frame carries a complete selected feature copy for one message.
Loss is independent for each message/copy, as in the coded-text frame model.
All lost transmissions still consume their full declared symbol budget.
No trained parameters or the original noise-only channel are changed.
"""
import torch
from receiver import observe


def observe_with_packet_loss(z,attention,snr_db,generator,fraction=1.,rounds=1,
                             scores=None,noiseless=False,packet_loss=0.):
    if not 0<=packet_loss<=1 or rounds<1:raise ValueError('Invalid loss probability or repetition count')
    b=z.shape[0]
    if packet_loss==0:
        # Preserve the original random stream and all frozen no-erasure results.
        num,p,cost=observe(z,attention,snr_db,generator,fraction,rounds,scores,noiseless)
        cost.update(erased_transmissions=torch.zeros(b,dtype=torch.long,device=z.device),
            received_transmissions=torch.full((b,),rounds,dtype=torch.long,device=z.device),
            frame_trace=[{'copy':i+1,'erased':[False]*b} for i in range(rounds)])
        return num,p,cost
    numerator=precision=cost=None
    erased=torch.zeros(b,dtype=torch.long,device=z.device);trace=[]
    for copy in range(rounds):
        lost=torch.rand((b,),device=z.device,generator=generator)<packet_loss
        num,p,one=observe(z,attention,snr_db,generator,fraction,1,scores,noiseless)
        live=(~lost).to(num.dtype)[:,None,None]
        if numerator is None:
            numerator=torch.zeros_like(num);precision=torch.zeros_like(p)
            cost={k:v.clone() if torch.is_tensor(v) else v for k,v in one.items()}
            cost['data_complex_channel_uses'].zero_()
        numerator+=num*live;precision+=p*live
        cost['data_complex_channel_uses']+=one['data_complex_channel_uses']
        erased+=lost.long();trace.append({'copy':copy+1,'erased':lost.detach().cpu().tolist()})
    cost.update(rounds=rounds,feedback_bits=torch.full((b,),rounds-1,device=z.device),
        gain_manifest_bits=torch.full((b,),32*rounds,device=z.device),
        erased_transmissions=erased,received_transmissions=rounds-erased,frame_trace=trace)
    return numerator,precision,cost
