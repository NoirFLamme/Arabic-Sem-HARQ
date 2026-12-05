"""V4 physical link with receiver-CSI SNR bookkeeping for SemHARQ Eq20.
The selected-symbol vector h is summed as printed, not silently averaged.
An erased frame contributes zero received energy. Padding and unselected
coordinates contribute no channel energy. Original V4 code is unchanged.
"""
import math
import torch
from selective_channel import SelectiveChannel


class EntropyChannel(SelectiveChannel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.snr_sum=torch.zeros(len(self.symbols),device=self.symbols.device,dtype=torch.float64)
        self.snr_mean=torch.zeros_like(self.snr_sum)

    def send(self,selected,repetitions,active=None):
        if not isinstance(repetitions,int) or repetitions<1:raise ValueError('Positive physical frame count required')
        selected=selected.bool()&self.valid
        active=selected.flatten(1).any(-1) if active is None else active.bool()
        if (selected.flatten(1).sum(-1)[active]==0).any():raise ValueError('Empty active frame')
        report=[]
        for i,length in enumerate(self.lengths):
            count=int(selected[i].sum()) if bool(active[i]) else 0
            received=lost_count=0;frames=[];sum_increment=mean_increment=0.
            if count:
                tx=self.symbols[i,:length];mask=selected[i,:length]
                scale=(count/(tx.abs().square()*mask).sum().clamp_min(1e-12)).sqrt();gen=self.generators[i]
                for _ in range(repetitions):
                    lost=bool(torch.rand((),device=tx.device,generator=gen)<self.packet_loss) if self.packet_loss else False
                    def rand():return torch.randn(tx.shape,device=tx.device,generator=gen)
                    h=math.sqrt(2/3)+torch.complex(rand(),rand())/math.sqrt(6)
                    noise=torch.complex(rand(),rand())*math.sqrt(self.n0/2);gain=h*scale
                    y=(gain*tx+noise)*mask;energy=None
                    if not lost:
                        self.numerator[i,:length]+=gain.conj()*y/self.n0
                        self.precision[i,:length]+=gain.abs().square()*mask/self.n0;received+=1
                        energy=float((h.abs().square()*mask).sum())
                        increment=2.*energy/self.n0
                        sum_increment+=increment;mean_increment+=increment/count
                    else:lost_count+=1
                    self.frame_counts[i]+=1
                    frames.append({'copy':self.frame_counts[i],'erased':lost,'selected_features':count,
                                   'received_h_energy_sum':energy})
            self.snr_sum[i]+=sum_increment;self.snr_mean[i]+=mean_increment
            report.append({'physical_transmissions':repetitions if count else 0,'received_transmissions':received,
                'erased_transmissions':lost_count,'features_per_frame':count,'data_complex_channel_uses':count*repetitions,
                'frames':frames,'snr_sum_increment':sum_increment,'snr_mean_increment':mean_increment,
                'combined_snr_sum':float(self.snr_sum[i]),'combined_snr_mean':float(self.snr_mean[i])})
        return report
