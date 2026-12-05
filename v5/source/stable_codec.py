"""PCA-initialized token codec; no positional/context perturbation on intact inputs."""
import torch
from torch import nn

class StableCodec(nn.Module):
    def __init__(self, d_model, latent=64, max_tokens=128):
        super().__init__()
        self.latent=latent
        self.register_buffer('mean',torch.zeros(d_model))
        self.register_buffer('scale',torch.ones(latent))
        self.project=nn.Linear(d_model,latent,bias=False)
        self.expand=nn.Linear(latent,d_model,bias=False)
        self.residual=nn.Sequential(nn.Linear(latent,256),nn.GELU(),nn.Linear(256,d_model))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        self.position=nn.Embedding(max_tokens,latent)
        layer=nn.TransformerEncoderLayer(latent,4,dim_feedforward=256,dropout=0.,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.repair=nn.Linear(latent,latent)
        nn.init.zeros_(self.repair.weight);nn.init.zeros_(self.repair.bias)
    @torch.no_grad()
    def initialize(self,mean,basis,std):
        self.mean.copy_(mean);self.scale.copy_(std.clamp_min(1e-4))
        self.project.weight.copy_(basis.T)
        self.expand.weight.copy_(basis)
    def compress(self,h):
        return self.project(h-self.mean)/self.scale
    def decode(self,z,available,attention):
        m=available.to(z.dtype);u=z*m
        # Only missing coordinates receive contextual correction. Intact features
        # bypass positional embeddings and Transformer normalization completely.
        ctx=u+self.position(torch.arange(z.shape[1],device=z.device))[None]
        delta=self.repair(self.context(ctx,src_key_padding_mask=~attention.bool()))
        u=u+(1-m)*delta
        return self.mean+self.expand(u*self.scale)+self.residual(u)
