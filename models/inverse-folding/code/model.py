"""Two-stream structure-conditioned sequence denoising network."""
import sys, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'ref'))
import fast_grada
from shared import ( M, linear, rope, D, rms_norm_fn, MolecularStructureModel,
                    channel_mix, principal_axes, rotate)

from gr_ops import gr_write


class GR(nn.Module):
    def __init__(self, read_only):
        super().__init__()
        self.norm_h=M.RMSNorm(D)
        self.norm_s=M.RMSNorm(D)
        self.down=linear(2*D,64)
        self.up=linear(64,2*D)
        self.write=None if read_only else linear(2*D,2)
        nn.init.normal_(self.up.weight,std=.01)
        if self.write is not None:
            nn.init.zeros_(self.write.weight)


class InverseFold(nn.Module):
    def __init__(self):
        super().__init__()
        self.fixed=MolecularStructureModel(max_context=None, activation_checkpointing=False)
        self.fixed.load_state_dict(torch.load('structure14.pt',map_location='cpu',
                                  mmap=True,weights_only=True)['model'],strict=True)
        del self.fixed.coordinate_head
        self.fixed.eval().requires_grad_(False)
        self.fixed.input_proj.bfloat16()
        self.fixed.blocks.bfloat16()
        self.fixed.norm.bfloat16()
        self.seq=M.MolecularMaskedLM(layers=12, vocab_size=64, max_context=None,
                                      activation_checkpointing=False)
        self.seq.load_state_dict(torch.load('sequence11.pt',map_location='cpu',
                                mmap=True,weights_only=True)['model_state_dict'],strict=True)
        self.mix=nn.Parameter(torch.zeros(13,D))
        self.base=nn.Sequential(M.RMSNorm(D),linear(D,D))
        self.proj=M.SwiGLU(D,2048)
        self.time_proj=nn.Sequential(linear(256,1024),nn.SiLU(),linear(1024,256))
        self.ada_proj=linear(256,25*2*D)
        nn.init.zeros_(self.ada_proj.weight)
        self.gr=nn.ModuleList(GR(i==24) for i in range(25))
        codes=torch.tensor([ord(c)-65 for c in 'ACDEFGHIKLMNPQRSTVWY'])
        lut=torch.full((64,),-100,dtype=torch.long)
        lut[codes]=torch.arange(20)
        self.register_buffer('targets',lut)
        head=linear(D,20)
        with torch.no_grad():
            head.weight.copy_(self.seq.lm_head.weight.index_select(0,codes))
        self.seq.lm_head=head
        self.register_buffer('signs',torch.tensor(
            [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=torch.float32))
        self.register_buffer('time_freq',2*math.pi*torch.logspace(-1,2,128))
        self.register_buffer('ones',torch.ones(D,dtype=torch.bfloat16),persistent=False)
        self.phase='setup'

    def train(self, mode=True):
        super().train(mode)
        self.fixed.eval()
        return self

    @torch.no_grad()
    def features(self,b):
        ix=b['ix']
        ids=b['labels'].index_select(0,ix)
        xyz=b['coords'].float()
        present=b['mask'].bool()
        # Place unobserved slots at the observed centroid for frame estimation,
        # then keep their visibility bits and zero out their projected inputs.
        counts=torch.segment_reduce(present.float().sum(1),'sum',offsets=b['cu'])
        sums=torch.segment_reduce(xyz.masked_fill(~present[:,:,None],0.).sum(1),'sum',offsets=b['cu'])
        xyz=xyz-(sums/counts[:,None].clamp_min(1)).index_select(0,ids)[:,None]
        xyz=xyz.masked_fill(~present[:,:,None],0.)
        _,basis=principal_axes(xyz,b['cu'],ids)
        xyz=rotate(xyz,basis,ids)
        if self.training:
            signs=self.signs.index_select(0,b['view'])
            xyz=xyz*signs.index_select(0,ids)[:,None,:]
        fixed=self.fixed
        v=fixed.input_proj(torch.cat((xyz.flatten(1),present.float()),1))
        h=v.new_empty((b['labels'].numel(),D)).index_copy_(0,ix,v)
        h.index_copy_(0,b['reg'],fixed.register_tokens.to(h.dtype).repeat(len(counts),1))
        args=(*rope(b['ax0'],fixed.inv_freq,b['ax1']),b['cu_h'],b['max_h'])
        def normalized(x):
            return rms_norm_fn(x,self.ones,None,eps=1e-6)
        layers=h.new_empty((13,len(h),D))
        layers[0]=normalized(h)
        for j,blk in enumerate(fixed.blocks):
            h=blk(h,*args)
            layers[j+1]=normalized(fixed.norm(h) if j==11 else h)
        return layers

    @torch.no_grad()
    def full_logits(self,b):
        """All-masked evaluation from a complete, uncropped input. One score vector per residue."""
        if self.training:
            raise RuntimeError("Use eval() before full-length inference")
        assert b['ix'].numel()==b['coords'].shape[0]==b['seq'].numel()
        return self.forward(b,time_value=0.,return_scores=True)

    def forward(self,b, *, generator=None, time_value=None, return_scores=False):
        self.phase='frozen_encoder'
        z=channel_mix(self.features(b),self.mix)
        self.phase='conditioning'
        s=self.base(z)
        s=s+self.proj(s)
        ix=b['ix']
        ids=b['labels'].index_select(0,ix)
        t=torch.rand(b['cu'].numel()-1,device=ix.device,generator=generator)
        if time_value is not None:
            t.fill_(time_value)
        phase=t[:,None]*self.time_freq
        te=self.time_proj(torch.cat((phase.sin(),phase.cos()),1))
        mods=self.ada_proj(te).view(-1,25,2*D).unbind(1)
        hidden=torch.rand(ix.numel(),device=ix.device,generator=generator)>=t.index_select(0,ids)
        tok=b['seq'].long().masked_fill(hidden,29)
        emb=self.seq.embed(tok).to(s.dtype)
        h=emb.new_zeros(s.shape).index_copy_(0,ix,emb)
        args=(*rope(b['ax0'],self.seq.inv_freq,b['ax1']),b['cu_h'],b['max_h'])
        for j in range(24):
            block=self.seq.blocks[j//2]
            norm=block.ffn_norm if j%2 else block.attn_norm
            if j==0:
                a,w=fast_grada.read(self.gr[j],h,s,norm,mods[j],b['cu_h'],b['labels'])
            else:
                h,s,a,w=fast_grada.write_read(delta,w,self.gr[j],h,s,norm,mods[j],
                                             b['cu_h'],b['labels'])
            self.phase=f'site{j}'
            delta=block.ffn(a) if j%2 else block.attn(a,*args)
        h,s=gr_write(h,s,delta,w)
        a,_=fast_grada.read(self.gr[24],h.index_select(0,ix),s.index_select(0,ix),
                            self.seq.norm,mods[24],b['cu'],ids)
        logits=self.seq.lm_head(a)
        if return_scores:
            assert not self.training and logits.shape==(ix.numel(),20)
            return logits
        truth=self.targets[b['seq'].long()]
        targets=truth.masked_fill(~hidden,-100)
        losses=F.cross_entropy(logits,targets,reduction='none')
        hit=(logits.detach().argmax(dim=1)==targets)
        return torch.stack((losses.sum(),targets.ne(-100).sum().float(),hit.sum().float()))
