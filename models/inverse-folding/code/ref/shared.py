"""Shared normalization and rotary position utilities."""
import math
from pathlib import Path
import torch
from torch import nn
def rms_norm_fn(*args,**kwargs):
    from flash_attn.ops.triton.layer_norm import rms_norm_fn as kernel
    return kernel(*args,**kwargs)

import molecular_masked_model as M
from molecular_structure_model import MolecularStructureModel
from channel_mix import channel_mix
from principal_axes import principal_axes, rotate

D=768

def fused_norm(self,x):
    return rms_norm_fn(x,self.weight,None,eps=self.eps)

M.RMSNorm.forward=fused_norm

def linear(a,b):
    return nn.Linear(a,b,bias=False)

def rope(pos,freq,second=None):
    p=pos.float().unsqueeze(1)
    if second is None:
        ang=p*freq
    else:
        # Interlace local residue and chain-offset axes. Identical phases on monomers.
        ang=torch.stack((p*freq[::2],second.float().unsqueeze(1)*freq[1::2]),dim=-1).flatten(1)
    ang=torch.cat((ang,ang),dim=-1)[:,None,:]
    return ang.cos(),ang.sin()
