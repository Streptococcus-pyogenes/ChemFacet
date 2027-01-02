"""Reuse FlashAttention's forward inverse RMS, parallelize its per-head backward."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from fast_attention_exact import _Rotate


@triton.jit
def _back(X, Gain, Inv, D, DX, Partial, n, ROWS: tl.constexpr):
    rows=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    c=tl.arange(0,64)
    rc=rows[:,None]*64+c[None,:]
    ok=rows<n
    z=tl.load(X+rc,ok[:,None],0.).to(tl.float32)
    dy=tl.load(D+rc,ok[:,None],0.).to(tl.float32)
    inv=tl.load(Inv+rows,ok,0.)
    w=tl.load(Gain+c).to(tl.float32)
    norm=z*inv[:,None]
    g=dy*w[None,:]
    mean=tl.sum(norm*g,1)/64.
    dx=(g-norm*mean[:,None])*inv[:,None]
    tl.store(DX+rc,dx,ok[:,None])
    tl.store(Partial+tl.program_id(0)*64+c,tl.sum(norm*dy,0))


class _SavedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,eps):
        from flash_attn.ops.triton.layer_norm import _layer_norm_fwd
        assert x.is_contiguous() and x.shape[-1]==64
        y,_,_,inv,*_ = _layer_norm_fwd(x.view(-1,64),w,None,eps,is_rms_norm=True)
        ctx.save_for_backward(x,w,inv)
        return y.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        x,w,inv=ctx.saved_tensors
        rows=x.numel()//64
        blocks=triton.cdiv(rows,32)
        partial=inv.new_empty((blocks,64))
        dx=torch.empty_like(x)
        _back[(blocks,)](x,w,inv,dy.contiguous(),dx,partial,rows,32,num_warps=4)
        return dx,partial.sum(0).to(w.dtype),None


def qk(q,k,c,s,nq,nk):
    def norm(x,m):
        if not torch.is_grad_enabled(): return m(x)
        return _SavedNorm.apply(x.contiguous(),m.weight,m.eps)
    return _Rotate.apply(norm(q,nq),norm(k,nk),c,s)
