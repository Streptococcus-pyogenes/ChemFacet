"""Keep PyTorch linear layers. Fuse pointwise SiLU x up projection in the trainable FFNs."""
from types import MethodType
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

@triton.jit
def _apply(A, B, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a = tl.load(A+i, i<N, 0.).to(tl.float32)
    b = tl.load(B+i, i<N, 0.).to(tl.float32)
    y = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT+i,y*b,i<N)

@triton.jit
def _derivatives(A, B, D, DA, DB, N, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a = tl.load(A+i, i<N, 0.).to(tl.float32)
    b = tl.load(B+i, i<N, 0.).to(tl.float32)
    d = tl.load(D+i, i<N, 0.).to(tl.float32)
    sig = tl.sigmoid(a)
    y = (a * sig).to(tl.bfloat16).to(tl.float32)
    dy = (b*d).to(tl.bfloat16).to(tl.float32)
    tl.store(DA+i,dy*sig*(1.+a*(1.-sig)),i<N)
    tl.store(DB+i,d*y,i<N)

class _SiLUMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b):
        assert a.is_contiguous() and b.is_contiguous() and a.shape==b.shape
        assert a.dtype==b.dtype==torch.bfloat16
        out=torch.empty_like(a)
        _apply[(triton.cdiv(a.numel(),1024),)](a,b,out,a.numel(),1024)
        ctx.save_for_backward(a,b)
        return out
    @staticmethod
    def backward(ctx,grad):
        a,b=ctx.saved_tensors
        da,db=torch.empty_like(a),torch.empty_like(b)
        _derivatives[(triton.cdiv(a.numel(),1024),)](a,b,grad.contiguous(),da,db,a.numel(),1024)
        return da,db

def _forward(self,x):
    return self.down_proj(_SiLUMul.apply(self.gate_proj(x), self.up_proj(x)))

def install(model):
    for layer in model.seq.blocks:
        layer.ffn.forward=MethodType(_forward,layer.ffn)

def check():
    gen=torch.Generator(device='cuda').manual_seed(103)
    def draw():
        return torch.randn(2049,2048,generator=gen,device='cuda',dtype=torch.bfloat16)
    a,b,g=draw().requires_grad_(),draw().requires_grad_(),draw()
    ref=F.silu(a)*b
    calc=_SiLUMul.apply(a,b)
    rx=[ref,*torch.autograd.grad(ref,(a,b),g)]
    tx=[calc,*torch.autograd.grad(calc,(a,b),g)]
    for x,y in zip(rx,tx):
        err=(x.float()-y.float()).norm()/x.float().norm()
        print('SwiGLU relative L2',err.item())
        assert err<1e-3
    del rx,tx
