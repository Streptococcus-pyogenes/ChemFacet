"""Fold Q/K alternatives. Match the original norm kernels, replace only RoPE.

qk uses the unmodified gain-gradient reduction. qk_fast additionally parallelizes
the backward norm reduction for the cost of small FP32 summation differences.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from fast_attention import _run


@triton.jit
def _rope(X, C, S, Y, n, H: tl.constexpr, BWD: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    i = tl.arange(0, 32)
    valid = row[:, None] < n
    p = (row // H)[:, None] * 64 + i[None, :]
    y = row[:, None] * 64 + i[None, :]
    a = tl.load(X + y, valid, 0.).to(tl.float32)
    b = tl.load(X + y + 32, valid, 0.).to(tl.float32)
    c0 = tl.load(C + p, valid, 0.)
    c1 = tl.load(C + p + 32, valid, 0.)
    s0 = tl.load(S + p, valid, 0.)
    s1 = tl.load(S + p + 32, valid, 0.)
    if BWD:
        v0 = (a * c0).to(X.dtype.element_ty) + (b * s1).to(X.dtype.element_ty)
        v1 = (b * c1).to(X.dtype.element_ty) - (a * s0).to(X.dtype.element_ty)
    else:
        v0 = a * c0 - b * s0
        v1 = b * c1 + a * s1
    tl.store(Y + y, v0, valid)
    tl.store(Y + y + 32, v1, valid)


def _apply(x, c, s, bwd):
    out = x.new_empty(x.shape)
    if x.ndim != 3 or x.shape[-1] != 64 or c.shape != (x.shape[0], 1, 64) or c.shape != s.shape:
        raise ValueError("Expected [N,heads,64] with [N,1,64] positions")
    n = x.shape[0] * x.shape[1]
    _rope[(triton.cdiv(n, 32),)](x.contiguous(), c.contiguous(), s.contiguous(), out, n,
                                  x.shape[1], bwd, 32, num_warps=4, enable_fp_fusion=False)
    return out


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, c, s):
        ctx.save_for_backward(c, s)
        return _apply(q, c, s, False), _apply(k, c, s, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk):
        c, s = ctx.saved_tensors
        return _apply(dq, c, s, True), _apply(dk, c, s, True), None, None


class _Fast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, c, s, wq, wk, nq, nk):
        ctx.save_for_backward(q, k, c, s, wq, wk)
        ctx.eq, ctx.ek = nq.eps, nk.eps
        return _apply(nq(q), c, s, False), _apply(nk(k), c, s, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, du, dv):
        q, k, c, s, wq, wk = ctx.saved_tensors
        dq, dwq = _run(q, wq, c, s, ctx.eq, du.contiguous())
        dk, dwk = _run(k, wk, c, s, ctx.ek, dv.contiguous())
        return dq, dk, None, None, dwq, dwk, None, None


def qk(q, k, cos, sin, q_norm, k_norm):
    return _Rotate.apply(q_norm(q), k_norm(k), cos, sin)


def qk_fast(q, k, cos, sin, q_norm, k_norm):
    return _Fast.apply(q.contiguous(), k.contiguous(), cos.contiguous(), sin.contiguous(),
                       q_norm.weight.contiguous(), k_norm.weight.contiguous(), q_norm, k_norm)
