"""Fold attention fast paths. Accept separate or packed Q/K projections."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rot(X, W, C, S, Y, DY, DW, n, stride, eps, H: tl.constexpr,
         BWD: tl.constexpr, B: tl.constexpr):
    # Each row is a head. Columns 0..31 pair with columns 32..63.
    row = tl.program_id(0) * B + tl.arange(0, B)
    i = tl.arange(0, 32)
    valid = row[:, None] < n
    pos = row // H
    xp = (pos * stride + (row % H) * 64)[:, None] + i[None, :]
    p = pos[:, None] * 64 + i[None, :]
    y = row[:, None] * 64 + i[None, :]
    a = tl.load(X + xp, valid, 0.).to(tl.float32)
    b = tl.load(X + xp + 32, valid, 0.).to(tl.float32)
    w0 = tl.load(W + i).to(tl.float32)
    w1 = tl.load(W + i + 32).to(tl.float32)
    c0 = tl.load(C + p, valid, 0.)
    c1 = tl.load(C + p + 32, valid, 0.)
    s0 = tl.load(S + p, valid, 0.)
    s1 = tl.load(S + p + 32, valid, 0.)
    inv = 1. / tl.sqrt(tl.sum(a * a + b * b, 1) * (1. / 64.) + eps)
    h0 = a * inv[:, None]
    h1 = b * inv[:, None]
    if BWD:
        d0 = tl.load(DY + y, valid, 0.).to(tl.float32)
        d1 = tl.load(DY + y + 32, valid, 0.).to(tl.float32)
        # Eager RoPE casts each branch to FP32 separately. Gradients of
        # both casts are rounded separately before the branches merge.
        g0 = ((d0 * c0).to(X.dtype.element_ty) + (d1 * s1).to(X.dtype.element_ty)).to(tl.float32)
        g1 = ((d1 * c1).to(X.dtype.element_ty) - (d0 * s0).to(X.dtype.element_ty)).to(tl.float32)
        p0 = g0 * w0[None, :]
        p1 = g1 * w1[None, :]
        u = tl.sum(h0 * p0 + h1 * p1, 1) * (1. / 64.)
        v0 = (p0 - h0 * u[:, None]) * inv[:, None]
        v1 = (p1 - h1 * u[:, None]) * inv[:, None]
        wi = tl.program_id(0) * 64 + i
        tl.store(DW + wi, tl.sum(g0 * h0, 0))
        tl.store(DW + wi + 32, tl.sum(g1 * h1, 0))
    else:
        r0 = (h0 * w0[None, :]).to(X.dtype.element_ty).to(tl.float32)
        r1 = (h1 * w1[None, :]).to(X.dtype.element_ty).to(tl.float32)
        v0 = r0 * c0 - r1 * s0
        v1 = r1 * c1 + r0 * s1
    tl.store(Y + y, v0, valid)
    tl.store(Y + y + 32, v1, valid)


def _run(x, w, c, s, eps, dy=None):
    heads = x.shape[1]
    n = x.shape[0] * heads
    bwd = dy is not None
    rows = 32
    blocks = triton.cdiv(n, rows)
    out = x.new_empty(x.shape)
    part = x.new_empty((blocks, 64), dtype=torch.float32) if bwd else None
    _rot[(blocks,)](x, w, c, s, out, dy, part, n, x.stride(0), eps, heads,
                    bwd, rows, num_warps=4, enable_fp_fusion=False)
    if bwd:
        return out, part.sum(0).to(w.dtype)
    return out


class _QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, c, s, wq, wk, eq, ek):
        ctx.save_for_backward(q, k, c, s, wq, wk)
        ctx.eq, ctx.ek = eq, ek
        return _run(q, wq, c, s, eq), _run(k, wk, c, s, ek)

    @staticmethod
    @once_differentiable
    def backward(ctx, du, dv):
        q, k, c, s, wq, wk = ctx.saved_tensors
        dq, dwq = _run(q, wq, c, s, ctx.eq, du.contiguous())
        dk, dwk = _run(k, wk, c, s, ctx.ek, dv.contiguous())
        return dq, dk, None, None, dwq, dwk, None, None


def qk(q, k, cos, sin, q_norm, k_norm):
    """Fused independent RMSNorm and position rotations, preserving the norm rounding."""
    if not (q.is_cuda and q.shape[0] > 0 and q.dtype == k.dtype and
            q.shape[-1] == k.shape[-1] == 64 and q.shape[0] == k.shape[0] and
            cos.shape == sin.shape == (q.shape[0], 1, 64) and
            cos.dtype == sin.dtype == torch.float32 and not (cos.requires_grad or sin.requires_grad)):
        def eager(x, norm):
            z = norm(x)
            a, b = z.float().chunk(2, dim=-1)
            return (z.float() * cos + torch.cat((-b, a), dim=-1) * sin).to(x.dtype)
        return eager(q, q_norm), eager(k, k_norm)
    if q.stride()[-2:] != (64, 1):
        q = q.contiguous()
    if k.stride()[-2:] != (64, 1):
        k = k.contiguous()
    return _QK.apply(q, k, cos.contiguous(), sin.contiguous(), q_norm.weight.contiguous(),
                     k_norm.weight.contiguous(), q_norm.eps, k_norm.eps)


@triton.jit
def _gate(X, L, Y, DY, DL, n, BWD: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    i = row[:, None] * 64 + tl.arange(0, 64)[None, :]
    valid = row < n
    logits = tl.load(L + row, valid, 0.)
    a = tl.sigmoid(logits.to(tl.float32)).to(logits.dtype)
    x = tl.load(X + i, valid[:, None], 0.)
    if BWD:
        dy = tl.load(DY + i, valid[:, None], 0.)
        g = tl.sum((x * dy).to(tl.float32), 1).to(logits.dtype).to(tl.float32)
        p = a.to(tl.float32)
        # Match sigmoid_backward on CUDA. Its intermediate products use the input dtype.
        tl.store(DL + row, (g.to(logits.dtype) * (1. - p).to(logits.dtype)) * a, valid)
        tl.store(Y + i, dy * a[:, None], valid[:, None])
    else:
        tl.store(Y + i, x * a[:, None], valid[:, None])


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l):
        out = torch.empty_like(x)
        _gate[(triton.cdiv(l.numel(), 16),)](x, l, out, None, None, l.numel(), False, 16, num_warps=4)
        ctx.save_for_backward(x, l)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, l = ctx.saved_tensors
        dx, dl = torch.empty_like(x), torch.empty_like(l)
        _gate[(triton.cdiv(l.numel(), 16),)](x, l, dx, dy.contiguous(), dl, l.numel(), True, 16, num_warps=4)
        return dx, dl


def gate(attended, logits):
    if (attended.is_cuda and attended.dtype == logits.dtype and attended.shape[-1] == 64
            and attended.shape[:-1] == logits.shape and logits.numel()):
        return _Gate.apply(attended.contiguous(), logits.contiguous())
    return attended * logits.sigmoid().unsqueeze(-1)
