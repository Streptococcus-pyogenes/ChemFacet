"""Opt-in Fold GR ↔ AdaRMS and residual-write fusion.

State dicts are unchanged. The previous residual update and its read can
share one autograd node, so both residual gradients are accumulated inside
the RMS backward, before computing the write derivatives.
"""
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

import gr_ops as gr
import ada_ops as ada


# Tuning switches. Nonzero PAD adds dummy output rows only inside GEMM.
PAD = 0
FUSE_BACKWARD = True
CHUNK = 32
GROUPS = 1024


@triton.jit
def _write_pack(H, S, Delta, W, GH, GS, OH, OS, Inv, Z, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    keep = col < 768
    i = row * 768 + col
    j = row * 1536 + col
    d = tl.load(Delta + i, keep, 0.).to(tl.float32)
    h = tl.load(H + i, keep, 0.).to(tl.float32)
    s = tl.load(S + i, keep, 0.).to(tl.float32)
    # Quantize each written stream before the next GR reads it.
    oh = (h + tl.load(W + row * 2) * d).to(OH.dtype.element_ty)
    os = (s + tl.load(W + row * 2 + 1) * d).to(OS.dtype.element_ty)
    tl.store(OH + i, oh, keep)
    tl.store(OS + i, os, keep)
    h = oh.to(tl.float32)
    s = os.to(tl.float32)
    gh = tl.load(GH + col, keep, 0.).to(tl.float32)
    gs = tl.load(GS + col, keep, 0.).to(tl.float32)
    rh = tl.rsqrt(tl.sum(h * h, 0) * (1. / 768.) + EPS)
    rs = tl.rsqrt(tl.sum(s * s, 0) * (1. / 768.) + EPS)
    tl.store(Inv + row * 2, rh)
    tl.store(Inv + row * 2 + 1, rs)
    tl.store(Z + j, h * rh * gh, keep)
    tl.store(Z + j + 768, s * rs * gs, keep)


@triton.jit
def _mixed(H, S, Inv, Logits, gh, gs, row, col):
    mask = col < 768
    i = row * 768 + col
    j = row * 1536 + col
    rh = tl.load(Inv + row * 2)
    rs = tl.load(Inv + row * 2 + 1)
    zh = tl.load(H + i, mask, 0.).to(tl.float32) * rh * gh
    zs = tl.load(S + i, mask, 0.).to(tl.float32) * rs * gs
    ph = tl.sigmoid(tl.load(Logits + j, mask, 0.).to(tl.float32))
    ps = tl.sigmoid(tl.load(Logits + j + 768, mask, 0.).to(tl.float32))
    mix = (0.5 * (ph * zh + ps * zs)).to(Logits.dtype.element_ty)
    return mix.to(tl.float32), ph, ps, zh, zs


@triton.jit
def _mix_ada(H, S, GH, GS, Inv, Logits, Gain, Mod, Labels, Mix, R, Y, stride, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    keep = col < 768
    off = tl.load(Labels + row) * stride
    gh = tl.load(GH + col, keep, 0.).to(tl.float32)
    gs = tl.load(GS + col, keep, 0.).to(tl.float32)
    gain = tl.load(Gain + col, keep, 0.).to(tl.float32)
    gamma = tl.load(Mod + off + col, keep, 0.).to(tl.float32)
    beta = tl.load(Mod + off + col + 768, keep, 0.).to(tl.float32)
    x, _, _, _, _ = _mixed(H, S, Inv, Logits, gh, gs, row, col)
    if Mix is not None:
        tl.store(Mix + row * 768 + col, x, keep)
    r = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 768.) + EPS)
    tl.store(R + row, r)
    tl.store(Y + row * 768 + col, ((x * r) * gain) * (1.0 + gamma) + beta, keep)


@triton.jit
def _mix_ada_grad(
    H, S, GH, GS, Inv, Logits, Gain, Mod, Cu, Labels, R, DY, DX, Partial, DLogits, Z,
    stride, groups, CHUNK: tl.constexpr,
):
    # Same deterministic segment indexing and reduction order as ada_ops.
    pid = tl.program_id(0)
    if pid < groups:
        batch = pid
        first = tl.load(Cu + pid).to(tl.int32)
    else:
        first = (pid - groups + 1) * CHUNK
        batch = tl.load(Labels + first - 1).to(tl.int32)
    chunk = first // CHUNK
    end = tl.minimum(tl.load(Cu + batch + 1), (chunk + 1) * CHUNK)
    col = tl.arange(0, 1024)
    keep = col < 768
    gh = tl.load(GH + col, keep, 0.).to(tl.float32)
    gs = tl.load(GS + col, keep, 0.).to(tl.float32)
    gain = tl.load(Gain + col, keep, 0.).to(tl.float32)
    gamma = tl.load(Mod + batch * stride + col, keep, 0.).to(tl.float32)
    weight = gain * (1. + gamma)
    prod = tl.full((1024,), 0., tl.float32)
    bias = tl.full((1024,), 0., tl.float32)
    for row in tl.range(first, end, num_stages=2):
        i = row * 768 + col
        j = row * 1536 + col
        x, ph, ps, zh, zs = _mixed(H, S, Inv, Logits, gh, gs, row, col)
        tl.store(Z + j, zh, keep)
        tl.store(Z + j + 768, zs, keep)
        r = tl.load(R + row)
        xn = x * r
        dy = tl.load(DY + i, keep, 0.).to(tl.float32)
        prod += xn * dy
        bias += dy
        dn = dy * weight
        dot = tl.sum(dn * xn, 0) * (1. / 768.)
        dx = ((dn - xn * dot) * r).to(DX.dtype.element_ty)
        tl.store(DX + i, dx, keep)
        grad = 0.5 * dx.to(tl.float32)
        tl.store(DLogits + j, grad * zh * ph * (1. - ph), keep)
        tl.store(DLogits + j + 768, grad * zs * ps * (1. - ps), keep)
    part = (chunk + batch) * 1536 + col
    tl.store(Partial + part, prod, keep)
    tl.store(Partial + part + 768, bias, keep)


@triton.jit
def _branch_grad(X, Inv, Logits, DZ, DX, DSkip, gain, grad, row, col, BRANCH: tl.constexpr):
    mask = col < 768
    i = row * 768 + col
    j = row * 1536 + BRANCH * 768 + col
    inv = tl.load(Inv + row * 2 + BRANCH)
    xn = tl.load(X + i, mask, 0.).to(tl.float32) * inv
    p = tl.sigmoid(tl.load(Logits + j, mask, 0.).to(tl.float32))
    dz = tl.load(DZ + j, mask, 0.).to(tl.float32) + grad * p
    dn = dz * gain
    projection = tl.sum(xn * dn, 0) * (1. / 768.)
    dx = (inv * (dn - xn * projection)).to(DX.dtype.element_ty)
    residual = tl.load(DSkip + i, mask, 0.).to(tl.float32)
    total = (dx.to(tl.float32) + residual).to(DX.dtype.element_ty)
    tl.store(DX + i, total, mask)
    return dz * xn, total.to(tl.float32)


@triton.jit
def _rms_write_grad(
    H, S, GH, GS, Inv, Logits, DY, DZ, DH, DS, SkipH, SkipS,
    Delta, W, DDelta, DW, Partial, N, GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, 1024)
    keep = col < 768
    gh = tl.load(GH + col, keep, 0.).to(tl.float32)
    gs = tl.load(GS + col, keep, 0.).to(tl.float32)
    ph = tl.full((1024,), 0., tl.float32)
    ps = tl.full((1024,), 0., tl.float32)
    for row in tl.range(pid, N, GROUPS, num_stages=2):
        i = row * 768 + col
        grad = 0.5 * tl.load(DY + i, keep, 0.).to(tl.float32)
        dhg, dh = _branch_grad(H, Inv, Logits, DZ, DH, SkipH, gh, grad, row, col, 0)
        dsg, ds = _branch_grad(S, Inv, Logits, DZ, DS, SkipS, gs, grad, row, col, 1)
        ph += dhg
        ps += dsg
        d = tl.load(Delta + i, keep, 0.).to(tl.float32)
        wh = tl.load(W + row * 2)
        ws = tl.load(W + row * 2 + 1)
        tl.store(DDelta + i, dh * wh + ds * ws, keep)
        tl.store(DW + row * 2, tl.sum(d * dh, 0))
        tl.store(DW + row * 2 + 1, tl.sum(d * ds, 0))
    tl.store(Partial + pid * 1536 + col, ph, keep)
    tl.store(Partial + pid * 1536 + 768 + col, ps, keep)

class _GRAdaptive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, s, delta, weights, gh, gs, proj, up, gain, mod, cu, labels, eps, dtype, probe):
        n = h.shape[0]
        inv = h.new_empty((n, 2), dtype=torch.float32)
        z = h.new_empty((n, 1536), dtype=dtype)
        if delta is None:
            gr._rms_pack[(n,)](h, s, gh, gs, inv, z, 1e-5, num_warps=4)
        else:
            oh, os = torch.empty_like(h), torch.empty_like(s)
            _write_pack[(n,)](h, s, delta, weights, gh, gs, oh, os, inv, z, 1e-5, num_warps=4)
            h, s = oh, os
        proj, up = proj.to(dtype), up.to(dtype)
        a = F.linear(z, proj)
        del z
        u = a.new_empty((n, 64))
        w = None if a.shape[1] == 64 else torch.empty_like(inv)
        gr._activate[(n,)](a, u, w, a.shape[1], num_warps=1)
        logits = F.linear(u, up)
        out = logits.new_empty((n, 768))
        mix = None if FUSE_BACKWARD else torch.empty_like(out)
        r = inv.new_empty(n)
        _mix_ada[(n,)](
            h, s, gh, gs, inv, logits, gain, mod, labels, mix, r, out, mod.stride(0), eps,
            num_warps=4,
        )
        if probe is not None:
            probe(logits.detach(), None if w is None else w.detach())
        ctx.save_for_backward(
            h, s, delta, weights, gh, gs, inv, logits, a, u, proj, up, gain, mod, cu, labels, mix, r
        )
        ctx.chunk, ctx.groups = CHUNK, min(n, GROUPS)
        if delta is None:
            return None, None, out, w
        return h, s, out, w

    @staticmethod
    @once_differentiable
    def backward(ctx, skip_h, skip_s, dy, dw):
        (h, s, delta, weights, gh, gs, inv, logits, a, u, proj, up,
         gain, mod, cu, labels, mix, r) = ctx.saved_tensors
        n, b = h.shape[0], mod.shape[0]
        slots = n // ctx.chunk + b
        partial = inv.new_empty((slots, 1536))
        dg = inv.new_empty((b, 768))
        dm = mod.new_empty(mod.shape)
        dx = logits.new_empty((n, 768))
        dlogits, z = torch.empty_like(logits), torch.empty_like(logits)
        if mix is None:
            _mix_ada_grad[(slots,)](
                h, s, gh, gs, inv, logits, gain, mod, cu, labels, r, dy.contiguous(), dx,
                partial, dlogits, z, mod.stride(0), b, ctx.chunk, num_warps=4,
            )
        else:
            ada._ada_backward[(slots,)](
                mix, gain, mod, cu, labels, r, dy.contiguous(), dx, partial, mod.stride(0),
                b, ctx.chunk, num_warps=4,
            )
            gr._merge_bwd_pack[(n, 3)](
                h, s, gh, gs, inv, logits, dx, dlogits, z, num_warps=2,
            )
        ada._ada_reduce[(b, 12)](
            gain, mod, cu, partial, dm, dg, mod.stride(0), ctx.chunk, num_warps=2,
        )
        del partial
        dup = dlogits.T @ u
        du = dlogits @ up
        del dlogits
        da = torch.zeros_like(a) if a.shape[1] > 66 else torch.empty_like(a)
        gr._activate_bwd[(n,)](
            a, du, None if dw is None else dw.contiguous(), da, a.shape[1], num_warps=1
        )
        dproj = da.T @ z
        del z
        dz = da @ proj
        dh, ds = torch.empty_like(h), torch.empty_like(s)
        groups = ctx.groups
        partial = inv.new_empty((groups, 2, 768))
        if delta is None:
            dd = dweights = None
            gr._rms_bwd[(groups,)](
                h, s, gh, gs, inv, logits, dx, dz, dh, ds, partial, n, groups, num_warps=4,
            )
        else:
            dd, dweights = torch.empty_like(delta), torch.empty_like(weights)
            _rms_write_grad[(groups,)](
                h, s, gh, gs, inv, logits, dx, dz, dh, ds, skip_h.contiguous(), skip_s.contiguous(),
                delta, weights, dd, dweights, partial, n, groups, num_warps=4,
            )
        dgh, dgs = partial.sum(0).unbind(0)
        return (dh, ds, dd, dweights, dgh, dgs, dproj.float(), dup.float(), dg.sum(0), dm,
                None, None, None, None, None)


def _apply(delta, weights, module, h, s, norm, mod, cu, labels, probe):
    dtype = gr._dtype(h)
    n = h.shape[0]
    assert h.shape == s.shape == (n, 768)
    assert h.is_cuda and n and dtype in (torch.bfloat16, torch.float32)
    assert labels.shape == (n,) and mod.shape == (cu.numel() - 1, 1536)
    if delta is not None:
        assert delta.shape == h.shape and weights.shape == (n, 2)
        delta, weights = delta.contiguous(), weights.contiguous()
    proj = module.down.weight
    if module.write is not None:
        proj = torch.cat((proj, module.write.weight), dim=0)
        if PAD:
            proj = F.pad(proj, (0, 0, 0, PAD))
    return _GRAdaptive.apply(
        h.contiguous(), s.contiguous(), delta, weights,
        module.norm_h.weight, module.norm_s.weight, proj, module.up.weight, norm.weight,
        mod if mod.stride(1) == 1 else mod.contiguous(), cu.contiguous(), labels.contiguous(),
        norm.eps, dtype, probe,
    )


def read(module, h, s, norm, mod, cu, labels, probe=None):
    """GR read followed by AdaRMS. Also supports the final read without a write."""
    return _apply(None, None, module, h, s, norm, mod, cu, labels, probe)[2:]


def write_read(delta, weights, module, h, s, norm, mod, cu, labels, probe=None):
    """Previous residual write and next read. Return updated h, s, a, weights."""
    return _apply(delta, weights, module, h, s, norm, mod, cu, labels, probe)
