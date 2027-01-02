"""Two 768-wide residual streams with rank-64 gated reads and scalar writes.

The projections use torch GEMM; Triton fuses the bandwidth-bound regions.
Forward keeps the projection logits, not sigmoid probabilities rounded to
BF16. Backward evaluates both sigmoid derivatives in FP32.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rms_pack(H, S, GH, GS, Inv, Z, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    mask = col < 768
    i = row * 768 + col
    j = row * 1536 + col
    h = tl.load(H + i, mask, 0.0).to(tl.float32)
    s = tl.load(S + i, mask, 0.0).to(tl.float32)
    gh = tl.load(GH + col, mask, 0.0).to(tl.float32)
    gs = tl.load(GS + col, mask, 0.0).to(tl.float32)
    rh = tl.rsqrt(tl.sum(h * h, 0) * (1.0 / 768.0) + EPS)
    rs = tl.rsqrt(tl.sum(s * s, 0) * (1.0 / 768.0) + EPS)
    tl.store(Inv + row * 2, rh)
    tl.store(Inv + row * 2 + 1, rs)
    tl.store(Z + j, h * rh * gh, mask)
    tl.store(Z + j + 768, s * rs * gs, mask)


@triton.jit
def _activate(A, U, W, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 64)
    x = 0.5 * tl.load(A + row * STRIDE + col).to(tl.float32)
    tl.store(U + row * 64 + col, x * tl.sigmoid(x))
    if STRIDE > 64:
        k = tl.arange(0, 2)
        a = tl.load(A + row * STRIDE + 64 + k).to(tl.float32)
        tl.store(W + row * 2 + k, 2.0 * tl.sigmoid(a * 0.5))


@triton.jit
def _activate_bwd(A, DU, DW, DA, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 64)
    i = row * STRIDE + col
    x = 0.5 * tl.load(A + i).to(tl.float32)
    du = tl.load(DU + row * 64 + col).to(tl.float32)
    p = tl.sigmoid(x)
    tl.store(DA + i, 0.5 * du * p * (1.0 + x * (1.0 - p)))
    if STRIDE > 64:
        k = tl.arange(0, 2)
        j = row * STRIDE + 64 + k
        dw = tl.load(DW + row * 2 + k).to(tl.float32)
        q = tl.sigmoid(0.5 * tl.load(A + j).to(tl.float32))
        # The factor 2 in the write weight cancels the input factor 1/2.
        tl.store(DA + j, dw * q * (1.0 - q))


@triton.jit
def _merge(H, S, GH, GS, Inv, Logits, Out):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    i = row * 768 + col
    j = row * 1536 + col
    rh = tl.load(Inv + row * 2)
    rs = tl.load(Inv + row * 2 + 1)
    zh = tl.load(H + i).to(tl.float32) * rh * tl.load(GH + col)
    zs = tl.load(S + i).to(tl.float32) * rs * tl.load(GS + col)
    ph = tl.sigmoid(tl.load(Logits + j).to(tl.float32))
    ps = tl.sigmoid(tl.load(Logits + j + 768).to(tl.float32))
    tl.store(Out + i, 0.5 * (ph * zh + ps * zs))


@triton.jit
def _merge_bwd_pack(H, S, GH, GS, Inv, Logits, DY, DLogits, Z):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    i = row * 768 + col
    j = row * 1536 + col
    grad = 0.5 * tl.load(DY + i).to(tl.float32)
    rh = tl.load(Inv + row * 2)
    rs = tl.load(Inv + row * 2 + 1)
    zh = tl.load(H + i).to(tl.float32) * rh * tl.load(GH + col)
    zs = tl.load(S + i).to(tl.float32) * rs * tl.load(GS + col)
    ph = tl.sigmoid(tl.load(Logits + j).to(tl.float32))
    ps = tl.sigmoid(tl.load(Logits + j + 768).to(tl.float32))
    tl.store(DLogits + j, grad * zh * ph * (1.0 - ph))
    tl.store(DLogits + j + 768, grad * zs * ps * (1.0 - ps))
    # Reuse the two normalized values for the projection weight derivative.
    tl.store(Z + j, zh)
    tl.store(Z + j + 768, zs)


@triton.jit
def _rms_grad(X, Inv, Logits, DZ, DX, gain, grad, row, col, BRANCH: tl.constexpr):
    mask = col < 768
    i = row * 768 + col
    j = row * 1536 + BRANCH * 768 + col
    inv = tl.load(Inv + row * 2 + BRANCH)
    xn = tl.load(X + i, mask, 0.0).to(tl.float32) * inv
    p = tl.sigmoid(tl.load(Logits + j, mask, 0.0).to(tl.float32))
    dz = tl.load(DZ + j, mask, 0.0).to(tl.float32) + grad * p
    dn = dz * gain
    projection = tl.sum(xn * dn, 0) * (1.0 / 768.0)
    tl.store(DX + i, inv * (dn - xn * projection), mask)
    return dz * xn


@triton.jit
def _rms_bwd(H, S, GH, GS, Inv, Logits, DY, DZ, DH, DS, Partial, N, GROUPS: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.arange(0, 1024)
    mask = col < 768
    gh = tl.load(GH + col, mask, 0.0).to(tl.float32)
    gs = tl.load(GS + col, mask, 0.0).to(tl.float32)
    ph = tl.full((1024,), 0.0, tl.float32)
    ps = tl.full((1024,), 0.0, tl.float32)
    for row in tl.range(pid, N, GROUPS, num_stages=2):
        grad = 0.5 * tl.load(DY + row * 768 + col, mask, 0.0).to(tl.float32)
        ph += _rms_grad(H, Inv, Logits, DZ, DH, gh, grad, row, col, 0)
        ps += _rms_grad(S, Inv, Logits, DZ, DS, gs, grad, row, col, 1)
    tl.store(Partial + pid * 1536 + col, ph, mask)
    tl.store(Partial + pid * 1536 + 768 + col, ps, mask)


@triton.jit
def _write(H, S, Delta, W, OH, OS):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    i = row * 768 + col
    d = tl.load(Delta + i).to(tl.float32)
    h = tl.load(H + i).to(tl.float32)
    s = tl.load(S + i).to(tl.float32)
    wh = tl.load(W + row * 2)
    ws = tl.load(W + row * 2 + 1)
    tl.store(OH + i, h + wh * d)
    tl.store(OS + i, s + ws * d)


@triton.jit
def _write_bwd(DH, DS, Delta, W, DDelta, DW):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    mask = col < 768
    i = row * 768 + col
    d = tl.load(Delta + i, mask, 0.0).to(tl.float32)
    dh = tl.load(DH + i, mask, 0.0).to(tl.float32)
    ds = tl.load(DS + i, mask, 0.0).to(tl.float32)
    wh = tl.load(W + row * 2)
    ws = tl.load(W + row * 2 + 1)
    tl.store(DDelta + i, dh * wh + ds * ws, mask)
    tl.store(DW + row * 2, tl.sum(d * dh, 0))
    tl.store(DW + row * 2 + 1, tl.sum(d * ds, 0))


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, s, gh, gs, proj, up, eps, dtype, gate_probe):
        n = h.shape[0]
        inv = h.new_empty((n, 2), dtype=torch.float32)
        z = h.new_empty((n, 1536), dtype=dtype)
        _rms_pack[(n,)](h, s, gh, gs, inv, z, eps, num_warps=4)
        proj = proj.to(dtype)
        up = up.to(dtype)
        a = F.linear(z, proj)
        del z
        u = a.new_empty((n, 64))
        weights = None if a.shape[1] == 64 else torch.empty_like(inv)
        _activate[(n,)](a, u, weights, a.shape[1], num_warps=1)
        logits = F.linear(u, up)
        out = logits.new_empty((n, 768))
        _merge[(n, 3)](h, s, gh, gs, inv, logits, out, num_warps=2)
        if gate_probe is not None:
            gate_probe(logits.detach(), None if weights is None else weights.detach())
        ctx.save_for_backward(h, s, gh, gs, inv, logits, a, u, proj, up)
        return out, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dw):
        h, s, gh, gs, inv, logits, a, u, proj, up = ctx.saved_tensors
        n = h.shape[0]
        dy = dy.contiguous()
        dlogits = torch.empty_like(logits)
        z = torch.empty_like(logits)
        _merge_bwd_pack[(n, 3)](h, s, gh, gs, inv, logits, dy, dlogits, z, num_warps=2)
        dup = dlogits.T @ u
        du = dlogits @ up
        del dlogits
        da = torch.empty_like(a)
        _activate_bwd[(n,)](a, du, None if dw is None else dw.contiguous(), da, a.shape[1], num_warps=1)
        dproj = da.T @ z
        del z
        dz = da @ proj
        dh, ds = torch.empty_like(h), torch.empty_like(s)
        groups = min(n, 1024)
        partial = inv.new_empty((groups, 2, 768))
        _rms_bwd[(groups,)](h, s, gh, gs, inv, logits, dy, dz, dh, ds, partial, n, groups, num_warps=4)
        dgh, dgs = partial.sum(0).unbind(0)
        return dh, ds, dgh, dgs, dproj.float(), dup.float(), None, None, None


class _Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, s, delta, weights):
        oh, os = torch.empty_like(h), torch.empty_like(s)
        _write[(h.shape[0], 3)](h, s, delta, weights, oh, os, num_warps=2)
        ctx.save_for_backward(delta, weights)
        return oh, os

    @staticmethod
    @once_differentiable
    def backward(ctx, dh, ds):
        delta, weights = ctx.saved_tensors
        dd, dw = torch.empty_like(delta), torch.empty_like(weights)
        _write_bwd[(delta.shape[0],)](
            dh.contiguous(), ds.contiguous(), delta, weights, dd, dw, num_warps=4
        )
        return dh, ds, dd, dw


def _dtype(h):
    if torch.is_autocast_enabled(h.device.type):
        return torch.get_autocast_dtype(h.device.type)
    return h.dtype


def gr_read(h, s, gain_h, gain_s, down, up, write=None, *, fused=True, eps=1e-5, gate_probe=None):
    """Return a mixed state and two FP32 write weights or None at the output.

    An optional validation callback receives detached read logits [N,1536]
    and the already-scaled write weights [N,2] or None.
    """
    if (
        h.ndim != 2
        or h.shape[1] != 768
        or h.shape != s.shape
        or gain_h.shape != (768,)
        or gain_s.shape != (768,)
        or down.shape != (64, 1536)
        or up.shape != (1536, 64)
        or (write is not None and write.shape != (2, 1536))
    ):
        raise ValueError("Expected two [N,768] streams with rank-64 gates")
    dtype = _dtype(h)
    if fused and h.is_cuda and h.shape[0] and dtype in (torch.bfloat16, torch.float32):
        # Separate parameters and gradients, one common-input GEMM.
        proj = down if write is None else torch.cat((down, write), dim=0)
        return _Read.apply(
            h.contiguous(),
            s.contiguous(),
            gain_h.contiguous(),
            gain_s.contiguous(),
            proj,
            up,
            eps,
            dtype,
            gate_probe,
        )

    def normalize(x, gain):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * gain.float()

    zh, zs = normalize(h, gain_h), normalize(s, gain_s)
    z = torch.cat((zh, zs), dim=-1).to(dtype)
    u = F.silu(F.linear(z, down.to(dtype)).float() * 0.5).to(dtype)
    logits = F.linear(u, up.to(dtype))
    ph, ps = logits.float().sigmoid().chunk(2, dim=-1)
    mixed = ((ph * zh + ps * zs) * 0.5).to(dtype)
    weights = None if write is None else 2.0 * torch.sigmoid(F.linear(z, write.to(dtype)).float() * 0.5)
    if gate_probe is not None:
        gate_probe(logits.detach(), None if weights is None else weights.detach())
    return mixed, weights


def gr_write(h, s, delta, weights, *, fused=True):
    """Residual writes of one shared update into two streams."""
    if (
        h.ndim != 2
        or h.shape[1] != 768
        or h.shape != s.shape
        or delta.shape != h.shape
        or weights.shape != (h.shape[0], 2)
    ):
        raise ValueError("Expected [N,768] states and update, [N,2] weights")
    if fused and h.is_cuda and h.shape[0]:
        return _Write.apply(h.contiguous(), s.contiguous(), delta.contiguous(), weights.contiguous())
    delta = delta.float()
    dh = delta * weights[:, :1].float()
    ds = delta * weights[:, 1:].float()
    return (h.float() + dh).to(h.dtype), (s.float() + ds).to(s.dtype)
