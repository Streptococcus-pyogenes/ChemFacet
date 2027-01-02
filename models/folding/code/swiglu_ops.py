"""Fused elementwise SwiGLU. Projections remain separate Muon matrices."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gate(G, U, DY, OUT, DU, n, BACKWARD: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    mask = j < n
    g = tl.load(G + j, mask, 0.0)
    u = tl.load(U + j, mask, 0.0)
    gf = g.to(tl.float32)
    sig = tl.sigmoid(gf)
    act = (gf * sig).to(g.dtype)
    if BACKWARD:
        dy = tl.load(DY + j, mask, 0.0)
        tl.store(DU + j, dy * act, mask)
        dact = (dy * u).to(g.dtype).to(tl.float32)
        tl.store(OUT + j, dact * sig * (1.0 + gf * (1.0 - sig)), mask)
    else:
        tl.store(OUT + j, act * u, mask)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        y = torch.empty_like(gate)
        ctx.save_for_backward(gate, up)
        _gate[(triton.cdiv(gate.numel(), 1024),)](gate, up, None, y, None, gate.numel(), False, 1024)
        return y

    @staticmethod
    def backward(ctx, dy):
        g, u = ctx.saved_tensors
        dg, du = torch.empty_like(g), torch.empty_like(u)
        _gate[(triton.cdiv(g.numel(), 1024),)](g, u, dy.contiguous(), dg, du, g.numel(), True, 1024)
        return dg, du


def swiglu(gate, up):
    if gate.is_cuda and gate.is_contiguous() and up.is_contiguous() and gate.dtype == up.dtype:
        return _SwiGLU.apply(gate, up)
    return F.silu(gate) * up
