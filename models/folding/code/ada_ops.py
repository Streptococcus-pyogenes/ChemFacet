"""Per-complex adaptive RMSNorm on packed 768-wide residuals.

The fused path indexes one modulation per complex. Its backward reduces in
bounded chunks, so neither long nor very uneven complexes need token-sized
copies of a [gamma, beta] tensor. All reductions use single precision.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_WIDTH = 768
_CHUNK = 32


@triton.jit
def _ada_forward(X, Gain, Mod, Labels, Inv, Y, stride_mod, eps: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    keep = col < 768
    base = tl.load(Labels + row) * stride_mod
    x = tl.load(X + row * 768 + col, keep, 0.0).to(tl.float32)
    gain = tl.load(Gain + col, keep, 0.0).to(tl.float32)
    gamma = tl.load(Mod + base + col, keep, 0.0).to(tl.float32)
    beta = tl.load(Mod + base + 768 + col, keep, 0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 768.0) + eps)
    tl.store(Inv + row, r)
    tl.store(Y + row * 768 + col, ((x * r) * gain) * (1.0 + gamma) + beta, keep)


@triton.jit
def _ada_backward(
    X, Gain, Mod, Cu, Labels, Inv, DY, DX, Partial, stride_mod, groups, CHUNK: tl.constexpr
):
    # Union of two sets of starts: one per complex, and every positive CHUNK
    # boundary. At a coincidence the preceding complex owns an empty chunk,
    # leaving a unique slot for both starts. No atomics or prefix search.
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
    gain = tl.load(Gain + col, keep, 0.0).to(tl.float32)
    gamma = tl.load(Mod + batch * stride_mod + col, keep, 0.0).to(tl.float32)
    weight = gain * (1.0 + gamma)
    prod = tl.full((1024,), 0.0, tl.float32)
    bias = tl.full((1024,), 0.0, tl.float32)
    for i in tl.range(first, end, num_stages=2):
        offs = i * 768 + col
        inv = tl.load(Inv + i)
        normed = tl.load(X + offs, keep, 0.0).to(tl.float32) * inv
        dy = tl.load(DY + offs, keep, 0.0).to(tl.float32)
        prod += normed * dy
        bias += dy
        dn = dy * weight
        dot = tl.sum(dn * normed, axis=0) * (1.0 / 768.0)
        tl.store(DX + offs, (dn - normed * dot) * inv, keep)
    part = (chunk + batch) * 1536 + col
    tl.store(Partial + part, prod, keep)
    tl.store(Partial + part + 768, bias, keep)


@triton.jit
def _ada_reduce(Gain, Mod, Cu, Partial, DMod, DGain, stride_mod, CHUNK: tl.constexpr):
    batch = tl.program_id(0)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    first = tl.load(Cu + batch) // CHUNK + batch
    stop = tl.load(Cu + batch + 1) // CHUNK + batch + 1
    prod = tl.full((16, 64), 0.0, tl.float32)
    bias = tl.full((16, 64), 0.0, tl.float32)
    for i in tl.range(first, stop, 16):
        slot = i + tl.arange(0, 16)
        ptr = Partial + slot[:, None] * 1536 + col[None, :]
        prod += tl.load(ptr, slot[:, None] < stop, 0.0)
        bias += tl.load(ptr + 768, slot[:, None] < stop, 0.0)
    total = tl.sum(prod, axis=0)
    gain = tl.load(Gain + col).to(tl.float32)
    gamma = tl.load(Mod + batch * stride_mod + col).to(tl.float32)
    tl.store(DMod + batch * 1536 + col, total * gain)
    tl.store(DMod + batch * 1536 + 768 + col, tl.sum(bias, axis=0))
    tl.store(DGain + batch * 768 + col, total * (1.0 + gamma))


class _AdaptiveRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, mod, cu, labels, eps):
        n = x.shape[0]
        y = torch.empty_like(x)
        inv = x.new_empty(n, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _ada_forward[(n,)](x, gain, mod, labels, inv, y, mod.stride(0), eps, num_warps=4)
        ctx.save_for_backward(x, gain, mod, cu, labels, inv)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, gain, mod, cu, labels, inv = ctx.saved_tensors
        b = mod.shape[0]
        slots = x.shape[0] // _CHUNK + b
        partial = x.new_empty((slots, 2 * _WIDTH), dtype=torch.float32)
        dg = x.new_empty((b, _WIDTH), dtype=torch.float32)
        dm = mod.new_empty(mod.shape)
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _ada_backward[(slots,)](
                x,
                gain,
                mod,
                cu,
                labels,
                inv,
                dy.contiguous(),
                dx,
                partial,
                mod.stride(0),
                b,
                _CHUNK,
                num_warps=4,
            )
            _ada_reduce[(b, _WIDTH // 64)](
                gain,
                mod,
                cu,
                partial,
                dm,
                dg,
                mod.stride(0),
                _CHUNK,
                num_warps=2,
            )
        return dx, dg.sum(0), dm, None, None, None


def ada_rms(x, gain, mod, cu, labels, *, fused=True, eps=1e-5):
    """Normalize rows with a learned gain and per-complex [gamma, beta].

    cu contains B+1 cumulative lengths including the final row count. labels
    must map each row to its enclosing cu interval. The caller provides these
    together for either the full packed state or the residue-only readout.
    """
    if (
        x.ndim != 2
        or x.shape[1] != _WIDTH
        or gain.shape != (_WIDTH,)
        or mod.ndim != 2
        or mod.shape[1] != 2 * _WIDTH
        or cu.shape != (len(mod) + 1,)
        or labels.shape != (len(x),)
    ):
        raise ValueError("Inconsistent packed AdaRMS dimensions")
    if cu.dtype not in (torch.int32, torch.int64) or labels.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected integer packed boundaries and labels")
    if not all(t.device == x.device for t in (gain, mod, labels, cu)):
        raise ValueError("All AdaRMS inputs must share a device")
    if not fused or not x.is_cuda or x.shape[0] == 0:
        z = x.float()
        xn = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
        gamma, beta = mod.float().index_select(0, labels).chunk(2, dim=-1)
        return ((xn * gain.float()) * (1 + gamma) + beta).to(x.dtype)
    if mod.stride(1) != 1:
        mod = mod.contiguous()
    return _AdaptiveRMS.apply(
        x.contiguous(), gain.contiguous(), mod, cu.contiguous(), labels.contiguous(), eps
    )
