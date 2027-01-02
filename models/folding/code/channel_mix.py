"""Channel-wise layer weights on frozen encoder outputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, W, Out, n, D: tl.constexpr, L: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float32)
    for j in tl.static_range(L):
        x = tl.load(X + j*n + i, mask=i < n, other=0.)
        w = tl.load(W + j*D + i % D)
        acc += x.to(tl.float32) * w.to(tl.float32)
    tl.store(Out + i, acc, mask=i < n)


@triton.jit
def _partial(X, G, Tmp, rows, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    j = tl.program_id(2)
    block = tl.program_id(1)
    r = block * R + tl.arange(0, R)
    c = tl.program_id(0) * C + tl.arange(0, C)
    i = r[:, None] * D + c[None, :]
    x = tl.load(X + j*rows*D + i, mask=r[:, None] < rows, other=0.)
    g = tl.load(G + i, mask=r[:, None] < rows, other=0.)
    part = tl.sum(x.to(tl.float32) * g.to(tl.float32), axis=0)
    tl.store(Tmp + (j * tl.num_programs(1) + block) * D + c, part)


class _FrozenMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        # Match the bf16 inputs and float accumulation of the original matmul.
        l, rows, d = x.shape
        assert d % 64 == 0 and x.is_contiguous() and not x.requires_grad
        assert w.shape == (l, d) and w.is_contiguous() and w.dtype == torch.float32
        out = x.new_empty((rows, d))
        _forward[(triton.cdiv(out.numel(), 512),)](x, w.to(x.dtype), out, out.numel(), d, l, 512)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        l, rows, d = x.shape
        blocks = triton.cdiv(rows, 128)
        tmp = torch.empty((l, blocks, d), dtype=torch.float32, device=x.device)
        _partial[(d // 64, blocks, l)](x, grad.contiguous(), tmp, rows, d, 128, 64)
        return None, tmp.sum(dim=1)


def channel_mix(layers, logits):
    weights = logits.float().softmax(dim=0)
    if layers.is_cuda and not layers.requires_grad:
        return _FrozenMix.apply(layers, weights)
    return (layers.float() * weights.to(layers.dtype).float()[:, None, :]).sum(0).to(layers.dtype)
