"""Bidirectional molecular Transformer initialized from the frozen AR model.

Parameter names and shapes intentionally match ``MolecularCausalLM`` exactly.
Packed molecules retain their individual FlashAttention sequence boundaries.
Activation checkpointing recomputes each block without splitting a GPU batch.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
try:
    from flash_attn import flash_attn_varlen_func
except ImportError:
    flash_attn_varlen_func = None


def _packed_sdpa(q, k, v, cu):
    """Keep packed sequences independent when using native PyTorch attention."""
    boundaries = cu.tolist()
    repeats = q.shape[1] // k.shape[1]
    parts = []
    for start, stop in zip(boundaries, boundaries[1:]):
        query = q[start:stop].transpose(0, 1)
        key = k[start:stop].transpose(0, 1).repeat_interleave(repeats, dim=0)
        value = v[start:stop].transpose(0, 1).repeat_interleave(repeats, dim=0)
        parts.append(F.scaled_dot_product_attention(
            query[None], key[None], value[None], dropout_p=0.0
        )[0].transpose(0, 1))
    return torch.cat(parts, dim=0)


class RMSNorm(nn.Module):
    def __init__(self, hidden, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x):
        source = x.float()
        normalized = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class BidirectionalAttention(nn.Module):
    def __init__(self, hidden, q_heads, kv_heads, head_dim, eps):
        super().__init__()
        self.q_heads, self.kv_heads, self.head_dim = q_heads, kv_heads, head_dim
        self.q_proj = nn.Linear(hidden, q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * head_dim, hidden, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim, eps), RMSNorm(head_dim, eps)
        self.output_gate = nn.Linear(hidden, q_heads, bias=False)

    def forward(self, x, cos, sin, cu, maximum):
        size = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(size, self.q_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(size, self.kv_heads, self.head_dim))
        v = self.v_proj(x).view(size, self.kv_heads, self.head_dim)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(v.dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(v.dtype)
        if q.is_cuda and flash_attn_varlen_func is not None:
            attended = flash_attn_varlen_func(q, k, v, cu, cu, maximum, maximum,
                                             dropout_p=0., causal=False)
        else:
            attended = _packed_sdpa(q, k, v, cu)
        attended = attended * torch.sigmoid(self.output_gate(x)).unsqueeze(-1)
        return self.o_proj(attended.reshape(size, self.q_heads * self.head_dim))


class SwiGLU(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class EncoderBlock(nn.Module):
    def __init__(self, hidden, ffn_intermediate, q_heads, kv_heads, head_dim, norm_eps):
        super().__init__()
        self.attn_norm = RMSNorm(hidden, norm_eps)
        self.ffn_norm = RMSNorm(hidden, norm_eps)
        self.attn = BidirectionalAttention(hidden, q_heads, kv_heads, head_dim, norm_eps)
        self.ffn = SwiGLU(hidden, ffn_intermediate)

    def forward(self, x, cos, sin, cu, maximum):
        x = x + self.attn(self.attn_norm(x), cos, sin, cu, maximum)
        return x + self.ffn(self.ffn_norm(x))


class MolecularMaskedLM(nn.Module):
    def __init__(self, hidden=768, layers=8, ffn_intermediate=2048,
                 q_heads=12, kv_heads=4, head_dim=64, vocab_size=320,
                 norm_eps=1e-5, rope_theta=10000., max_context=4096,
                 activation_checkpointing=True):
        super().__init__()
        if hidden != q_heads * head_dim or q_heads % kv_heads or head_dim % 2:
            raise ValueError("Incompatible attention dimensions")
        self.config = dict(hidden=hidden, layers=layers, ffn_intermediate=ffn_intermediate,
                           q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim,
                           vocab_size=vocab_size, norm_eps=norm_eps,
                           rope_theta=rope_theta, max_context=max_context)
        self.max_context = max_context
        self.activation_checkpointing = bool(activation_checkpointing)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.blocks = nn.ModuleList([EncoderBlock(hidden, ffn_intermediate, q_heads,
                                                  kv_heads, head_dim, norm_eps) for _ in range(layers)])
        self.norm = RMSNorm(hidden, norm_eps)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.register_buffer("inv_freq", 1. / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)),
                             persistent=False)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, mean=0., std=.02)

    def forward(self, input_ids_flat, positions_flat, cu_seqlens_cuda_int32, max_seqlen):
        if not 0 < max_seqlen <= self.max_context:
            raise ValueError(f"Sequence length {max_seqlen} exceeds native context {self.max_context}")
        with torch.autocast(device_type=input_ids_flat.device.type, enabled=False):
            angles = positions_flat.float().unsqueeze(-1) * self.inv_freq.float().unsqueeze(0)
            angles = torch.cat((angles, angles), dim=-1)
            cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
        x = self.embed(input_ids_flat)
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                # Dropout is zero everywhere, so no RNG state needs preserving.
                x = checkpoint(block, x, cos, sin, cu_seqlens_cuda_int32, max_seqlen,
                               use_reentrant=False, preserve_rng_state=False)
            else:
                x = block(x, cos, sin, cu_seqlens_cuda_int32, max_seqlen)
        return self.lm_head(self.norm(x))


__all__ = ["MolecularMaskedLM"]
