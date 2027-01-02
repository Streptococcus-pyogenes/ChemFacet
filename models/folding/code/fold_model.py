"""Two-stream sequence-conditioned velocity field. Input and output use the same frame."""

import math
import torch
from torch import nn
import molecular_masked_model as M
from molecular_structure_model import MolecularStructureModel
from plan import BASE, REGS
from channel_mix import channel_mix
from gr_ops import gr_read, gr_write
from ada_ops import ada_rms

S_CKPT = BASE / "sequence11.pt"
H_CKPT = BASE / "structure14.pt"
D, RANK, SITES = 768, 64, 25
FRAME = "input_frame"
MODEL_NAME = "chemfacet-fold-172m"
SIZES = (172_030_985, 96_353_033)


def linear(a, b):
    return nn.Linear(a, b, bias=False)


def rope(pos, freq, second=None):
    p = pos.float().unsqueeze(1)
    if second is None:
        ang = p * freq
    else:
        # Local and chain-offset axes. Monomers keep the original phases.
        ang = torch.stack((p * freq[::2], second.float().unsqueeze(1) * freq[1::2]), dim=-1).flatten(1)
    ang = torch.cat((ang, ang), dim=-1)[:, None, :]
    return ang.cos(), ang.sin()


class GR(nn.Module):
    """One independent read plus optional write. The last read feeds the head."""

    def __init__(self, *, read_only=False):
        super().__init__()
        self.norm_h = M.RMSNorm(D)
        self.norm_s = M.RMSNorm(D)
        self.down = linear(2 * D, RANK)
        self.up = linear(RANK, 2 * D)
        self.write = None if read_only else linear(2 * D, 2)
        nn.init.normal_(self.up.weight, std=0.01)
        if self.write is not None:
            nn.init.zeros_(self.write.weight)

    def forward(self, h, s, *, fused, probe):
        return gr_read(
            h,
            s,
            self.norm_h.weight,
            self.norm_s.weight,
            self.down.weight,
            self.up.weight,
            None if self.write is None else self.write.weight,
            fused=fused,
            gate_probe=probe,
        )


class Fold(nn.Module):
    def __init__(self, *, initialize=True, fused=True):
        super().__init__()
        self.fused = fused
        self.encoder = M.MolecularMaskedLM(
            layers=12, vocab_size=64, max_context=47540, activation_checkpointing=False
        )
        if initialize:
            checkpoint = torch.load(S_CKPT, map_location="cpu", mmap=True, weights_only=True)
            self.encoder.load_state_dict(checkpoint["model_state_dict"], strict=True)
            del checkpoint
        del self.encoder.lm_head
        self.encoder.requires_grad_(False).eval()
        # Keep frequency buffers in FP32.
        self.encoder.embed.bfloat16()
        self.encoder.blocks.bfloat16()
        self.encoder.norm.bfloat16()
        self.structure = MolecularStructureModel(activation_checkpointing=False)
        del self.structure.coordinate_head
        if initialize:
            checkpoint = torch.load(H_CKPT, map_location="cpu", mmap=True, weights_only=True)
            weights = dict(checkpoint["model"])
            for key in ("coordinate_head.weight", "coordinate_head.bias"):
                del weights[key]
            self.structure.load_state_dict(weights, strict=True)
            del checkpoint, weights

        self.mix = nn.Parameter(torch.zeros(13, D))
        self.base = nn.Sequential(M.RMSNorm(D), linear(D, D))
        self.proj = M.SwiGLU(D, 2048)
        self.time_proj = nn.Sequential(linear(256, 1024), nn.SiLU(), linear(1024, 256))
        # Stack 25 independent matrices into one GEMM per batch, not per residue.
        self.ada_proj = linear(256, SITES * 2 * D)
        nn.init.zeros_(self.ada_proj.weight)
        self.gr = nn.ModuleList(GR(read_only=(j == SITES - 1)) for j in range(SITES))
        self.velocity_head = nn.Linear(D, 9)
        nn.init.normal_(self.velocity_head.weight, std=0.02)
        nn.init.zeros_(self.velocity_head.bias)
        self.register_buffer("time_freq", 2 * math.pi * torch.logspace(-1, 2, 128))
        self.register_buffer("ones", torch.ones(D, dtype=torch.bfloat16), persistent=False)
        if self.sizes() != SIZES or self.structure.register_tokens.shape != (REGS, D):
            raise RuntimeError(f"Architecture mismatch: {self.sizes()}")

    def sizes(self):
        return sum(p.numel() for p in self.parameters()), sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def layers(self, b):
        e = self.encoder
        args = (*rope(b["seqpos"], e.inv_freq), b["cu_s"], b["max_s"])
        x = e.embed(b["tok"])

        def unit(z):
            return M.rms_norm_fn(z.index_select(0, b["lm_ix"]), self.ones, None, eps=1e-6)

        layers = [unit(x)]
        for i, blk in enumerate(e.blocks):
            x = blk(x, *args)
            layers.append(unit(e.norm(x) if i == 11 else x))
        return torch.stack(layers, 0)

    def condition(self, b):
        states = self.layers(b)
        if self.fused:
            z = channel_mix(states, self.mix)
        else:
            w = self.mix.float().softmax(dim=0).to(states.dtype).float()
            z = (states.float() * w[:, None, :]).sum(0).to(states.dtype)
        s = self.base(z)
        return s + self.proj(s)

    def modulation(self, t):
        phase = t.float()[:, None] * self.time_freq
        shared = self.time_proj(torch.cat((phase.sin(), phase.cos()), 1))
        return self.ada_proj(shared).view(-1, SITES, 2 * D).unbind(1)

    def forward(self, b, xt, t, condition=None, *, gate_probe=None):
        st = self.structure
        ix, cu = b["ix"], b["cu_h"]
        n = b["labels"].numel()
        if xt.shape != (ix.numel(), 3, 3) or t.shape != (cu.numel() - 1,):
            raise ValueError("Expected three XYZ slots per residue and one time per complex")
        ss = self.condition(b) if condition is None else condition
        s = ss.new_zeros((n, D)).index_copy_(0, ix, ss)
        # All generated slots are present, independently of the experimental target mask.
        feature = torch.cat((xt.reshape(-1, 9), xt.new_ones((len(xt), 3))), dim=1)
        hp = st.input_proj(feature)
        h = hp.new_empty((n, D)).index_copy_(0, ix, hp)
        h.index_copy_(0, b["reg"], st.register_tokens.to(h.dtype).repeat(t.numel(), 1))
        mods = self.modulation(t)
        labels = b["labels"].int()
        attn_args = (*rope(b["ax0"], st.inv_freq, b["ax1"]), cu, b["max_h"])

        def read(j, hidden, sequence, norm, offsets, group):
            probe = gate_probe(j) if gate_probe is not None else None
            m, w = self.gr[j](hidden, sequence, fused=self.fused, probe=probe)
            a = ada_rms(m, norm.weight, mods[j], offsets, group, fused=self.fused, eps=norm.eps)
            return a, w

        for i, block in enumerate(st.blocks):
            a, w = read(2 * i, h, s, block.attn_norm, cu, labels)
            h, s = gr_write(h, s, block.attn(a, *attn_args), w, fused=self.fused)
            a, w = read(2 * i + 1, h, s, block.ffn_norm, cu, labels)
            h, s = gr_write(h, s, block.ffn(a), w, fused=self.fused)
        # Keep both last writes live. Drop registers only for the read-only velocity mixer.
        a, _ = read(
            SITES - 1,
            h.index_select(0, ix),
            s.index_select(0, ix),
            st.norm,
            b["cu"],
            labels.index_select(0, ix),
        )
        return self.velocity_head(a).float().view(-1, 3, 3)
