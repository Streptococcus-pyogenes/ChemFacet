"""CPU extraction for the two frozen layer-9 Random Top-K feature spaces.

Match the reference's native BF16 projections and attention while leaving
the residual stream, rotary calculations and normalization in FP32.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
HIDDEN, HEAD_SIZE, HEADS, KV_HEADS = 768, 64, 12, 4
LAYER, WIDTH, TOP_K, SEED = 9, 32768, 64, 20261210
SMILES_EOS, PROTEIN_BOS, PROTEIN_EOS = 265, 26, 27
MAX_SMILES_TOKENS = 511
_BF = torch.bfloat16


def _verified_checkpoint(domain, directory):
    name = f"{domain}-mlm.safetensors"
    path = directory / name
    rows = json.loads((ROOT / "weights/manifest.json").read_text(encoding="utf-8"))
    matches = [row for row in rows if row["file"] == name]
    if len(matches) != 1 or path.stat().st_size != matches[0]["size"]:
        raise RuntimeError(f"Missing or incomplete encoder checkpoint: {name}")
    record = matches[0]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise RuntimeError(f"Encoder checksum mismatch: {name}")
    return path, record["configuration"]


@lru_cache(maxsize=1)
def _directions():
    # The two domains share the exact same random matrix, but not their statistics.
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    weight = torch.randn(WIDTH, HIDDEN, generator=generator, dtype=torch.float32)
    return F.normalize(weight, dim=1).to(_BF)


def _norm(x, weight):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)) * weight


def _rotary(x, norm, cos, sin):
    # Q/K have a second RMSNorm, applied separately to each 64-wide head.
    x = _norm(x, norm).to(_BF).float()
    a, b = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-b, a), dim=-1) * sin).to(_BF)


class _Block:
    """Read a trained block without importing the CUDA-only training stack."""

    def __init__(self, archive, index):
        def read(name):
            return archive.get_tensor(f"blocks.{index}.{name}.weight")

        def matrix(*names):
            # Fuse projections that share an input. Keep RMSNorm weights FP32.
            return torch.cat([read(name) for name in names]).to(_BF)

        self.attn_norm = read("attn_norm")
        self.q_norm = read("attn.q_norm")
        self.k_norm = read("attn.k_norm")
        self.qkvg = matrix("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.output_gate")
        self.out = matrix("attn.o_proj")
        self.ffn_norm = read("ffn_norm")
        self.gate_up = matrix("ffn.gate_proj", "ffn.up_proj")
        self.down = matrix("ffn.down_proj")

    def attention(self, hidden, cos, sin):
        length = len(hidden)
        state = _norm(hidden, self.attn_norm).to(_BF)
        packed = F.linear(state, self.qkvg)
        del state
        kv = KV_HEADS * HEAD_SIZE
        q, k, v, gate = packed.split((HIDDEN, kv, kv, HEADS), dim=1)
        q = _rotary(q.view(length, HEADS, HEAD_SIZE), self.q_norm, cos, sin)
        k = _rotary(k.view(length, KV_HEADS, HEAD_SIZE), self.k_norm, cos, sin)
        v = v.view(length, KV_HEADS, HEAD_SIZE)
        repeats = HEADS // KV_HEADS
        k = k.repeat_interleave(repeats, dim=1).transpose(0, 1).unsqueeze(0)
        v = v.repeat_interleave(repeats, dim=1).transpose(0, 1).unsqueeze(0)
        # Split queries only. Each token attends to the entire piece, including
        # its boundary tokens. This also bounds score storage on math backends.
        query_batch = min(1024, (32 * 1024**2) // (HEADS * length))
        for start in range(0, length, query_batch):
            rows = slice(start, start + query_batch)
            query = q[rows].transpose(0, 1).unsqueeze(0)
            value = F.scaled_dot_product_attention(query, k, v, dropout_p=0.0, is_causal=False)
            value = value.squeeze(0).transpose(0, 1)
            value = value * gate[rows].sigmoid().unsqueeze(-1)
            hidden[rows].add_(F.linear(value.reshape(-1, HIDDEN), self.out))

    def __call__(self, hidden, cos, sin):
        self.attention(hidden, cos, sin)
        for rows in hidden.split(1024):
            norm = _norm(rows, self.ffn_norm).to(_BF)
            gate, up = F.linear(norm, self.gate_up).chunk(2, dim=-1)
            rows.add_(F.linear(F.silu(gate) * up, self.down))


class Encoder:
    """One frozen CPU encoder. Inputs must already be canonicalized or cleaned."""

    @torch.inference_mode()
    def __init__(self, domain: str, weight_dir: Path):
        if domain not in ("smiles", "protein"):
            raise ValueError("Expected smiles or protein.")
        self.domain = domain
        try:
            checkpoint, config = _verified_checkpoint(domain, Path(weight_dir))
            self.max_context = config["max_context"]
            with safe_open(checkpoint, framework="pt", device="cpu") as archive:
                self.embed = archive.get_tensor("embed.weight")
                self.blocks = tuple(_Block(archive, i) for i in range(LAYER))
            stats = ASSETS / "random_topk" / domain / "stats.npz"
            with np.load(stats, allow_pickle=False) as data:
                self.mean = torch.from_numpy(data["input_mean"]).float()
                self.scale = torch.from_numpy(data["input_scale"]).float().reshape(())
            if self.mean.shape != (HIDDEN,) or not torch.isfinite(self.mean).all() or not (
                torch.isfinite(self.scale) and self.scale > 0
            ):
                raise ValueError("Invalid normalization statistics.")
            if domain == "smiles":
                self.tokenizer = Tokenizer.from_file(str(ASSETS / "chemfm_mlm_tokenizer/tokenizer.json"))
                self.max_chars = MAX_SMILES_TOKENS * max(map(len, self.tokenizer.get_vocab()))
        except (KeyError, OSError, ValueError) as exc:
            raise RuntimeError(f"Invalid or missing {domain} encoder assets: {exc}") from exc
        self.inv_freq = 1.0 / (config["rope_theta"] ** (torch.arange(0, HEAD_SIZE, 2).float() / HEAD_SIZE))
        self.directions = _directions()

    def _pieces(self, text):
        if not isinstance(text, str) or not text:
            raise ValueError("Enter a nonempty input.")
        if self.domain == "smiles":
            if len(text) > self.max_chars:
                raise ValueError("SMILES exceeds the 511-token limit.")
            try:
                row = self.tokenizer.encode(text, add_special_tokens=False)
            except Exception as exc:
                raise ValueError("The SMILES tokenizer cannot represent this input.") from exc
            ids = row.ids
            if not ids or "".join(row.tokens) != text or max(ids) >= SMILES_EOS:
                raise ValueError("The SMILES tokenizer cannot represent this input.")
            if len(ids) > MAX_SMILES_TOKENS:
                raise ValueError("SMILES exceeds the 511-token limit.")
            yield torch.tensor(ids + [SMILES_EOS], dtype=torch.long)
        else:
            if not re.fullmatch("[A-Z]+", text):
                raise ValueError("Use uppercase A-Z amino acid codes only.")
            limit = self.max_context - 2
            for start in range(0, len(text), limit):
                codes = np.frombuffer(text[start:start + limit].encode("ascii"), dtype=np.uint8)
                ids = np.empty(len(codes) + 2, dtype=np.int64)
                ids[0], ids[-1] = PROTEIN_BOS, PROTEIN_EOS
                ids[1:-1] = codes - ord("A")
                yield torch.from_numpy(ids)

    def _residuals(self, ids):
        angles = torch.arange(len(ids), dtype=torch.float32)[:, None] * self.inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
        hidden = F.embedding(ids, self.embed)
        for block in self.blocks:
            block(hidden, cos, sin)
        # Read the residual stream before the final norm. Exclude EOS from
        # both domains and BOS from proteins only.
        return hidden[1:-1] if self.domain == "protein" else hidden[:-1]

    @torch.inference_mode()
    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Return increasing feature IDs and positive float32 maxima for one row."""
        pooled = torch.zeros(WIDTH, dtype=torch.float32)
        for ids in self._pieces(text):
            # Pool over both tokens and pieces. Bound the full-width projection
            # to 256 rows at a time, even for proteins at the context limit.
            for block in self._residuals(ids).split(256):
                x = (block.to(_BF).float() - self.mean) / self.scale
                scores = F.linear(x.to(_BF), self.directions)
                values, indices = torch.topk(scores, TOP_K, dim=-1, sorted=False)
                pooled.scatter_reduce_(0, indices.flatten(), values.float().flatten(),
                                       reduce="amax", include_self=True)
                del scores
        if not torch.isfinite(pooled).all():
            raise RuntimeError("Non-finite encoder output.")
        active = pooled.nonzero(as_tuple=True)[0]
        return active.numpy(), pooled[active].numpy()
