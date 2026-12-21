"""Extract final layer-9 Random Top-K CSR features from a loaded MLM."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix

if __package__:
    from .random_topk_control import RandomTopK, combine_rows, require
else:
    from random_topk_control import RandomTopK, combine_rows, require

LAYER, WIDTH = 9, 768
BOS, EOS = 26, 27
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class PaddedBackbone:
    def __init__(self, model, max_length=512):
        require(max_length <= model.max_context, "Feature length exceeds teacher context")
        self.model = model
        angles = torch.arange(max_length, dtype=torch.float32, device=model.inv_freq.device)[:, None] * model.inv_freq[None]
        angles = torch.cat((angles, angles), dim=-1)
        self.cos = angles.cos()[None, :, None, :]
        self.sin = angles.sin()[None, :, None, :]
        self.positions = torch.arange(max_length)

class TokenBackbone(PaddedBackbone):
    """The existing layer-9 path, retaining non-EOS token states."""

    def to(self, device):
        self.model.to(device)
        self.cos = self.cos.to(device)
        self.sin = self.sin.to(device)
        self.positions = self.positions.to(device)

    def __call__(self, tokens, *, skip_first=0, skip_last=1):
        batch, length = len(tokens), max(map(len, tokens))
        ids = torch.zeros((batch, length), dtype=torch.long)
        lengths = torch.tensor([len(row) for row in tokens])
        for index, row in enumerate(tokens):
            ids[index, :len(row)] = torch.as_tensor(row)
        device = self.positions.device
        ids, device_lengths = ids.to(device), lengths.to(device)
        positions = self.positions[:length]
        valid_keys = (positions[None, :] < device_lengths[:, None])[:, None, None, :]
        chemical = (positions[None, :] >= skip_first) & (positions[None, :] < (device_lengths - skip_last)[:, None])
        cos, sin = self.cos[:, :length], self.sin[:, :length]
        hidden = self.model.embed(ids)
        for block in self.model.blocks[:LAYER]:
            state = block.attn_norm(hidden)
            attention = block.attn
            q = attention.q_norm(attention.q_proj(state).view(batch, length, attention.q_heads, attention.head_dim))
            k = attention.k_norm(attention.k_proj(state).view(batch, length, attention.kv_heads, attention.head_dim))
            v = attention.v_proj(state).view(batch, length, attention.kv_heads, attention.head_dim)
            q = (q.float() * cos + rotate_half(q.float()) * sin).to(v.dtype).transpose(1, 2)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(v.dtype).transpose(1, 2)
            v = v.transpose(1, 2)
            repeats = attention.q_heads // attention.kv_heads
            if repeats != 1:
                k = k.repeat_interleave(repeats, dim=1)
                v = v.repeat_interleave(repeats, dim=1)
            value = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_keys, dropout_p=0.0)
            gated = value.transpose(1, 2) * attention.output_gate(state).sigmoid().unsqueeze(-1)
            hidden = hidden + attention.o_proj(gated.reshape(batch, length, WIDTH))
            hidden = hidden + block.ffn(block.ffn_norm(hidden))
        owners = torch.repeat_interleave(torch.arange(batch), lengths - skip_first - skip_last)
        return hidden[chemical], owners


def pack_pieces(sequences, limit, budget, batch_size, *, padded=True):
    pieces = []
    for row, seq in enumerate(sequences):
        residues = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).astype(np.int64) - 65
        require(len(residues) and residues.min() >= 0 and residues.max() < BOS, "Invalid protein sequence")
        for start in range(0, len(residues), limit):
            cut = residues[start:start + limit]
            pieces.append((row, [BOS, *cut.tolist(), EOS]))
    pieces.sort(key=lambda item: len(item[1]))
    batch = []
    used = 0
    for row, piece in pieces:
        cost = (len(batch) + 1) * len(piece) if padded else used + len(piece)
        if batch and (len(batch) >= batch_size or cost > budget):
            yield batch
            batch = []
            used = 0
        batch.append((row, piece))
        used += len(piece)
    if batch:
        yield batch


def packed_residuals(model, tokens):
    """Run the same packed layer-nine path as the original protein extraction."""
    import torch

    device = model.embed.weight.device
    lengths = np.fromiter(map(len, tokens), dtype=np.int32, count=len(tokens))
    offsets = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    ids = torch.as_tensor(np.concatenate(tokens), device=device, dtype=torch.long)
    positions = np.arange(offsets[-1]) - np.repeat(offsets[:-1], lengths)
    positions = torch.as_tensor(positions, device=device, dtype=torch.float32)
    cu = torch.as_tensor(offsets, device=device, dtype=torch.int32)
    owners = torch.as_tensor(np.repeat(np.arange(len(tokens)), lengths - 2), device=device)
    angles = positions[:, None] * model.inv_freq.float()[None, :]
    angles = torch.cat((angles, angles), -1)
    cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
    hidden = model.embed(ids)
    max_length = int(lengths.max())
    for block in model.blocks[:LAYER]:
        hidden = block(hidden, cos, sin, cu, max_length)
    return hidden[ids < BOS], owners



@torch.inference_mode()
def extract(model, domain, rows, *, assets=ASSETS):
    """Process one batch of canonical SMILES or uppercase protein sequences on CUDA."""
    rows = list(rows)
    if domain not in ("smiles", "protein") or not rows:
        raise ValueError("Choose smiles or protein and supply a nonempty batch.")
    if model.embed.num_embeddings != (320 if domain == "smiles" else 64):
        raise ValueError("The selected encoder does not match the input domain.")
    device = model.embed.weight.device
    if device.type != "cuda" or model.training:
        raise ValueError("Pass a frozen encoder in evaluation mode on CUDA.")
    stats = Path(assets) / "random_topk" / domain / "stats.npz"
    projector = RandomTopK(stats, device=device)
    if domain == "smiles":
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(Path(assets) / "chemfm_mlm_tokenizer/tokenizer.json"))
        token_rows = tokenizer.encode_batch(rows, add_special_tokens=False)
        for text, row in zip(rows, token_rows, strict=True):
            require(row.ids and "".join(row.tokens) == text and max(row.ids) < 265
                    and len(row.ids) < 512, "Invalid SMILES tokenization or length")
        backbone = TokenBackbone(model)
        backbone.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, owners = backbone([row.ids + [265] for row in token_rows])
            ptr, ids, values = projector(hidden, owners, len(rows))
    else:
        sparse_rows = [None] * len(rows)
        batches = pack_pieces(rows, model.max_context - 2, 32768, 256, padded=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in batches:
                hidden, owners = packed_residuals(model, [x[1] for x in batch])
                ptr, ids, values = projector(hidden, owners, len(batch))
                for i, (index, _) in enumerate(batch):
                    part = slice(ptr[i], ptr[i+1])
                    current = (ids[part].copy(), values[part].copy())
                    if sparse_rows[index] is not None:
                        previous = sparse_rows[index]
                        all_ids = np.concatenate((previous[0], current[0]))
                        all_values = np.concatenate((previous[1], current[1]))
                        unique, inv = np.unique(all_ids, return_inverse=True)
                        maximum = np.zeros(len(unique), dtype=np.float32)
                        np.maximum.at(maximum, inv, all_values)
                        current = (unique, maximum)
                    sparse_rows[index] = current
        ptr, ids, values = combine_rows(sparse_rows)
    return csr_matrix((values, ids.astype(np.int32), ptr), shape=(len(rows), 32768))
