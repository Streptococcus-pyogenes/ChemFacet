"""Layer-nine Random Top-K projection for the language encoders and shared input statistics."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

WIDTH = 32768
HIDDEN = 768
TOP_K = 64
SEED = 20261210


def require(condition, message):
    if not condition:
        raise ValueError(message)


def data_statistics(path):
    """No learned centering, encoder, or decoder can be supplied in this archive."""
    with np.load(path, allow_pickle=False) as arrays:
        require(sorted(arrays.files) == ["input_mean", "input_scale"], "Expected only data statistics")
        mean = torch.from_numpy(arrays["input_mean"]).float()
        scale = torch.from_numpy(arrays["input_scale"]).float()
    require(mean.shape == (768,) and scale.numel() == 1, "Invalid normalization shape")
    require(torch.isfinite(mean).all() and torch.isfinite(scale).all() and scale.item() > 0,
            "Invalid data statistics")
    return mean, scale.reshape(()), torch.zeros_like(mean)


class RandomTopK:
    def __init__(self, stats, project_tokens=2048, device="cuda"):
        precision = "bf16"
        if project_tokens < 1:
            raise ValueError("Choose a supported precision and a positive projection block")
        self.seed = SEED
        self.project_tokens = int(project_tokens)
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Random Top-K supports CPU and CUDA")
        self.mean, self.scale, self.pre_bias = (
            value.to(self.device) for value in data_statistics(Path(stats).resolve())
        )
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        random_weight = torch.randn((WIDTH, HIDDEN), generator=generator, dtype=torch.float32)
        self.weight = F.normalize(random_weight, dim=1).to(device=self.device, dtype=self.dtype).contiguous()
        self.metadata = {
            "seed": self.seed,
            "device": self.device.type,
            "hidden": HIDDEN,
            "width": WIDTH,
            "k": TOP_K,
            "precision": precision,
            "input_transform": "BF16 residual boundary, then FP32 input mean and scale, zero bias",
            "directions": "fixed independent isotropic unit Gaussian rows",
            "encoder_bias": "zero",
            "pooling": "per-token ReLU TopK, then per-example feature maximum",
        }

    @torch.inference_mode()
    def __call__(self, hidden, owners, molecule_count):
        if hidden.device != self.weight.device or hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
            raise ValueError("Expected packed hidden states with 768 columns on the projector device")
        if self.device.type == "cuda":
            return self.project_cuda(hidden, owners, molecule_count)
        owners = np.asarray(owners, dtype=np.int64)
        if owners.shape != (len(hidden),) or molecule_count < 1:
            raise ValueError("Invalid token ownership")
        if len(owners) and (owners.min() < 0 or owners.max() >= molecule_count):
            raise ValueError("Token owner lies outside this batch")

        keys, activations = [], []
        with torch.autocast("cpu", enabled=False):
            for first in range(0, len(hidden), self.project_tokens):
                end = first + self.project_tokens
                values = hidden[first:end].bfloat16().float()
                normalized = (values - self.mean) / self.scale - self.pre_bias
                scores = F.linear(normalized.to(self.dtype), self.weight)
                top, indices = torch.topk(scores, TOP_K, dim=-1, sorted=False)
                top = top.float().numpy()
                if not np.isfinite(top).all():
                    raise ValueError("Non-finite random projection activation")
                positive = top > 0
                key = owners[first:end, None] * WIDTH + indices.numpy()
                keys.append(key[positive])
                activations.append(top[positive])
        if not keys or not any(len(x) for x in keys):
            return np.zeros(molecule_count + 1, np.int64), np.empty(0, np.uint16), np.empty(0, np.float32)

        flat_keys = np.concatenate(keys)
        flat_values = np.concatenate(activations)
        order = np.argsort(flat_keys, kind="stable")
        ordered_keys = flat_keys[order]
        first = np.r_[0, np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + 1]
        matched_keys = ordered_keys[first]
        pooled = np.maximum.reduceat(flat_values[order], first)
        counts = np.bincount(matched_keys // WIDTH, minlength=molecule_count)
        return np.r_[0, counts.cumsum(dtype=np.int64)], (matched_keys % WIDTH).astype(np.uint16), pooled

    def project_cuda(self, hidden, owners, molecule_count):
        owners = torch.as_tensor(owners, device=hidden.device, dtype=torch.int64)
        if owners.shape != (len(hidden),) or molecule_count < 1:
            raise ValueError("Invalid token ownership")
        pooled = torch.zeros(molecule_count * WIDTH, device=hidden.device, dtype=torch.float32)
        with torch.autocast("cuda", enabled=False):
            for first in range(0, len(hidden), self.project_tokens):
                end = first + self.project_tokens
                values = hidden[first:end].bfloat16().float()
                normalized = (values - self.mean) / self.scale - self.pre_bias
                scores = F.linear(normalized.to(self.dtype), self.weight)
                top, indices = torch.topk(scores, TOP_K, dim=-1, sorted=False)
                keys = owners[first:end, None] * WIDTH + indices
                pooled.scatter_reduce_(0, keys.flatten(), top.float().flatten(), reduce="amax", include_self=True)
                del scores
        keys = torch.nonzero(pooled, as_tuple=True)[0]
        rows = torch.div(keys, WIDTH, rounding_mode="floor")
        counts = torch.bincount(rows, minlength=molecule_count).cpu().numpy()
        indices = (keys % WIDTH).to(torch.int16).cpu().numpy().view(np.uint16)
        return np.r_[0, counts.cumsum(dtype=np.int64)], indices, pooled[keys].cpu().numpy()


def combine_rows(rows):
    counts = np.fromiter((len(indices) for indices, _ in rows), dtype=np.int64, count=len(rows))
    indptr = np.r_[0, counts.cumsum(dtype=np.int64)]
    if not rows:
        return indptr, np.empty(0, np.uint16), np.empty(0, np.float32)
    return (indptr, np.concatenate([indices for indices, _ in rows]).astype(np.uint16, copy=False),
            np.concatenate([data for _, data in rows]).astype(np.float32, copy=False))
