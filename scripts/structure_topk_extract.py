"""Four-view layer-9 features for the ChemFacet protein structure heads."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .molecular_structure_model import REGISTER_COUNT, make_coordinate_inputs
    from .random_topk_control import HIDDEN, TOP_K, WIDTH, data_statistics
else:
    from molecular_structure_model import REGISTER_COUNT, make_coordinate_inputs
    from random_topk_control import HIDDEN, TOP_K, WIDTH, data_statistics


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DIRECTIONS = ROOT / "weights/downloads/structure-directions-bf16.npy"
PROJECTION_SHA256 = "ac1d2fde83d94d5bcd1f9fa6798124fc0b5d334899ebb52f8ad4454aae4f2f28"
SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
LAYER = 9


def _basis(centered):
    """Resolve repeated eigenvalues with ordered landmarks in each eigenspace."""
    covariance = centered.T @ centered / len(centered)
    eigenvalues, axes = np.linalg.eigh(covariance)
    axes = axes[:, ::-1].copy()
    tolerance = max(eigenvalues[-1], 1e-20) * 1e-10
    if np.min(np.diff(eigenvalues)) < tolerance:
        boundaries = np.flatnonzero(-np.diff(eigenvalues[::-1]) > tolerance) + 1
        for group in np.split(np.arange(3), boundaries):
            if len(group) == 1:
                continue
            projector = axes[:, group] @ axes[:, group].T
            for column in group:
                candidates = centered @ projector
                norms = np.linalg.norm(candidates, axis=1)
                if norms.max() <= 1e-9:
                    break
                # Break ties by the original residue/atom order.
                index = np.flatnonzero(norms >= norms.max() * (1 - 1e-10))[0]
                axis = candidates[index] / norms[index]
                axes[:, column] = axis
                projector -= np.outer(axis, axis)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return axes


def align(coords, atom_mask=None):
    """Align observed N, Cα, C coordinates in Å and retain all residue slots."""
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3):
        raise ValueError("Expected coordinates of shape (residues, 3, 3).")
    finite = np.isfinite(xyz).all(axis=-1)
    if atom_mask is not None and not np.isin(atom_mask, (0, 1)).all():
        raise ValueError("atom_mask must contain only 0 and 1.")
    present = finite if atom_mask is None else np.asarray(atom_mask, dtype=bool)
    if present.shape != xyz.shape[:2]:
        raise ValueError("Expected an atom mask of shape (residues, 3).")
    if not present.any() or (present & ~finite).any():
        raise ValueError("Provide at least one observed atom and finite observed coordinates.")
    points = xyz[present]
    points -= points.mean(axis=0)
    aligned = np.zeros_like(xyz, dtype=np.float32)
    aligned[present] = points @ _basis(points)
    return aligned, present


def _directions(path, device):
    # A seed alone does not guarantee identical draws across PyTorch builds.
    bits = np.load(path, allow_pickle=False)
    if (bits.shape != (WIDTH, HIDDEN) or bits.dtype != np.int16
            or hashlib.sha256(bits.tobytes()).hexdigest() != PROJECTION_SHA256):
        raise ValueError("Expected the released structure projection matrix.")
    return torch.from_numpy(bits).view(torch.bfloat16).to(device)


def _pool(hidden, weight, mean, scale):
    pooled = hidden.new_zeros(WIDTH, dtype=torch.float32)
    # Tile only the linear projection, after attending over the full structure.
    for block in hidden.split(2048):
        normalized = ((block.float() - mean) / scale).bfloat16()
        scores = F.linear(normalized, weight)
        values, indices = scores.topk(TOP_K, dim=1, sorted=False)
        pooled.scatter_reduce_(0, indices.flatten(), values.float().flatten(),
                               reduce="amax", include_self=True)
        del scores
    return pooled


@torch.inference_mode()
def extract(model, coords, atom_mask=None, *, assets=ASSETS, directions=DIRECTIONS):
    """Return a 65,536-element float32 tensor on the encoder device.

    Pass the released FP32 structure encoder in evaluation mode, a NumPy array
    shaped (residues, 3, 3) with N, Cα and C coordinates, and optionally a
    (residues, 3) presence mask. Without a mask, non-finite triplets are missing.
    Use an explicit mask for zero-filled missing atoms. Do not add registers.
    """
    if model.training or not hasattr(model, "register_tokens"):
        raise ValueError("Use the structure encoder in evaluation mode.")
    device = model.register_tokens.device
    if device.type not in ("cpu", "cuda") or model.register_tokens.dtype != torch.float32:
        raise ValueError("Load FP32 weights on CPU or CUDA. Extraction uses BF16 autocast.")
    xyz, mask = align(coords, atom_mask)
    length = len(xyz) + REGISTER_COUNT
    coords = torch.as_tensor(xyz, device=device)
    observed = torch.as_tensor(np.ascontiguousarray(mask), device=device)
    valid = observed.any(dim=1).nonzero().flatten()
    offsets = torch.tensor([0, length], device=device, dtype=torch.int32)
    registers = torch.arange(len(xyz), length, device=device)
    base, _, _ = make_coordinate_inputs(
        F.pad(coords, (0, 0, 0, 0, 0, REGISTER_COUNT)),
        F.pad(observed, (0, 0, 0, REGISTER_COUNT)),
        offsets, registers, registers[:0], None,
    )
    positions = torch.arange(length, device=device, dtype=torch.float32)
    angles = (positions[:, None] * model.inv_freq[None, :]).repeat(1, 2).unsqueeze(1)
    cos, sin = angles.cos(), angles.sin()
    stats = Path(assets) / "random_topk/structure/stats.npz"
    mean, scale, _ = data_statistics(stats)
    mean, scale = mean.to(device), scale.to(device)
    weight = _directions(directions, device)
    views = []
    for signs in base.new_tensor(SIGNS).repeat(1, 3):
        features = base.clone()
        features[:, :9] *= signs
        with torch.autocast(device.type, dtype=torch.bfloat16):
            hidden = model.input_proj(features)
            hidden.index_copy_(0, registers, model.register_tokens.to(hidden.dtype))
            for block in model.blocks[:LAYER]:
                hidden = block(hidden, cos, sin, offsets, length)
        views.append(_pool(hidden.index_select(0, valid), weight, mean, scale))
    values = torch.stack(views)
    average = values.mean(dim=0)
    std = (values - average).square().mean(dim=0).sqrt()
    # The training bank stored both statistics in BF16 before fitting in FP32.
    return torch.cat((average, std)).bfloat16().float()


def pair_features(left, right):
    """Build the symmetric 131,072-element input to a BioPlex pair head."""
    if left.shape != right.shape or left.shape != (2 * WIDTH,):
        raise ValueError("Expected two structure feature vectors of length 65,536.")
    left, right = left.float(), right.float()
    return torch.cat(((left - right).abs(), left * right))
