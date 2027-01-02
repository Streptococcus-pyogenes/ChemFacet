"""One right-handed, sign-resolved PCA frame per complex, from the current state only."""
import torch

FRAME = 'xt_pca_so3_v1'


def _landmark(x, projector, residue_ids, atom_offsets):
    # Project each atom into the selected eigenspace. First near-maximum breaks
    # ties using residue/slot order, which is unchanged by a rigid rotation.
    projected = (x @ projector.index_select(0, residue_ids)).reshape(-1, 3)
    power = projected.square().sum(-1)
    maxima = torch.segment_reduce(power, 'max', offsets=atom_offsets)
    threshold = (maxima * (1. - 2.e-6)).index_select(0, residue_ids)[:, None]
    keep = (power.view(-1, 3) >= threshold).flatten()
    order = torch.arange(power.numel(), device=x.device, dtype=torch.float64)
    first = torch.segment_reduce(order.masked_fill(~keep, float('inf')), 'min', offsets=atom_offsets)
    chosen = projected.index_select(0, first.to(torch.long))
    return chosen, maxima


def _unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1.e-30)


@torch.no_grad()
def principal_axes(xt, cu, residue_ids):
    """Return centers [B,3] and proper rotation matrices [B,3,3] for row vectors.

    All three current slots participate. Target masks, register slots, chain
    boundaries and clean structures are deliberately absent from this interface.
    """
    with torch.autocast(device_type=xt.device.type, enabled=False):
        x = xt.double()
        counts = (cu[1:] - cu[:-1]).double() * 3
        center = torch.segment_reduce(x.sum(1), 'sum', offsets=cu) / counts[:, None]
        x = x - center.index_select(0, residue_ids)[:, None]
        cov = torch.segment_reduce(x.mT @ x, 'sum', offsets=cu) / counts[:, None, None]
        eigenvalues, V = torch.linalg.eigh(cov)
        # Eigenvalues ascend. Merge nearly tied axes, so LAPACK's arbitrary
        # choices in a degenerate eigenspace cannot decide the frame.
        scale = eigenvalues[:, 2].clamp_min(1.e-30)
        close = eigenvalues.diff(dim=1) <= 1.e-6 * scale[:, None]
        eye = torch.eye(3, dtype=x.dtype, device=x.device)[None]
        top = V[:, :, 2:3] @ V[:, :, 2:3].mT
        plane = eye - V[:, :, :1] @ V[:, :, :1].mT
        span = torch.where(close[:, 0, None, None], eye, plane)
        top = torch.where(close[:, 1, None, None], span, top)
        offsets = cu * 3
        a, power = _landmark(x, top, residue_ids, offsets)
        a = _unit(torch.where((power > 1.e-28)[:, None], a, eye[:, 0]))
        b, transverse = _landmark(x, span - a[:, :, None]*a[:, None, :], residue_ids, offsets)
        # A line has no unique roll angle; use a safe orthogonal completion.
        helper = eye[0].index_select(0, a.abs().argmin(1))
        b = torch.where((transverse > scale * 1.e-12)[:, None], b, helper)
        c = _unit(torch.linalg.cross(a, b))
        b = torch.linalg.cross(c, a)
        return center.float(), torch.stack((a, b, c), dim=-1).float()


def rotate(v, basis, residue_ids):
    """Full-precision row-vector rotation, preserving the velocity gradient."""
    with torch.autocast(device_type=v.device.type, enabled=False):
        q = basis.index_select(0, residue_ids)
        v = v.float()
        return (v[..., 0:1] * q[:, 0:1, :] + v[..., 1:2] * q[:, 1:2, :]
                + v[..., 2:3] * q[:, 2:3, :])


def final_pose(x, cu, residue_ids):
    center, Q = principal_axes(x, cu, residue_ids)
    return rotate(x - center.index_select(0, residue_ids)[:, None], Q, residue_ids)
