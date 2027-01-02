"""Isolated Fold loss candidates. Requires the unmodified fold_loss module.

prepare() accepts batches from the existing loader. Annotation with plan_matches()
during CPU prefetch is optional. Both loss(..., boxes=False) and
loss(..., match=False) select the corresponding baseline paths.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from fold_loss import (
    LDDT_CUTOFF, NOISE_STD, TILE, _align, _dense, _permutation, _sum,
    _match as _original_match, _Smooth as _OriginalSmooth, prepare as _original_prepare,
)

COLS = 64
assert TILE == 16


@triton.jit
def _box_table(X, Mask, Blocks, Boxes, N: tl.constexpr):
    # Each table entry uses the id of the first row block at this column.
    # Alignment restarts at each complex, including on partial tiles.
    pid = tl.program_id(0)
    start = tl.load(Blocks + 3 * pid)
    col = tl.load(Blocks + 3 * pid + 2)
    if (col - start) % N == 0:
        stop = tl.load(Blocks + 3 * pid + 1)
        j = col + tl.arange(0, N)
        valid = tl.load(Mask + j, j < stop, 0).to(tl.int1)
        for d in tl.static_range(3):
            a = tl.load(X + 3 * j + d, valid, 0.0)
            lo = tl.min(tl.where(valid, a, float("inf")), axis=0)
            hi = tl.max(tl.where(valid, a, -float("inf")), axis=0)
            tl.store(Boxes + 6 * pid + 2 * d, lo)
            tl.store(Boxes + 6 * pid + 2 * d + 1, hi)


@triton.jit
def _gap(lo, hi, bounds):
    return tl.maximum(0.0, tl.maximum(lo - tl.load(bounds + 1), tl.load(bounds) - hi))


@triton.jit
def _pair_scores(
    P, X, Mask, Blocks, Boxes, Scores, Grad, M: tl.constexpr, N: tl.constexpr,
    Cut: tl.constexpr, Derivative: tl.constexpr,
):
    pid = tl.program_id(0)
    start = tl.load(Blocks + 3 * pid)
    stop = tl.load(Blocks + 3 * pid + 1)
    row = tl.load(Blocks + 3 * pid + 2)
    head = pid - (row - start) // M
    i = row + tl.arange(0, M)
    valid_i = tl.load(Mask + i, i < stop, 0).to(tl.int1)
    x = tl.load(X + 3 * i, valid_i, 0.0).to(tl.float32)
    y = tl.load(X + 3 * i + 1, valid_i, 0.0).to(tl.float32)
    z = tl.load(X + 3 * i + 2, valid_i, 0.0).to(tl.float32)
    u = tl.load(P + 3 * i, valid_i, 0.0).to(tl.float32)
    v = tl.load(P + 3 * i + 1, valid_i, 0.0).to(tl.float32)
    w = tl.load(P + 3 * i + 2, valid_i, 0.0).to(tl.float32)
    xl = tl.min(tl.where(valid_i, x, float("inf")), 0)
    xh = tl.max(tl.where(valid_i, x, -float("inf")), 0)
    yl = tl.min(tl.where(valid_i, y, float("inf")), 0)
    yh = tl.max(tl.where(valid_i, y, -float("inf")), 0)
    zl = tl.min(tl.where(valid_i, z, float("inf")), 0)
    zh = tl.max(tl.where(valid_i, z, -float("inf")), 0)
    gx = tl.full((M,), 0.0, tl.float32)
    gy = tl.full((M,), 0.0, tl.float32)
    gz = tl.full((M,), 0.0, tl.float32)
    score = tl.full((M,), 0.0, tl.float32)
    count = tl.full((M,), 0, tl.int32)
    for b in tl.range(start, stop, N):
        box = Boxes + 6 * (head + (b - start) // M)
        ax = _gap(xl, xh, box)
        ay = _gap(yl, yh, box + 2)
        az = _gap(zl, zh, box + 4)
        # Conservative lower bound only. Exact 15 A test below remains unchanged.
        if ax * ax + ay * ay + az * az <= (Cut + 0.01) * (Cut + 0.01):
            j = b + tl.arange(0, N)
            valid_j = tl.load(Mask + j, j < stop, 0).to(tl.int1)
            a = tl.load(X + 3 * j, valid_j, 0.0).to(tl.float32)
            c = tl.load(X + 3 * j + 1, valid_j, 0.0).to(tl.float32)
            e = tl.load(X + 3 * j + 2, valid_j, 0.0).to(tl.float32)
            dx = x[:, None] - a[None, :]
            dy = y[:, None] - c[None, :]
            dz = z[:, None] - e[None, :]
            r2 = dx * dx + dy * dy + dz * dz
            ok = valid_i[:, None] & valid_j[None, :] & (i[:, None] != j[None, :]) & (r2 < Cut * Cut)
            count += tl.sum(ok.to(tl.int32), axis=1)
            du = u[:, None] - tl.load(P + 3 * j, valid_j, 0.0)[None, :]
            dv = v[:, None] - tl.load(P + 3 * j + 1, valid_j, 0.0)[None, :]
            dw = w[:, None] - tl.load(P + 3 * j + 2, valid_j, 0.0)[None, :]
            dp = tl.sqrt(du * du + dv * dv + dw * dw)
            delta = dp - tl.sqrt(r2)
            err = tl.abs(delta)
            s0 = tl.sigmoid(0.5 - err)
            s1 = tl.sigmoid(1.0 - err)
            s2 = tl.sigmoid(2.0 - err)
            s4 = tl.sigmoid(4.0 - err)
            score += tl.sum(tl.where(ok, (s0 + s1 + s2 + s4) * 0.25, 0.0), axis=1)
            if Derivative:
                # Both directed entries appear in the loss. The column gradient
                # equals the row gradient by symmetry, giving a factor of two.
                deriv = s0 * (1.0 - s0) + s1 * (1.0 - s1) + s2 * (1.0 - s2) + s4 * (1.0 - s4)
                sign = tl.where(delta > 0.0, 1.0, tl.where(delta < 0.0, -1.0, 0.0))
                f = tl.where(ok & (dp > 0.0), (0.5 * sign * deriv) / tl.where(dp > 0.0, dp, 1.0), 0.0)
                gx += tl.sum(f * du, axis=1)
                gy += tl.sum(f * dv, axis=1)
                gz += tl.sum(f * dw, axis=1)
    if Derivative:
        tl.store(Grad + 3 * i, gx, i < stop)
        tl.store(Grad + 3 * i + 1, gy, i < stop)
        tl.store(Grad + 3 * i + 2, gz, i < stop)
    tl.store(Scores + 2 * i, score, i < stop)
    tl.store(Scores + 2 * i + 1, count, i < stop)


class _Smooth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target, mask, blocks, offsets, rid, need_grad):
        pred, target, mask = pred.contiguous(), target.contiguous(), mask.contiguous()
        grad = torch.empty_like(pred) if need_grad else None
        scores = pred.new_empty((len(pred), 2))
        boxes = target.new_empty((len(blocks), 6))
        with torch.cuda.device(pred.device):
            _box_table[(len(blocks),)](target, mask, blocks, boxes, COLS, num_warps=1)
            _pair_scores[(len(blocks),)](
                pred, target, mask, blocks, boxes, scores, grad,
                TILE, COLS, LDDT_CUTOFF, need_grad, num_warps=1,
            )
        totals = _sum(scores, offsets)
        denom = totals[:, 1].clamp_min(1.0)
        if need_grad:
            # One scale per residue, avoiding a 3x duplicate index array.
            scale = (denom * len(denom)).reciprocal().index_select(0, rid)
            grad.view(-1, 3, 3).mul_(scale[:, None, None])
            ctx.save_for_backward(grad)
        return ((totals[:, 1] - totals[:, 0]) / denom).mean()

    @staticmethod
    def backward(ctx, scalar):
        (grad,) = ctx.saved_tensors
        return grad * scalar, None, None, None, None, None, None


def plan_matches(batch):
    """Immutable sequence-derived metadata only. No decisions depend on predicted coordinates."""
    multi = [k for k, cs in enumerate(batch["chains"]) if len(cs) > 1]
    if not multi:
        return None
    seq = batch.get("seq_cpu")
    if seq is None:
        seq = batch["seq"]
        if isinstance(seq, torch.Tensor):
            seq = seq.cpu().numpy()
    seq = np.asarray(seq).reshape(-1)
    starts = np.cumsum([0] + list(batch["lengths"]))
    affected = []
    for k in multi:
        lengths = batch["chains"][k]
        pos = int(starts[k])
        groups = {}
        for j, n in enumerate(lengths):
            groups.setdefault(seq[pos : pos + n].tobytes(), []).append(j)
            pos += n
        if pos != starts[k + 1]:
            raise ValueError("bad packed chain lengths")
        groups = [g for g in groups.values() if len(g) > 1]
        if groups:
            affected.append((k, lengths, groups))
    if not affected:
        return None
    rows = np.concatenate([np.arange(starts[k], starts[k + 1], dtype=np.int64) for k, _, _ in affected])
    return rows, [(int(starts[k]), int(starts[k + 1]), lens, groups) for k, lens, groups in affected]


def _device_matches(batch):
    plan = batch["match_plan"] if "match_plan" in batch else plan_matches(batch)
    if plan is None:
        return None
    rows, affected = plan
    return torch.as_tensor(rows).to(batch["coords"].device, non_blocking=True), affected


@torch.no_grad()
def prepare(batch, *, match=True):
    # Retain original preparation, including generator consumption and gradients.
    prep = _original_prepare(batch)
    if match:
        prep["match_plan"] = _device_matches(batch)
    return prep


@torch.no_grad()
def _match(y, p, m, plan):
    if plan is None:
        return y, m
    rows, affected = plan
    # No other complexes enter the [residues,3,7] scratch tensor or host transfer.
    subset = torch.cat((
        y.index_select(0, rows), p.index_select(0, rows),
        m.index_select(0, rows)[..., None].to(y.dtype),
    ), dim=2).cpu().numpy()
    first = 0
    order = None
    for start, end, lens, groups in affected:
        stop = first + end - start
        idx = _permutation(subset[first:stop], lens, groups)
        if idx is not None and not np.array_equal(idx, np.arange(end - start)):
            if order is None:
                order = np.arange(len(y), dtype=np.int64)
            order[start:end] = idx + start
        first = stop
    if order is None:
        return y, m
    idx = torch.from_numpy(order).to(y.device)
    return y.index_select(0, idx), m & m.index_select(0, idx)


def loss(v, prep, batch, *, boxes=True, match=True):
    """Return FP32 (velocity MSE normalized by 16**2, smooth lDDT loss)."""
    with torch.autocast(device_type=v.device.type, enabled=False):
        v = v.float()
        cu = prep["cu"]
        rid = prep["rid"]
        x1 = prep["xt"] + (1 - prep["ti"]) * v
        args = prep["y"], x1.detach(), batch["mask"].bool()
        if match:
            plan = prep["match_plan"] if "match_plan" in prep else _device_matches(batch)
            y, mask = _match(*args, plan)
        else:
            y, mask = _original_match(*args, batch)
        aligned = _align(y, x1.detach(), mask, cu, rid)
        target = aligned - prep["eps"]
        err = ((v - target) / NOISE_STD).masked_fill(~mask[..., None], 0.0)
        denom = _sum(mask.sum(1, dtype=torch.float32), cu).clamp_min(1.0) * 3
        fm = (_sum(err.square().sum((1, 2)), cu) / denom).mean()
        # Rigid alignment cannot change pair distances. Work in original Å.
        packed = (x1.reshape(-1, 3), y.reshape(-1, 3), mask.reshape(-1))
        if boxes and v.is_cuda:
            need_grad = torch.is_grad_enabled() and x1.requires_grad
            lddt = _Smooth.apply(*packed, prep["blocks"], cu * 3, rid, need_grad)
        elif v.is_cuda:
            lddt = _OriginalSmooth.apply(*packed, prep["blocks"], cu * 3, rid.repeat_interleave(3))
        else:
            lddt = _dense(*packed, batch["lengths"])
        return fm, lddt
