"""Backbone flow training in Å. All reductions weight complexes equally."""

import itertools
import math
import numpy as np
import torch
import triton
import triton.language as tl

NOISE_STD = 16.0
LDDT_CUTOFF = 15.0
TILE = 16


@triton.jit
def _pair_scores(
    P, X, Mask, Blocks, Score, Count, Grad, M: tl.constexpr, N: tl.constexpr, Cut: tl.constexpr
):
    # One program owns M atom rows. Never materialize all pair distances.
    pid = tl.program_id(0)
    start = tl.load(Blocks + 3 * pid)
    stop = tl.load(Blocks + 3 * pid + 1)
    i = tl.load(Blocks + 3 * pid + 2) + tl.arange(0, M)
    valid_i = tl.load(Mask + i, i < stop, 0).to(tl.int1)
    x = tl.load(X + 3 * i, valid_i, 0.0).to(tl.float32)
    y = tl.load(X + 3 * i + 1, valid_i, 0.0).to(tl.float32)
    z = tl.load(X + 3 * i + 2, valid_i, 0.0).to(tl.float32)
    u = tl.load(P + 3 * i, valid_i, 0.0).to(tl.float32)
    v = tl.load(P + 3 * i + 1, valid_i, 0.0).to(tl.float32)
    w = tl.load(P + 3 * i + 2, valid_i, 0.0).to(tl.float32)
    gx = tl.full((M,), 0.0, tl.float32)
    gy = tl.full((M,), 0.0, tl.float32)
    gz = tl.full((M,), 0.0, tl.float32)
    score = tl.full((M,), 0.0, tl.float32)
    count = tl.full((M,), 0, tl.int32)
    for b in tl.range(start, stop, N):
        j = b + tl.arange(0, N)
        valid_j = tl.load(Mask + j, j < stop, 0).to(tl.int1)
        a = tl.load(X + 3 * j, valid_j, 0.0).to(tl.float32)
        c = tl.load(X + 3 * j + 1, valid_j, 0.0).to(tl.float32)
        e = tl.load(X + 3 * j + 2, valid_j, 0.0).to(tl.float32)
        # Cheap conservative box test avoids most distant blocks on large inputs.
        near = (tl.min(a, 0) <= tl.max(x, 0) + Cut) & (tl.min(x, 0) <= tl.max(a, 0) + Cut)
        near &= (tl.min(c, 0) <= tl.max(y, 0) + Cut) & (tl.min(y, 0) <= tl.max(c, 0) + Cut)
        near &= (tl.min(e, 0) <= tl.max(z, 0) + Cut) & (tl.min(z, 0) <= tl.max(e, 0) + Cut)
        if near:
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
            # Both directed entries appear in the loss. The column gradient
            # equals the row gradient by symmetry, giving a factor of two.
            deriv = s0 * (1.0 - s0) + s1 * (1.0 - s1) + s2 * (1.0 - s2) + s4 * (1.0 - s4)
            sign = tl.where(delta > 0.0, 1.0, tl.where(delta < 0.0, -1.0, 0.0))
            f = tl.where(ok & (dp > 0.0), (0.5 * sign * deriv) / tl.where(dp > 0.0, dp, 1.0), 0.0)
            gx += tl.sum(f * du, axis=1)
            gy += tl.sum(f * dv, axis=1)
            gz += tl.sum(f * dw, axis=1)
    tl.store(Grad + 3 * i, gx, i < stop)
    tl.store(Grad + 3 * i + 1, gy, i < stop)
    tl.store(Grad + 3 * i + 2, gz, i < stop)
    tl.store(Score + i, score, i < stop)
    tl.store(Count + i, count, i < stop)


def _row_blocks(lengths, device):
    n = 3 * np.asarray(lengths, dtype=np.int32)
    stops = n.cumsum(dtype=np.int32)
    rows = (n + TILE - 1) // TILE
    starts = np.repeat(stops - n, rows)
    local = np.arange(len(starts), dtype=np.int32) - np.repeat(rows.cumsum(dtype=np.int32) - rows, rows)
    table = np.column_stack((starts, np.repeat(stops, rows), starts + local * TILE))
    return torch.from_numpy(table).to(device, non_blocking=True)


def _sum(vals, offsets):
    return torch.segment_reduce(vals, "sum", offsets=offsets)


class _Smooth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target, mask, blocks, offsets, ids):
        n = len(pred)
        grad = torch.empty((n, 3), device=pred.device, dtype=torch.float32)
        score = grad.new_empty(n)
        count = grad.new_empty(n)
        with torch.cuda.device(pred.device):
            _pair_scores[(len(blocks),)](
                pred.contiguous(),
                target.contiguous(),
                mask.contiguous(),
                blocks,
                score,
                count,
                grad,
                TILE,
                64,
                LDDT_CUTOFF,
                num_warps=1,
            )
        totals = _sum(torch.stack((score, count), -1), offsets)
        denom = totals[:, 1].clamp_min(1.0)
        # A structure with no available pairs contributes a graph-connected zero.
        per = (totals[:, 1] - totals[:, 0]) / denom
        grad.mul_((denom * len(denom)).index_select(0, ids).reciprocal()[:, None])
        ctx.save_for_backward(grad)
        return per.mean()

    @staticmethod
    def backward(ctx, scalar):
        (grad,) = ctx.saved_tensors
        return grad * scalar, None, None, None, None, None


def _dense(pred, target, mask, lengths):
    # CPU reference and small-shape correctness oracle.
    terms = []
    off = 0
    for l in lengths:
        sl = slice(off, off + 3 * l)
        x, y, m = pred[sl], target[sl], mask[sl]
        r = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist")
        d = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
        valid = m[:, None] & m[None, :] & (r < LDDT_CUTOFF)
        valid.fill_diagonal_(False)
        err = (d - r).abs()
        s = sum(torch.sigmoid(c - err) for c in (0.5, 1.0, 2.0, 4.0)) * 0.25
        terms.append(((1 - s) * valid).sum() / valid.sum().clamp_min(1))
        off += 3 * l
    return torch.stack(terms).mean()


def _rotate(x, rot, rid):
    # Row-vector rotations. Pointwise products preserve FP32 with TF32 enabled.
    mat = rot.index_select(0, rid)
    return x[..., 0:1] * mat[:, 0:1, :] + x[..., 1:2] * mat[:, 1:2, :] + x[..., 2:3] * mat[:, 2:3, :]


@torch.no_grad()
def prepare(batch):
    """One t per complex, iid noise per XYZ. One common frame for all chains."""
    device = batch["coords"].device
    x = batch["coords"].float()
    m = batch["mask"].bool()
    cu = batch["cu"].int()
    b = len(batch["lengths"])
    rid = torch.repeat_interleave(
        torch.arange(b, device=device, dtype=torch.int32), cu.diff(), output_size=len(x)
    )
    y = x.masked_fill(~m[..., None], 0.0)
    count = _sum(m.sum(1, dtype=torch.float32), cu).clamp_min(1.0)
    center = _sum(y.sum(1), cu) / count[:, None]
    y = y - center.index_select(0, rid)[:, None, :]
    eps = torch.randn_like(y) * NOISE_STD
    # No observation at a missing atom. Leave its input at the noise prior,
    # without identifying the missing slot in any model feature.
    y = torch.where(m[..., None], y, eps)
    t = 0.98 * torch.sigmoid(0.8 + 1.7 * torch.randn(b, device=device)) + 0.02 * torch.rand(
        b, device=device
    )
    ti = t.index_select(0, rid)[:, None, None]
    return dict(
        xt=torch.lerp(eps, y, ti),
        t=t,
        ti=ti,
        y=y,
        eps=eps,
        rid=rid,
        cu=cu,
        blocks=_row_blocks(batch["lengths"], device) if x.is_cuda else None,
    )


@torch.no_grad()
def _align(y, p, m, cu, rid):
    """Kabsch-align target y to p without reflections, one rigid map per structure."""
    z = torch.cat([y, p], -1).masked_fill(~m[..., None], 0.0)
    count = _sum(m.sum(1, dtype=torch.float32), cu).clamp_min(1.0)
    cen = _sum(z.sum(1), cu) / count[:, None]
    a, b = (z - cen.index_select(0, rid)[:, None, :]).masked_fill(~m[..., None], 0.0).chunk(2, dim=-1)
    cov = _sum((a[..., None] * b[..., None, :]).sum(1), cu)
    # cuSOLVER cannot accept nonfinite inputs. Preserve nonfinite predictions
    # in the caller's residual for its nonfinite-loss guard.
    u, _, vh = torch.linalg.svd(
        torch.nan_to_num(cov / count[:, None, None], nan=0.0, posinf=0.0, neginf=0.0),
        full_matrices=False,
    )
    rot = (u[:, :, :, None] * vh[:, None, :, :]).sum(2)
    det = (torch.linalg.cross(rot[:, 0], rot[:, 1], dim=1) * rot[:, 2]).sum(-1)
    correction = (2 * (det < 0))[:, None, None] * u[:, :, 2:] * vh[:, 2:, :]
    return _rotate(a, rot - correction, rid) + cen.index_select(0, rid)[:, None, 3:]


def _assign(cost):
    """Minimum-cost square assignment via augmenting paths (NumPy only)."""
    n = len(cost)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int32)
    via = np.zeros(n + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j = 0
        used = np.zeros(n + 1, bool)
        best = np.full(n + 1, np.inf)
        while p[j]:
            used[j] = True
            r = p[j]
            delta = cost[r - 1] - u[r] - v[1:]
            update = (delta < best[1:]) & (~used[1:])
            best[1:][update] = delta[update]
            via[1:][update] = j
            k = np.argmin(np.where(used, np.inf, best))
            step = best[k]
            u[p[used]] += step
            v[used] -= step
            best[~used] -= step
            j = k
        while j:
            k = via[j]
            p[j] = p[k]
            j = k
    return np.argsort(p[1:])


def _fit_np(reference, pred):
    """Row rotation and translation for chain matching; detached."""
    r = reference.mean(axis=0)
    p = pred.mean(axis=0)
    u, _, vh = np.linalg.svd((reference - r).T @ (pred - p))
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1.0
    return u @ vh, p - r @ (u @ vh)


def _permutation(coords, lengths, groups):
    # coords [nres,3,7], packed as target xyz, predicted xyz, valid.
    # Enumerate small symmetry groups exactly, use geometric assignment for
    # larger assemblies. The returned map reorders whole chains only.
    y = np.ascontiguousarray(coords[:, :, :3], dtype=np.float64)
    p = np.ascontiguousarray(coords[:, :, 3:6], dtype=np.float64)
    m = coords[:, :, 6] > 0.0
    if not np.isfinite(p[m]).all() or not m.any():
        return None
    offsets = np.cumsum([0] + list(lengths))
    ids = np.arange(len(y))
    slices = [ids[a:b] for a, b in zip(offsets, offsets[1:])]
    pos = np.arange(len(lengths))
    best_cost = np.inf
    selected = None

    def evaluate(order):
        nonlocal best_cost, selected
        rows = np.concatenate([slices[k] for k in order])
        valid = m & m[rows]
        if valid.sum() < max(3, m.sum() * 0.75):
            return
        x = y[rows][valid]
        dest = p[valid]
        rotation, shift = _fit_np(x, dest)
        diff = (x @ rotation + shift) - dest
        cost = np.mean(diff * diff)
        if cost < best_cost - 1.0e-9:
            best_cost = cost
            selected = rows

    count = 1
    for group in groups:
        if len(group) > 4:
            count = 25
            break
        count *= math.factorial(len(group))
    if count <= 24:
        for combination in itertools.product(*(itertools.permutations(g) for g in groups)):
            order = pos.copy()
            for g, c in zip(groups, combination):
                order[g] = c
            evaluate(order)
    else:
        evaluate(pos)
        # Chain-centroid assignments seeded by unaligned, global and anchor fits.
        count = np.add.reduceat(m.sum(1), offsets[:-1]).clip(min=1)

        def centers(z):
            return (
                np.add.reduceat(np.where(m[..., None], z, 0.0).sum(1), offsets[:-1], axis=0)
                / count[:, None]
            )

        cy = centers(y)
        cp = centers(p)
        seeds = [(np.eye(3), np.zeros(3)), _fit_np(y[m], p[m])]
        anchor = min(range(len(lengths)), key=lambda k: (-count[k], k))
        options = next((g for g in groups if anchor in g), [anchor])
        for k in options[:8]:
            a = slices[anchor]
            b = slices[k]
            valid = m[a] & m[b]
            if valid.sum() >= 3:
                seeds.append(_fit_np(y[b][valid], p[a][valid]))
        visited = {pos.tobytes()}
        for rot, shift in seeds:
            src = cy @ rot + shift
            order = pos.copy()
            for g in groups:
                # Assorted very large homomers use bounded memory, one row
                # at a time, rather than allocating a dense assignment matrix.
                a = cp[g]
                b = src[g]
                if len(g) > 160:
                    remaining = np.ones(len(g), bool)
                    for j, r in enumerate(a):
                        dist = ((r - b) ** 2).sum(1)
                        nearest = np.argmin(np.where(remaining, dist, np.inf))
                        order[g[j]] = g[nearest]
                        remaining[nearest] = False
                else:
                    cost = ((a[:, None] - b[None, :]) ** 2).sum(-1)
                    order[g] = np.asarray(g)[_assign(cost)]
            key = order.tobytes()
            if key not in visited:
                visited.add(key)
                evaluate(order)
    return selected


@torch.no_grad()
def _match(y, p, m, batch):
    # Extract only structures that have indistinguishable copies. At most
    # one small device/host result transfer for all their detached matches.
    multi = [k for k, cs in enumerate(batch["chains"]) if len(cs) > 1]
    if not multi:
        return y, m
    seq = batch.get("seq_cpu")
    if seq is None:
        seq = batch["seq"].cpu().numpy()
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
        return y, m
    order = np.arange(len(y), dtype=np.int64)
    rows = np.concatenate([order[starts[k] : starts[k + 1]] for k, _, _ in affected])
    packed = torch.cat((y, p, m[..., None].to(y.dtype)), dim=2)
    subset = packed.index_select(0, torch.from_numpy(rows).to(y.device)).cpu().numpy()
    first = 0
    for k, lens, groups in affected:
        stop = first + int(starts[k + 1] - starts[k])
        idx = _permutation(subset[first:stop], lens, groups)
        if idx is not None:
            order[starts[k] : starts[k + 1]] = idx + starts[k]
        first = stop
    idx = torch.from_numpy(order).to(y.device)
    return y.index_select(0, idx), m & m.index_select(0, idx)


def loss(v, prep, batch):
    """Return FP32 (velocity MSE normalized by 16**2, smooth lDDT loss)."""
    with torch.autocast(device_type=v.device.type, enabled=False):
        v = v.float()
        cu = prep["cu"]
        rid = prep["rid"]
        x1 = prep["xt"] + (1 - prep["ti"]) * v
        y, mask = _match(prep["y"], x1.detach(), batch["mask"].bool(), batch)
        aligned = _align(y, x1.detach(), mask, cu, rid)
        target = aligned - prep["eps"]
        err = ((v - target) / NOISE_STD).masked_fill(~mask[..., None], 0.0)
        denom = _sum(mask.sum(1, dtype=torch.float32), cu).clamp_min(1.0) * 3
        fm = (_sum(err.square().sum((1, 2)), cu) / denom).mean()
        # Rigid alignment cannot change pair distances. Work in original Å.
        packed = (x1.reshape(-1, 3), y.reshape(-1, 3), mask.reshape(-1))
        if v.is_cuda:
            lddt = _Smooth.apply(*packed, prep["blocks"], cu * 3, rid.repeat_interleave(3))
        else:
            lddt = _dense(*packed, batch["lengths"])
        return fm, lddt
