"""Create batches only from the audited full-length split, never from the cropped plan."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PLANS = Path(__file__).resolve().parents[1] / "plans"
CONTEXT, REGS = 32768, 8
LIMIT = CONTEXT - REGS

BASE = PLANS.parent
SEED = 20261226
WORLD, BUDGET = 4, 65536


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def pack(widths, ids, rng):
    sizes = widths[ids].astype("int64") + REGS
    assert sizes.min() > REGS and sizes.max() <= LIMIT + REGS
    cs = np.empty(len(sizes) + 1, "int64")
    cs[0] = 0
    np.cumsum(sizes, out=cs[1:])
    bounds = [0]
    while bounds[-1] < len(ids):
        bounds.append(cs.searchsorted(cs[bounds[-1]] + BUDGET, "right") - 1)
    while (len(bounds) - 1) % WORLD:
        i = np.argmax(np.diff(bounds[-10:]))
        i += max(0, len(bounds) - 10)
        assert bounds[i + 1] - bounds[i] > 1
        bounds.insert(i + 1, (bounds[i] + bounds[i + 1]) // 2)
    bounds = np.asarray(bounds, np.int64)
    physical = np.diff(cs[bounds])
    assert physical.max() <= BUDGET and physical.min() > 0
    # Match similar attention and pair workloads across ranks in a short locality window.
    work = np.add.reduceat(sizes * sizes, bounds[:-1])
    order = np.arange(len(work), dtype="int32")
    for k in range(0, len(order), 128):
        ix = order[k : k + 128]
        groups = ix[np.argsort(work[ix])].reshape(-1, WORLD)
        rng.shuffle(groups)
        for g in groups:
            rng.shuffle(g)
        ix[:] = groups.reshape(-1)
    assert np.array_equal(np.sort(order), np.arange(len(order)))
    return bounds, order, physical, work


def epoch_plan(ep, widths, starts, split, kinds):
    rng = np.random.default_rng(SEED + ep)
    tr = split == 1
    E = np.flatnonzero(tr & (kinds < 2)).astype("int32")
    P = np.flatnonzero(tr & (kinds == 2)).astype("int32")
    nt = int(widths[E].sum())
    target = round(nt / 9)

    # Shuffle shard order + examples within shards. Training sees every selected ESM row once.
    def permuted(ids):
        cut = np.searchsorted(ids, starts)
        segments = np.flatnonzero(np.diff(cut))
        out = np.empty_like(ids)
        pos = 0
        order = rng.permutation(segments)
        for a in order:
            v = ids[cut[a] : cut[a + 1]]
            stop = pos + len(v)
            out[pos:stop] = v
            for base in range(pos, stop, 1024):
                rng.shuffle(out[base : min(base + 1024, stop)])
            pos = stop
        assert pos == len(out)
        return out

    e = permuted(E)
    passes = []
    left = target
    while left > 0:
        p = permuted(P)
        cs = widths[p].cumsum()
        if cs[-1] <= left:
            passes.append(p)
            left -= cs[-1]
            continue
        k = cs.searchsorted(left)
        if cs[k] - left < left - (cs[k - 1] if k else 0):
            k += 1
        passes.append(p[:k])
        break
    p = np.concatenate(passes)
    pt = widths[p]
    total = int(pt.sum())
    slot = np.searchsorted(
        widths[e].cumsum(), (pt.cumsum() - pt * 0.5) * (nt / total), "right"
    ) + np.arange(len(p))
    mask = np.ones(len(e) + len(p), bool)
    mask[slot] = False
    ids = np.empty(len(mask), "int32")
    ids[slot] = p
    ids[mask] = e
    counts = np.bincount(ids, minlength=len(widths))
    assert counts[E].min() == 1 and counts[E].max() == 1 and not counts[~tr].any()
    assert abs(total / (total + nt) - 0.1) < 3e-6
    bounds, order, phys, work = pack(widths, ids, rng)
    f = PLANS / f"ep{ep}.npy"
    np.save(f, ids)
    np.savez(f.with_suffix(".npz"), bounds=bounds, order=order, work=work)
    meta = {
        "epoch": ep,
        "steps": len(order) // WORLD,
        "esm": len(e),
        "pdb": len(p),
        "esm_res": nt,
        "pdb_res": total,
        "fraction": total / (nt + total),
        "mean_tokens": round(phys.mean(), 3),
        "max_tokens": int(phys.max()),
        "holdout_hits": 0,
        "sha": sha(f),
        "sha_order": sha(f.with_suffix(".npz")),
    }
    print("plan", meta, flush=True)
    return meta


def build(epochs):
    if not __debug__:
        raise RuntimeError("Plan validation needs assertions enabled")
    if epochs <= 0 or (PLANS / "ready.json").exists():
        raise ValueError("Expected positive epoch count and no existing ready plan")
    meta = json.loads((PLANS / "split.json").read_text())
    assert meta["context"] == CONTEXT and meta["register_tokens"] == REGS
    for fn, k in [
        ("index.npz", "index_sha"),
        ("index.json", "index_json_sha"),
        ("validation.json", "validation_sha"),
    ]:
        assert sha(PLANS / fn) == meta[k]
    with np.load(PLANS / "index.npz") as index:
        data = [index[k] for k in ("widths", "starts", "split", "kinds")]
    widths, _, split, kinds = data
    assert np.all((widths[split != 0] > 0) & (widths[split != 0] <= LIMIT))
    assert np.any((kinds == 2) & (split == 1))
    assert np.any((kinds < 2) & (split == 1))
    with ThreadPoolExecutor(2) as pool:
        jobs = list(pool.map(lambda ep: epoch_plan(ep, *data), range(1, epochs + 1)))
    save(
        PLANS / "ready.json",
        dict(meta, epochs=jobs, steps=sum(j["steps"] for j in jobs), budget=BUDGET, world=WORLD),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8, help="Number of permutations to prepare")
    build(parser.parse_args().epochs)
