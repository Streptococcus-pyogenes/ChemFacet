"""Packed backbone batches. Physical residues, per-chain LM tokens, and register slots are distinct."""

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from plan import BUDGET, LIMIT, PLANS, REGS, SEED, WORLD


def cumulative(sizes):
    return np.cumsum(np.r_[np.int32(0), np.asarray(sizes, np.int32)], dtype=np.int32)


def position_info(lengths, chains, res_pos):
    sizes = np.asarray(lengths, dtype=np.int32)
    L = int(sum(lengths))
    cu = cumulative(sizes)
    bs = sizes.size
    n = L + REGS * bs
    # The single-example inference path has no packing or crop limit.
    assert min(lengths) > 0
    starts = cu + REGS * np.arange(bs + 1, dtype=np.int32)
    labels = np.repeat(np.arange(bs, dtype=np.int32), sizes + REGS)
    reg = (starts[1:, None] + np.arange(-REGS, 0, dtype=np.int32)[None, :]).reshape(-1)
    ix = np.repeat(np.arange(bs, dtype=np.int32) * REGS, sizes) + np.arange(L, dtype=np.int32)
    clen = np.array([l for ls in chains for l in ls], np.int32)
    assert clen.sum() == L and clen.min() > 0
    sc = cumulative(clen + 2)
    lm_ix = np.repeat(np.arange(len(clen), dtype=np.int32) * 2 + 1, clen) + np.arange(L, dtype=np.int32)
    chain_ids = np.repeat(np.concatenate([np.arange(len(ls), dtype=np.int32) for ls in chains]), clen)
    loc = np.arange(n, dtype=np.int32) - starts[labels]
    # In monomers both axes reproduce native RoPE exactly. For multichain examples
    # the secondary axis uses distinct chain offsets with a common global register set.
    ax0 = loc.copy()
    ax1 = loc.copy()
    ax0[ix] = res_pos
    ax1[ix] = res_pos + chain_ids * 512
    seqpos = np.arange(int(sc[-1]), dtype=np.int32) - np.repeat(sc[:-1], clen + 2)
    seqpos[lm_ix] = res_pos + 1
    seqpos[sc[1:] - 1] = res_pos[clen.cumsum() - 1] + 2
    return {
        "cu": cu,
        "cu_h": starts,
        "cu_s": sc,
        "ix": ix,
        "reg": reg,
        "lm_ix": lm_ix,
        "labels": labels,
        "ax0": ax0,
        "ax1": ax1,
        "seqpos": seqpos,
        "max_h": int(sizes.max()) + REGS,
        "max_s": int(clen.max()) + 2,
    }


def finish(seq, coords, mask, lengths, chains, pos, **kw):
    if not np.isfinite(coords).all() or np.max(seq) > 25:
        raise ValueError("Invalid real residue or coordinate")
    if max(lengths) > LIMIT or len(seq) + len(lengths) * REGS > BUDGET:
        raise ValueError("Invalid full-length Fold batch")
    a = position_info(lengths, chains, pos)
    assert np.logical_or.reduceat(mask.any(1), a["cu"][:-1]).all()
    toks = np.empty(int(a["cu_s"][-1]), dtype=np.int64)
    toks[a["lm_ix"]] = seq
    toks[a["cu_s"][:-1]] = 26
    toks[a["cu_s"][1:] - 1] = 27
    a.update(
        seq=seq.astype(np.int64),
        seq_cpu=seq,
        coords=coords,
        mask=mask,
        tok=toks,
        lengths=lengths,
        chains=chains,
        **kw,
    )
    return a


def device_batch(a, device):
    b = {
        k: (
            torch.as_tensor(v).to(device=device, non_blocking=True)
            if isinstance(v, np.ndarray) and k != "seq_cpu"
            else v
        )
        for k, v in a.items()
    }
    for k in ("lm_ix", "ix", "reg", "labels"):
        b[k] = b[k].long()
    return b


def whole_assembly(chain):
    breaks = np.r_[0, np.flatnonzero(np.diff(chain)) + 1, len(chain)]
    sizes = np.diff(breaks)
    pos = np.arange(len(chain), dtype=np.int32) - np.repeat(breaks[:-1], sizes)
    return sizes.tolist(), pos


class Reader:
    def __init__(self, path_list, starts, widths, split, role):
        self.widths = widths
        self.split = split
        self.role = role
        self.paths = path_list
        self.starts = starts
        self.cache = OrderedDict()

    def files(self, s):
        if s in self.cache:
            self.cache.move_to_end(s)
            return self.cache[s]
        k, d, f = self.paths[s]
        if k != "old" and not (Path(f) / ".ok").exists():
            raise FileNotFoundError(Path(f) / ".ok")
        load = lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
        self.cache[s] = (
            load(Path(d) / "offsets.npy"),
            load(Path(d) / "coords.npy"),
            load(Path(d) / "atom_mask.npy"),
            load(Path(f) / "seq.npy"),
            load(Path(d) / "chain.npy") if k == "pdb" else None,
            k,
        )
        if len(self.cache) > 80:
            self.cache.popitem(last=False)
        return self.cache[s]

    def read(self, rows, seed):
        # seed remains in the interface for callers of the original packed reader.
        if rows.ndim != 1 or rows.size == 0 or rows.min() < 0 or rows.max() >= len(self.split):
            raise ValueError("Invalid Fold row list")
        if not np.all(self.split[rows] == self.role):
            raise ValueError("Rows do not belong to the requested split")
        expected = self.widths[rows]
        if expected.min() <= 0 or expected.max() > LIMIT or expected.sum() + len(rows) * REGS > BUDGET:
            raise ValueError("Invalid Fold lengths in plan")
        src = np.searchsorted(self.starts, rows, "right") - 1
        local = rows - self.starts[src]
        seq = np.empty(BUDGET, dtype=np.uint8)
        xyz = np.empty((BUDGET, 3, 3), dtype=np.float32)
        mask = np.empty((BUDGET, 3), dtype=np.bool_)
        pos = np.empty(BUDGET, dtype=np.int32)
        lin = np.arange(LIMIT, dtype=np.int32)
        k = 0
        chains = []
        lengths = []
        pdbtokens = 0
        for s, idx, length in zip(src.tolist(), local.tolist(), expected.tolist()):
            off, x, m, q, c, _key = self.files(s)
            a, b = int(off[idx]), int(off[idx + 1])
            if b - a != length:
                raise ValueError("Plan length differs from original record")
            stop = k + length
            seq[k:stop], xyz[k:stop], mask[k:stop] = q[a:b], x[a:b], m[a:b]
            if c is None:
                pos[k:stop] = lin[:length]
                chains.append([length])
            else:
                sizes, ps = whole_assembly(c[a:b])
                chains.append(sizes)
                pos[k:stop] = ps
                pdbtokens += length
            lengths.append(length)
            k = stop
        return finish(seq[:k], xyz[:k], mask[:k], lengths, chains, pos[:k], pdbtokens=pdbtokens)


class Corpus:
    def __init__(self):
        info = json.loads((PLANS / "index.json").read_text())
        self.paths = info["paths"]
        meta = json.loads((PLANS / "split.json").read_text())
        if meta["max_residues"] != LIMIT or meta["register_tokens"] != REGS:
            raise ValueError("Data split context mismatch")
        with np.load(PLANS / "index.npz") as index:
            self.starts = index["starts"]
            self.widths = index["widths"]
            self.split = index["split"]
        self.valid = json.loads((PLANS / "validation.json").read_text())
        self.cache = {}
        self.reader = Reader(self.paths, self.starts, self.widths, self.split, 1)
        self.worker = ThreadPoolExecutor(max_workers=1)

    def open(self, ep):
        if ep not in self.cache:
            f = PLANS / f"ep{ep}.npy"
            idx = np.load(f.with_suffix(".npz"))
            self.cache = {ep: (np.load(f, mmap_mode="r"), idx["bounds"], idx["order"], idx["work"])}
        return self.cache[ep]

    def fetch(self, ep, step, rank):
        rows, bounds, order, _ = self.open(ep)
        k = int(order[step * WORLD + rank])
        return self.reader.read(
            rows[bounds[k] : bounds[k + 1]], SEED + ep * 10000000 + step * WORLD + rank
        )

    def stream(self, ep, start, stop, rank):
        from collections import deque

        queue = deque()
        for i in range(start, stop):
            queue.append(self.worker.submit(self.fetch, ep, i, rank))
            if len(queue) >= 5:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()

    def validation(self, source, rank):
        v = self.valid[source][rank::WORLD]
        groups = []
        grp = []
        n = 0
        for i in v:
            cost = int(self.widths[i]) + REGS
            if n + cost > BUDGET:
                groups.append(grp)
                grp = []
                n = 0
            grp.append(i)
            n += cost
        if grp:
            groups.append(grp)
        reader = Reader(self.paths, self.starts, self.widths, self.split, 2)
        for j, group in enumerate(groups):
            yield reader.read(np.asarray(group), SEED + j + rank * 10000)
