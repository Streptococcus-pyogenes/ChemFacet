"""Read packed coordinate batches from prepared coords3 shards."""

from collections import OrderedDict
from pathlib import Path

import numpy as np

from protein_structure_plan import MAX_CONTEXT, MAX_COORD_TOKENS, REGISTER_TOKENS, SOURCES


_POSITIONS = np.arange(MAX_CONTEXT, dtype=np.int32)
_REGISTER_OFFSETS = np.arange(REGISTER_TOKENS, dtype=np.int64)


def _spatial_crop(coords, atom_mask, valid, rng):
    """Crop to the nearest tokens around a valid representative, in source order."""
    center = int(rng.choice(np.flatnonzero(valid)))
    slots = np.where(atom_mask[:, 1], 1, atom_mask.argmax(axis=1))
    representatives = coords[np.arange(len(coords)), slots].astype(np.float64)
    representatives -= representatives[center].copy()
    distances = np.einsum("ij,ij->i", representatives, representatives)
    distances[~valid] = np.inf
    distances[center] = -1.0

    boundary = np.partition(distances, MAX_COORD_TOKENS - 1)[MAX_COORD_TOKENS - 1]
    closer = np.flatnonzero(distances < boundary)
    ties = np.flatnonzero(distances == boundary)[: MAX_COORD_TOKENS - len(closer)]
    selected = np.sort(np.concatenate((closer, ties)))
    return coords[selected], atom_mask[selected], valid[selected]


class StructureBatchReader:
    """Open coordinate shards on demand and keep a bounded cache per reader."""

    def __init__(self, index, *, max_open_shards=16):
        self.paths = tuple(Path(path) for path in index.paths)
        self.sources = tuple(index.sources)
        self.record_starts = np.asarray(index.record_starts)
        self.lengths = np.asarray(index.lengths)
        if (
            len(self.sources) != len(self.paths)
            or set(self.sources) - set(SOURCES)
            or self.record_starts.shape != (len(self.paths) + 1,)
            or self.record_starts.dtype.kind != "i"
            or self.lengths.ndim != 1
            or self.lengths.dtype.kind not in "iu"
            or self.record_starts[0] != 0
            or self.record_starts[-1] != len(self.lengths)
            or np.any(self.record_starts[1:] < self.record_starts[:-1])
        ):
            raise ValueError("Invalid coordinate shard index")
        if not isinstance(max_open_shards, (int, np.integer)) or max_open_shards < 1:
            raise ValueError("max_open_shards must be a positive integer")
        self.max_open_shards = max_open_shards
        self._shards = OrderedDict()

    def _open_shard(self, shard_id):
        arrays = self._shards.get(shard_id)
        if arrays is not None:
            self._shards.move_to_end(shard_id)
            return arrays

        path = self.paths[shard_id]
        coords = np.load(path / "coords.npy", mmap_mode="r", allow_pickle=False)
        atom_mask = np.load(path / "atom_mask.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(path / "offsets.npy", mmap_mode="r", allow_pickle=False)
        rows = self.record_starts[shard_id + 1] - self.record_starts[shard_id]
        if (
            coords.dtype != np.float32
            or coords.ndim != 3
            or coords.shape[1:] != (3, 3)
            or atom_mask.dtype != np.bool_
            or atom_mask.shape != coords.shape[:2]
            or offsets.dtype != np.int64
            or offsets.shape != (rows + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(coords)
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError(f"Invalid coords3 arrays in {path}")

        arrays = coords, atom_mask, offsets
        self._shards[shard_id] = arrays
        if len(self._shards) > self.max_open_shards:
            self._shards.popitem(last=False)
        return arrays

    def read_batch(self, global_ids, seed, mask_min=0.30, mask_max=0.90):
        """Pack original geometry and return target indices without changing target values."""
        if not 0.0 <= mask_min <= mask_max <= 1.0:
            raise ValueError("Masking bounds must be ordered probabilities in [0, 1]")
        rows = np.asarray(global_ids)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise ValueError("global_ids must be a one-dimensional integer array")
        if np.any(rows < 0) or np.any(rows >= len(self.lengths)):
            raise IndexError("A global structure ID is outside the index")
        rows = rows.astype(np.int64, copy=False)
        raw_lengths = self.lengths[rows]
        if np.any(raw_lengths <= 0):
            raise ValueError("Empty structures must be removed before batching")

        lengths = np.minimum(raw_lengths, MAX_COORD_TOKENS)
        rng = np.random.default_rng(seed)
        packed_lengths = lengths.astype(np.int64) + REGISTER_TOKENS
        total = int(packed_lengths.sum())
        if total > np.iinfo(np.int32).max:
            raise ValueError("The batch exceeds the int32 packed-token limit")

        cu_seqlens = np.empty(len(rows) + 1, dtype=np.int32)
        cu_seqlens[0] = 0
        np.cumsum(packed_lengths, dtype=np.int64, out=cu_seqlens[1:])
        coords = np.empty((total, 3, 3), dtype=np.float32)
        atom_mask = np.empty((total, 3), dtype=np.bool_)
        positions = np.empty(total, dtype=np.int32)
        register_indices = (
            cu_seqlens[1:, None] - REGISTER_TOKENS + _REGISTER_OFFSETS
        ).reshape(-1)

        target_parts = []
        pdb_tokens = 0
        shard_ids = np.searchsorted(self.record_starts, rows, side="right") - 1
        for i, (row, shard_id) in enumerate(zip(rows, shard_ids, strict=True)):
            local_id = row - self.record_starts[shard_id]
            shard_coords, shard_mask, offsets = self._open_shard(shard_id)
            start = int(offsets[local_id])
            stop = int(offsets[local_id + 1])
            if stop - start != raw_lengths[i]:
                raise ValueError(f"Record {row} length disagrees with {self.paths[shard_id]}")

            record_coords = shard_coords[start:stop]
            record_mask = shard_mask[start:stop]
            valid = record_mask.any(axis=1)
            if not valid.any() or not np.isfinite(record_coords).all():
                raise ValueError(f"Record {row} has invalid geometry in {self.paths[shard_id]}")
            if raw_lengths[i] > MAX_COORD_TOKENS:
                record_coords, record_mask, valid = _spatial_crop(
                    record_coords, record_mask, valid, rng
                )

            batch_start = int(cu_seqlens[i])
            data_stop = batch_start + int(lengths[i])
            batch_stop = int(cu_seqlens[i + 1])
            coords[batch_start:data_stop] = record_coords
            atom_mask[batch_start:data_stop] = record_mask
            coords[data_stop:batch_stop] = 0
            atom_mask[data_stop:batch_stop] = False
            positions[batch_start:batch_stop] = _POSITIONS[: batch_stop - batch_start]
            if self.sources[shard_id] == "pdb":
                pdb_tokens += int(lengths[i])

            eligible = np.flatnonzero(valid)
            rate = rng.uniform(mask_min, mask_max)
            if len(eligible) > 1 and rate > 0:
                count = min(max(round(rate * len(eligible)), 1), len(eligible) - 1)
                selected = rng.choice(eligible, size=count, replace=False, shuffle=False)
                selected.sort()
                target_parts.append(selected.astype(np.int64, copy=False) + batch_start)

        return {
            "coords": coords,
            "atom_mask": atom_mask,
            "positions": positions,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": int(packed_lengths.max(initial=0)),
            "register_indices": register_indices,
            "target_indices": (
                np.concatenate(target_parts) if target_parts else np.empty(0, dtype=np.int64)
            ),
            "pdb_tokens": pdb_tokens,
            "structure_tokens": total - len(register_indices),
        }
