"""Index coords3 shards and build reproducible, locality-preserving DDP batches."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


MAX_CONTEXT = 32768
REGISTER_TOKENS = 8
MAX_COORD_TOKENS = MAX_CONTEXT - REGISTER_TOKENS
MAX_TOKEN_BUDGET = 32768
VALIDATION_PER_SOURCE = 1024
LOCAL_WINDOW = 512
SOURCES = ("esmfold2", "pdb")
PLAN_VERSION = 1
DEFAULT_PDB_FRACTION = 0.10


class StructureIndex:
    """Map global record IDs to manifest-ordered shards without opening coordinates."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = (self.root / "manifest.json").read_bytes()
        self.manifest_sha256 = sha256(manifest).hexdigest()
        metadata = json.loads(manifest)
        if metadata.get("schema") != "coords3-v1" or metadata.get("status") != "complete":
            raise ValueError(f"Incomplete or unsupported coords3 manifest in {self.root}")

        shards = metadata["shards"]
        self.sources = tuple(shard["source"] for shard in shards)
        self.paths = [self.root / shard["source"] / shard["name"] for shard in shards]
        if not shards or set(self.sources) - set(SOURCES) or len(set(self.paths)) != len(shards):
            raise ValueError(f"Invalid shard paths or sources in {self.root}")

        self.record_starts = _prefix_sum([shard["records"] for shard in shards])
        self.lengths = np.empty(int(self.record_starts[-1]), dtype=np.int32)
        self._nonempty = np.zeros(len(shards), dtype=np.int64)
        for shard_id, (shard, path) in enumerate(zip(shards, self.paths, strict=True)):
            first, stop = self.record_starts[shard_id : shard_id + 2]
            with (path / "offsets.npy").open("rb") as handle:
                offsets = np.load(handle, allow_pickle=False)
            if (
                offsets.dtype != np.int64
                or offsets.shape != (stop - first + 1,)
                or offsets[0] != 0
                or offsets[-1] != shard["tokens"]
            ):
                raise ValueError(f"Offsets do not match the manifest for {path}")
            lengths = np.diff(offsets)
            if np.any(lengths < 0) or np.any(lengths > np.iinfo(self.lengths.dtype).max):
                raise ValueError(f"Invalid record lengths in {path}")
            self.lengths[first:stop] = lengths
            self._nonempty[shard_id] = np.count_nonzero(lengths)
            if "empty_records" in shard and stop - first - self._nonempty[shard_id] != shard["empty_records"]:
                raise ValueError(f"Empty record count does not match the manifest for {path}")

        self._source_shards = {
            source: np.asarray([i for i, name in enumerate(self.sources) if name == source], dtype=np.intp)
            for source in SOURCES
        }
        self._id_dtype = np.int32 if len(self) <= np.iinfo(np.int32).max else np.int64

    def __len__(self):
        return len(self.lengths)


def _prefix_sum(values):
    prefix = np.empty(len(values) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(values, dtype=np.int64, out=prefix[1:])
    return prefix


def _coordinates(index, records):
    return np.minimum(index.lengths[records], MAX_COORD_TOKENS)


def _validation_ids(index, seed):
    selected = {}
    for source_number, source in enumerate(SOURCES):
        shards = index._source_shards[source]
        prefix = _prefix_sum(index._nonempty[shards])
        size = int(prefix[-1])
        # Preserve training records when using the same planner on a small subset.
        count = min(VALIDATION_PER_SOURCE, max(1, size // 10), max(0, size - 1))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, source_number]))
        draws = np.sort(rng.choice(size, size=count, replace=False))
        local_shards = np.searchsorted(prefix, draws, side="right") - 1
        records = np.empty(count, dtype=index._id_dtype)
        for local_shard in np.unique(local_shards):
            a, b = np.searchsorted(local_shards, [local_shard, local_shard + 1])
            shard = shards[local_shard]
            first, stop = index.record_starts[shard : shard + 2]
            positions = draws[a:b] - prefix[local_shard]
            if index._nonempty[shard] != stop - first:
                positions = np.flatnonzero(index.lengths[first:stop])[positions]
            records[a:b] = first + positions
        selected[source] = records
    return selected


def _local_order(index, source, excluded, rng):
    shards = index._source_shards[source]
    records = np.empty(int(index._nonempty[shards].sum()) - len(excluded), dtype=index._id_dtype)
    written = 0
    for shard in rng.permutation(shards):
        first, stop = index.record_starts[shard : shard + 2]
        a, b = np.searchsorted(excluded, [first, stop])
        ids = np.arange(first, stop, dtype=index._id_dtype)
        if a != b or index._nonempty[shard] != stop - first:
            keep = index.lengths[first:stop] != 0
            keep[excluded[a:b] - first] = False
            ids = ids[keep]
        for window in range(0, len(ids), LOCAL_WINDOW):
            rng.shuffle(ids[window : window + LOCAL_WINDOW])
        records[written : written + len(ids)] = ids
        written += len(ids)
    if written != len(records):
        raise RuntimeError(f"Training count changed while ordering {source} records")
    return records


def _pdb_draws(index, excluded, rng, target):
    chunks = []
    sampled_tokens = 0
    while sampled_tokens < target:
        records = _local_order(index, "pdb", excluded, rng)
        if not len(records):
            break
        prefix = _prefix_sum(_coordinates(index, records))
        remaining = target - sampled_tokens
        if prefix[-1] <= remaining:
            chunks.append(records)
            sampled_tokens += int(prefix[-1])
            continue
        stop = int(np.searchsorted(prefix, remaining))
        if remaining - prefix[stop - 1] <= prefix[stop] - remaining:
            stop -= 1
        chunks.append(records[:stop])
        sampled_tokens += int(prefix[stop])
        break
    if not chunks:
        return np.empty(0, dtype=index._id_dtype), 0
    return np.concatenate(chunks), sampled_tokens


def _interleave(index, esm, pdb, esm_tokens, pdb_tokens):
    if not len(pdb):
        return esm
    esm_prefix = _prefix_sum(_coordinates(index, esm))[1:]
    pdb_widths = _coordinates(index, pdb)
    pdb_centers = np.cumsum(pdb_widths, dtype=np.int64) - 0.5 * pdb_widths
    positions = np.searchsorted(esm_prefix, pdb_centers * (esm_tokens / pdb_tokens), side="right")
    positions += np.arange(len(pdb))

    records = np.empty(len(esm) + len(pdb), dtype=index._id_dtype)
    esm_slots = np.ones(len(records), dtype=bool)
    esm_slots[positions] = False
    records[positions] = pdb
    records[esm_slots] = esm
    return records


def _pack(index, records, token_budget, world_size=1):
    widths = _coordinates(index, records) + REGISTER_TOKENS
    if np.any(widths > token_budget):
        raise ValueError("Physical token budget is smaller than a selected structure plus its registers")
    prefix = _prefix_sum(widths)
    boundaries = [0]
    while boundaries[-1] < len(records):
        target = int(prefix[boundaries[-1]]) + token_budget
        boundaries.append(int(np.searchsorted(prefix, target, side="right")) - 1)

    # Split the last few batches at record boundaries to avoid an empty DDP rank.
    missing = (1 - len(boundaries)) % world_size
    first_tail = len(boundaries) - 1 - (len(boundaries) - 1) % world_size
    while missing:
        splittable = [i for i in range(first_tail, len(boundaries) - 1) if boundaries[i + 1] - boundaries[i] > 1]
        if not splittable:
            if first_tail == 0:
                raise ValueError("Too few usable records for nonempty DDP batches on all ranks")
            first_tail = max(0, first_tail - world_size)
            continue
        batch = max(splittable, key=lambda i: prefix[boundaries[i + 1]] - prefix[boundaries[i]])
        first, stop = boundaries[batch : batch + 2]
        midpoint = (prefix[first] + prefix[stop]) // 2
        split = int(np.searchsorted(prefix, midpoint))
        boundaries.insert(batch + 1, min(max(split, first + 1), stop - 1))
        missing -= 1
    return np.asarray(boundaries, dtype=np.int64)


def _check_budget(token_budget):
    if not 0 < token_budget <= MAX_TOKEN_BUDGET:
        raise ValueError(f"Physical token budget must be in [1, {MAX_TOKEN_BUDGET}]")


def validation(index, seed, token_budget):
    """Return fixed held-out batches for each source, with records in global-ID order."""
    _check_budget(token_budget)
    by_source = {}
    for source, records in _validation_ids(index, seed).items():
        boundaries = _pack(index, records, token_budget)
        by_source[source] = [records[a:b] for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
    return by_source


def _load_plan(output, signature):
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if any(metadata.get(key) != value for key, value in signature.items()):
        raise ValueError(f"An incompatible epoch plan already exists at {output}")
    records = np.load(output / "records.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(output / "offsets.npy", mmap_mode="r", allow_pickle=False)
    microbatches = metadata["steps"] * signature["world_size"]
    if (
        records.dtype != np.dtype(metadata["record_dtype"])
        or records.shape != (metadata["records"],)
        or offsets.dtype != np.int64
        or offsets.shape != (microbatches + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(records)
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise ValueError(f"Invalid record or batch indices in the epoch plan at {output}")
    return metadata


def build_epoch(index, seed, epoch, token_budget, world_size, output, *, pdb_fraction=DEFAULT_PDB_FRACTION):
    """Create or reuse a plan directory, with microbatch index step * world_size + rank."""
    _check_budget(token_budget)
    if seed < 0 or epoch < 0 or world_size < 1:
        raise ValueError("Seed and epoch must be non-negative, and world size must be positive")
    if not 0 <= pdb_fraction < 1:
        raise ValueError("PDB coordinate-token fraction must be in [0, 1)")
    output = Path(output)
    signature = {
        "plan_version": PLAN_VERSION,
        "dataset_manifest_sha256": index.manifest_sha256,
        "seed": int(seed),
        "epoch": int(epoch),
        "token_budget": int(token_budget),
        "world_size": int(world_size),
        "max_context": MAX_CONTEXT,
        "register_tokens": REGISTER_TOKENS,
        "max_coordinate_tokens": MAX_COORD_TOKENS,
        "validation_per_source": VALIDATION_PER_SOURCE,
        "local_window": LOCAL_WINDOW,
        "pdb_fraction": float(pdb_fraction),
    }
    if output.exists():
        return _load_plan(output, signature)

    heldout = _validation_ids(index, seed)
    esm_rng = np.random.default_rng(np.random.SeedSequence([seed, 1, epoch, 0]))
    pdb_rng = np.random.default_rng(np.random.SeedSequence([seed, 1, epoch, 1]))
    esm = _local_order(index, "esmfold2", heldout["esmfold2"], esm_rng)
    if not len(esm):
        raise ValueError("No nonempty ESMFold2 training records")
    esm_tokens = int(_coordinates(index, esm).sum(dtype=np.int64))
    pdb_target = round(esm_tokens * (pdb_fraction / (1 - pdb_fraction)))
    pdb, pdb_tokens = _pdb_draws(index, heldout["pdb"], pdb_rng, pdb_target)
    records = _interleave(index, esm, pdb, esm_tokens, pdb_tokens)
    offsets = _pack(index, records, token_budget, world_size)
    microbatches = len(offsets) - 1
    coordinate_tokens = esm_tokens + pdb_tokens
    metadata = {
        **signature,
        "steps": microbatches // world_size,
        "microbatches": microbatches,
        "records": len(records),
        "record_dtype": records.dtype.name,
        "records_by_source": {"esmfold2": len(esm), "pdb": len(pdb)},
        "coordinate_tokens": coordinate_tokens,
        "coordinate_tokens_by_source": {"esmfold2": esm_tokens, "pdb": pdb_tokens},
        "physical_tokens": coordinate_tokens + REGISTER_TOKENS * len(records),
        "pdb_coordinate_tokens_target": pdb_target,
        "pdb_coordinate_token_fraction": pdb_tokens / coordinate_tokens,
        "validation_records_by_source": {source: len(ids) for source, ids in heldout.items()},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        staged = Path(temp) / "plan"
        staged.mkdir()
        np.save(staged / "records.npy", records, allow_pickle=False)
        np.save(staged / "offsets.npy", offsets, allow_pickle=False)
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        try:
            staged.rename(output)
        except OSError:
            if not output.exists():
                raise
            return _load_plan(output, signature)
    return metadata
