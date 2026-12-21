"""Variable-length data and deterministic physical batches for protein AR training."""

from pathlib import Path

import numpy as np


MAX_CONTEXT = 8192
BOS = 26
IGNORE_TARGET = -100
_BUCKET_ENDS = (64, 128, 256, 512, 1024, 2048, 4096, MAX_CONTEXT)
_LONG_BUCKET_ENDS = (12288, 16384, 24576, 32768, 40960)


class ProteinDataset:
    def __init__(self, data_dir, split="train", *, max_context=MAX_CONTEXT):
        directory = Path(data_dir)
        self.tokens = np.memmap(directory / f"{split}.tokens.u8", mode="r", dtype="u1")
        self.offsets = np.memmap(directory / f"{split}.offsets.u64", mode="r", dtype="<u8")
        self.loss_from = np.memmap(directory / f"{split}.loss_from.u16", mode="r", dtype="<u2")
        if (
            len(self.offsets) != len(self.loss_from) + 1
            or not len(self.loss_from)
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.tokens)
        ):
            raise ValueError(f"Invalid protein token index for split {split!r}")

        widths = np.diff(self.offsets)
        if max_context > np.iinfo(np.uint16).max or np.any(widths < 2) or np.any(widths > max_context):
            raise ValueError(f"Sequence lengths out of range for split {split!r}")
        self.input_lengths = widths.astype(np.uint16)
        self.input_lengths -= 1
        if np.any(self.loss_from >= self.input_lengths):
            raise ValueError(f"Sequence has no loss-bearing targets in split {split!r}")

    def __len__(self):
        return len(self.input_lengths)

    def pack(self, rows):
        """Return input IDs, reset positions, FlashAttention boundaries, length, and labels."""
        rows = np.asarray(rows)
        if not len(rows):
            return (
                np.array([BOS], dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                np.array([0, 1], dtype=np.int32),
                1,
                np.array([IGNORE_TARGET], dtype=np.int64),
            )

        lengths = self.input_lengths[rows]
        boundaries = np.empty(len(rows) + 1, dtype=np.int32)
        boundaries[0] = 0
        np.cumsum(lengths, dtype=np.int32, out=boundaries[1:])
        positions = np.arange(boundaries[-1], dtype=np.int64) - np.repeat(boundaries[:-1], lengths)
        source = np.repeat(self.offsets[rows].astype(np.int64), lengths) + positions
        ids = self.tokens[source].astype(np.int64)
        labels = self.tokens[source + 1].astype(np.int64)
        labels[positions < np.repeat(self.loss_from[rows], lengths)] = IGNORE_TARGET
        return ids, positions, boundaries, int(lengths.max()), labels


def _prefix_sum(lengths):
    prefix = np.empty(len(lengths) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(lengths, out=prefix[1:])
    return prefix


def _batch_boundaries(prefix, token_budget, limit=None):
    boundaries = [0]
    last = len(prefix) - 1
    while boundaries[-1] < last and (limit is None or len(boundaries) <= limit):
        start = boundaries[-1]
        stop = int(np.searchsorted(prefix, prefix[start] + token_budget, side="right")) - 1
        if stop == start:
            raise ValueError("A protein exceeds the physical token budget")
        boundaries.append(stop)
    return boundaries


def _balanced_tail(prefix, world_size, token_budget):
    """Split the last group as evenly as contiguous whole sequences permit."""
    count = min(world_size, len(prefix) - 1)
    low = max(int(np.diff(prefix).max()), (int(prefix[-1]) + count - 1) // count)
    high = token_budget
    while low < high:
        budget = (low + high) // 2
        stops = _batch_boundaries(prefix, budget, limit=count)
        if stops[-1] == len(prefix) - 1 and len(stops) <= count + 1:
            high = budget
        else:
            low = budget + 1

    stops = _batch_boundaries(prefix, low)
    while len(stops) < count + 1:
        index = max(
            (i for i in range(len(stops) - 1) if stops[i + 1] - stops[i] > 1),
            key=lambda i: prefix[stops[i + 1]] - prefix[stops[i]],
        )
        start, stop = stops[index : index + 2]
        center = (prefix[start] + prefix[stop]) // 2
        split = int(np.searchsorted(prefix, center))
        stops.insert(index + 1, min(max(split, start + 1), stop - 1))
    return stops


class TrainingPlan:
    def __init__(self, sequence_rows, boundaries, steps, world_size):
        self.sequence_rows = sequence_rows
        self.boundaries = boundaries
        self.steps = steps
        self.world_size = world_size

    def __len__(self):
        return len(self.steps)

    def rows(self, step, rank):
        if not 0 <= rank < self.world_size:
            raise ValueError(f"Invalid rank {rank}")
        local_slot = (rank + step) % self.world_size
        batch = int(self.steps[step]) * self.world_size + local_slot
        if batch + 1 >= len(self.boundaries):
            return self.sequence_rows[:0]
        return self.sequence_rows[self.boundaries[batch] : self.boundaries[batch + 1]]


def make_training_plan(dataset, token_budget, world_size, seed):
    """Fit every row exactly once, and give all ranks the same update count."""
    max_width = int(dataset.input_lengths.max())
    if world_size < 1 or token_budget < max_width:
        raise ValueError("Physical token budget must fit all sequences and world size must be positive")
    rng = np.random.default_rng(seed)
    row_dtype = np.uint32 if len(dataset) <= np.iinfo(np.uint32).max else np.uint64
    sequence_rows = np.empty(len(dataset), dtype=row_dtype)
    lengths = dataset.input_lengths
    start = 0
    lower = 0
    bucket_ends = (*_BUCKET_ENDS, *(limit for limit in _LONG_BUCKET_ENDS if limit < max_width))
    if max_width > MAX_CONTEXT:
        bucket_ends += (max_width,)
    for upper in bucket_ends:
        bucket = np.flatnonzero((lengths > lower) & (lengths <= upper)).astype(row_dtype)
        rng.shuffle(bucket)
        stop = start + len(bucket)
        sequence_rows[start:stop] = bucket
        start = stop
        lower = upper
    if start != len(dataset):
        raise ValueError("Some training rows did not fit a length bucket")

    prefix = _prefix_sum(lengths[sequence_rows])
    boundaries = _batch_boundaries(prefix, token_budget)
    final_group = ((len(boundaries) - 2) // world_size) * world_size
    tail_start = boundaries[final_group]
    tail = _balanced_tail(prefix[tail_start:] - prefix[tail_start], world_size, token_budget)
    boundaries = boundaries[:final_group] + [tail_start + cut for cut in tail]
    steps = np.arange(final_group // world_size + 1, dtype=np.int64)
    rng.shuffle(steps[:-1])
    return TrainingPlan(sequence_rows, np.asarray(boundaries, dtype=np.int64), steps, world_size)


def benchmark_rows(dataset, token_budget, rank, world_size, step, steps, seed):
    """Select representative physical batches, with a longest-sequence stress step last."""
    lengths = dataset.input_lengths
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, rank]))
    if step == steps - 1:
        longest = int(lengths.max())
        broad = np.flatnonzero(lengths >= max(longest // 2, 1))
        if len(broad) <= 10000:
            order = np.argsort(lengths[broad], kind="stable")[::-1]
            candidates = broad[order][rank::world_size]
        else:
            candidates = rng.choice(broad, size=min(len(broad), 4096), replace=False)
            candidates = candidates[np.argsort(lengths[candidates], kind="stable")[::-1]]
        if not len(candidates):
            candidates = np.array([lengths.argmax()])
        longest_row = int(lengths.argmax())
        if lengths[candidates[0]] != longest:
            candidates = np.concatenate(([longest_row], candidates))
        ordinary = rng.choice(len(dataset), size=min(len(dataset), 4096), replace=False)
        candidates = np.concatenate((candidates, ordinary))
    else:
        count = min(len(dataset), max(4096, token_budget // 16))
        candidates = rng.choice(len(dataset), size=count, replace=False)

    stop = int(np.searchsorted(_prefix_sum(lengths[candidates]), token_budget, side="right")) - 1
    if not stop:
        raise ValueError("No sequence fits the benchmark token budget")
    return candidates[:stop]
