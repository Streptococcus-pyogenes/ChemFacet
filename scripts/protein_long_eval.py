"""Compare whole-sequence and chunked MLM predictions at identical residues."""

import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from protein_masked_batches import MASK
from protein_packed_batches import BOS, IGNORE_TARGET
from train_chemfacet_protein import to_device


def _batch(ids, labels):
    length = len(ids)
    return (ids, np.arange(length, dtype=np.int64), np.array([0, length], dtype=np.int32),
            length, labels)


def _paired_batches(full_val, reference_val, row, first, stop, seed, probability):
    seq_start = int(full_val.offsets[row])
    seq_end = int(full_val.offsets[row + 1])
    full_ids = full_val.tokens[seq_start:seq_end].astype(np.int64)
    full_labels = np.full_like(full_ids, IGNORE_TARGET)
    chunks = []
    end = 0
    for chunk in range(first, stop):
        offset = int(reference_val.offsets[chunk])
        chunk_end = int(reference_val.offsets[chunk + 1])
        original_chunk = reference_val.tokens[offset:chunk_end]
        overlap = int(reference_val.loss_from[chunk]) + 1 if chunk > first else 0
        begin = end - overlap
        end = begin + len(original_chunk)
        if begin < 0 or end > len(full_ids) or not np.array_equal(full_ids[begin:end], original_chunk):
            raise ValueError("The original sequence and reference chunks disagree")
        _, _, _, _, labels = reference_val.pack(
            [chunk], mask_seed=seed, epoch=None, mask_probability=probability
        )
        selected = labels != IGNORE_TARGET
        if np.any(full_labels[begin:end][selected] != IGNORE_TARGET):
            raise ValueError("A long-sequence validation target was selected twice")
        np.copyto(full_labels[begin:end], labels, where=selected)
        chunks.append((begin, end, labels))
    selected = full_labels != IGNORE_TARGET
    if end != len(full_ids) or np.any(full_ids[selected] >= BOS):
        raise ValueError("Invalid reconstruction of long validation targets")
    masked = np.where(selected, MASK, full_ids)
    # An overlapping copy must also be masked for identical visible residues.
    return (_batch(masked, full_labels),
            [_batch(masked[begin:end], labels) for begin, end, labels in chunks])


def _score(module, batch, device):
    ids, positions, offsets, maximum, labels = to_device(batch, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = module(ids, positions, offsets, maximum)
    loss = F.cross_entropy(logits.float(), labels, ignore_index=IGNORE_TARGET, reduction="sum")
    return torch.stack((loss.double(), (logits.argmax(-1) == labels).sum().double()))


@torch.inference_mode()
def evaluate_long_context(module, full_val, reference_val, args, rank, world, device):
    """Score both views using only the fixed targets selected by the reference evaluation."""
    start_time = time.monotonic()
    starts = np.append(np.flatnonzero(reference_val.loss_from == 0), len(reference_val))
    if len(starts) != len(full_val) + 1 or starts[0] != 0:
        raise ValueError("The validation datasets disagree on original sequence count")
    rows = np.flatnonzero(np.diff(starts) > 1)
    if not len(rows):
        raise ValueError("No chunked validation sequences were found")
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    was_training = module.training
    module.eval()
    try:
        for row in rows[rank::world]:
            whole, chunks = _paired_batches(
                full_val, reference_val, row, starts[row], starts[row + 1], args.seed, args.mask_probability
            )
            totals[:2] += _score(module, whole, device)
            for chunk in chunks:
                totals[2:4] += _score(module, chunk, device)
            totals[4] += np.count_nonzero(whole[-1] != IGNORE_TARGET)
            totals[5] += 1
        if world > 1:
            dist.all_reduce(totals)
    finally:
        module.train(was_training)
    full_loss, full_correct, chunk_loss, chunk_correct, targets, seen = totals.tolist()
    if seen != len(rows) or not targets or not all(map(math.isfinite, (full_loss, chunk_loss))):
        raise ValueError("Invalid long-sequence validation coverage or loss")

    def metrics(loss, correct):
        return {"ce": loss / targets, "perplexity": math.exp(loss / targets),
                "masked_accuracy": correct / targets}

    return {"rows": int(seen), "prediction_tokens": int(targets), "seconds": time.monotonic() - start_time,
            "full_context": metrics(full_loss, full_correct), "chunked_context": metrics(chunk_loss, chunk_correct)}
