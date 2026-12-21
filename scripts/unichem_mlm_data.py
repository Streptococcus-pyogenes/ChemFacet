"""Whole-molecule MLM batches reusing the audited UniChem split and schedule.

Exactly one packed forward batch is returned for each nonempty rank-local
dataset item. No molecule-count or token-count microbatch splitting occurs.
Every chemical token is selected independently with the configured probability;
selected tokens are always replaced by MASK and are same-position targets.
Masking is deterministic per source row, epoch and train/validation domain.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np
import torch

from unichem_full_data import TrainDataset, ValidationDataset, identity


EOS_TOKEN_ID = 265
DEFAULT_MASK_TOKEN_ID = 266
MASKING_SCHEME_VERSION = "pure-mask-bernoulli-sha256-pcg64-v1"


def _validate_masking(mask_token_id, masking_probability):
    mask_token_id = int(mask_token_id)
    masking_probability = float(masking_probability)
    if mask_token_id <= EOS_TOKEN_ID:
        raise ValueError("MASK must use a new vocabulary ID above the original EOS ID")
    if not 0. < masking_probability <= 1.:
        raise ValueError("Masking probability must be in (0, 1]")
    return mask_token_id, masking_probability


def pure_mask_molecule(ids, *, seed, epoch, row_group_id, row_index, domain,
                       mask_token_id=DEFAULT_MASK_TOKEN_ID, masking_probability=.3):
    """Return independent masked IDs and same-position labels for one molecule.

    EOS remains visible and is never a target. There is deliberately no forced
    minimum number of targets: a molecule can receive zero Bernoulli selections.
    The seed does not depend on worker, rank, batch position, or resume cursor.
    """
    mask_token_id, probability = _validate_masking(mask_token_id, masking_probability)
    original = np.asarray(ids, dtype=np.int64)
    if original.ndim != 1 or not len(original):
        raise ValueError("Expected one nonempty, EOS-terminated molecule")
    if original[-1] != EOS_TOKEN_ID or np.any(original[:-1] == EOS_TOKEN_ID):
        raise ValueError("Expected exactly one EOS token at the end of the molecule")
    if np.any(original[:-1] < 0) or np.any(original[:-1] >= EOS_TOKEN_ID):
        raise ValueError("Unexpected original chemical vocabulary ID")
    key = [MASKING_SCHEME_VERSION, str(domain), int(seed), int(epoch),
           int(row_group_id), int(row_index)]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
    selected = np.zeros(len(original), dtype=np.bool_)
    selected[:-1] = rng.random(len(original) - 1) < probability
    masked = original.copy()
    labels = np.full(original.shape, -100, dtype=np.int64)
    masked[selected] = mask_token_id
    labels[selected] = original[selected]
    return masked, labels


def pack_masked_molecules(encoded, labels):
    """Pack a complete rank-local batch into one FlashAttention varlen input.

    Returns None for an empty rank-local tail; otherwise returns one micro dict
    compatible with the original trainer's batch interface. No splitting occurs.
    """
    if len(encoded) != len(labels):
        raise ValueError("Input/label molecule accounting mismatch")
    if not encoded:
        return None
    for ids, targets in zip(encoded, labels, strict=True):
        if np.asarray(ids).ndim != 1 or np.asarray(targets).ndim != 1 or len(ids) != len(targets) or not len(ids):
            raise ValueError("Every molecule must have equal nonempty input and label lengths")
    lengths = np.asarray([len(ids) for ids in encoded], dtype=np.int32)
    token_count = sum(int(length) for length in lengths)
    if token_count > np.iinfo(np.int32).max:
        raise ValueError("Packed batch exceeds FlashAttention int32 sequence offsets")
    flat = np.concatenate(encoded).astype(np.int64, copy=False)
    flat_labels = np.concatenate(labels).astype(np.int64, copy=False)
    cu = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))).astype(np.int32)
    positions = np.concatenate([np.arange(int(n), dtype=np.int64) for n in lengths])
    return {"ids": torch.from_numpy(flat), "positions": torch.from_numpy(positions),
            "cu": torch.from_numpy(cu), "labels": torch.from_numpy(flat_labels),
            "max_length": int(lengths.max()), "molecules": len(encoded),
            "input_tokens": int(token_count),
            "prediction_tokens": int(np.count_nonzero(flat_labels != -100))}


class _PureMaskDatasetMixin:
    def _configure_masking(self, mask_token_id, masking_probability, domain):
        self.mask_token_id, self.masking_probability = _validate_masking(
            mask_token_id, masking_probability)
        self.masking_domain = str(domain)

    def _item(self, records, *, epoch, step, global_molecules, augment):
        if records:
            encoded, counts = self._encode_records(records, epoch, augment)
        else:
            encoded, counts = [], {}
        # Validation masks stay fixed even if an external caller supplies an
        # epoch. Parent ValidationDataset also uses epoch=0 and no augmentation.
        masking_epoch = int(epoch) if self.masking_domain == "train" else 0
        masked, targets = [], []
        for record, ids in zip(records, encoded, strict=True):
            masked_ids, labels = pure_mask_molecule(
                ids, seed=self.seed, epoch=masking_epoch,
                row_group_id=record["row_group_id"], row_index=record["row_index"],
                domain=self.masking_domain, mask_token_id=self.mask_token_id,
                masking_probability=self.masking_probability)
            masked.append(masked_ids)
            targets.append(labels)
        micro = pack_masked_molecules(masked, targets)
        micros = [] if micro is None else [micro]
        source_hash = hashlib.sha256()
        for record in records:
            source_hash.update(struct.pack("<II", record["row_group_id"], record["row_index"]))
        return {"microbatches": micros, "molecules": len(records),
                "input_tokens": sum(m["input_tokens"] for m in micros),
                "prediction_tokens": sum(m["prediction_tokens"] for m in micros),
                "global_molecules": int(global_molecules), "epoch": int(epoch),
                "global_step": int(step), "augmentation_counts": counts,
                "max_sequence_length": max((m["max_length"] for m in micros), default=0),
                "source_rows_sha256": source_hash.hexdigest()}


class MLMTrainDataset(_PureMaskDatasetMixin, TrainDataset):
    """Original exact train schedule/augmentation with pure-mask MLM labels."""
    def __init__(self, manifest_path, run_dir, *, mask_token_id=DEFAULT_MASK_TOKEN_ID,
                 masking_probability=.3, **kwargs):
        super().__init__(manifest_path, run_dir, **kwargs)
        self._configure_masking(mask_token_id, masking_probability, "train")


class MLMValidationDataset(_PureMaskDatasetMixin, ValidationDataset):
    """Original validation rows/views with fixed, domain-separated masks."""
    def __init__(self, manifest_path, *, seed=20261101, mask_token_id=DEFAULT_MASK_TOKEN_ID,
                 masking_probability=.3, **kwargs):
        super().__init__(manifest_path, **kwargs)
        self.seed = int(seed)
        self._configure_masking(mask_token_id, masking_probability, "validation")


__all__ = ["MLMTrainDataset", "MLMValidationDataset", "pure_mask_molecule",
           "pack_masked_molecules", "identity", "MASKING_SCHEME_VERSION"]
