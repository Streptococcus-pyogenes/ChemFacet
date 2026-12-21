"""Exact full-UniChem epoch batches with deterministic one-view augmentation.

Uses the existing structure split without regenerating or modifying its files.
Each dataset item is already a rank-local part of a global optimizer batch.
Use DataLoader(batch_size=None, sampler=...) and yield (epoch, global_step)
indices from the sampler. Inputs/targets are whole molecules, never truncated.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch.utils.data import Dataset


DEFAULT_RUNTIME_ROOT = "scripts/unichem_runtime"
DEFAULT_TOKENIZER = "assets/chemfm_tokenizer/tokenizer.json"


def identity(value):
    """Picklable collate function for an already batched dataset item."""
    return value


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _runtime(root, name):
    root = str(Path(root))
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("src." + name)


class _BaseDataset(Dataset):
    def __init__(self, manifest_path, *, tokenizer_path=DEFAULT_TOKENIZER,
                 runtime_root=DEFAULT_RUNTIME_ROOT, max_context=4096,
                 micro_molecules=256, micro_tokens=32768, cache_row_groups=1,
                 verify_sources=True):
        path = Path(manifest_path)
        if path.is_dir():
            path = path / "manifest.json"
        self.manifest_path = path.resolve()
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get("status") != "complete" or self.manifest.get("format_version") != 1:
            raise ValueError("A completed structure-split manifest is required")
        self.manifest_fingerprint = self.manifest["fingerprint"]
        if _json_hash({k: v for k, v in self.manifest.items() if k != "fingerprint"}) != self.manifest_fingerprint:
            raise ValueError("Structure-split fingerprint mismatch")
        if self.manifest.get("configuration", {}).get("split_algorithm") != "canonical-isomeric-structure-sha256-v1":
            raise ValueError("Expected the previously audited structure split")
        self.data_dir = Path(self.manifest["data_dir"])
        self.tokenizer_path = str(tokenizer_path)
        self.runtime_root = str(runtime_root)
        self.max_context = int(max_context)
        self.micro_molecules = int(micro_molecules)
        self.micro_tokens = int(micro_tokens)
        self.cache_row_groups = int(cache_row_groups)
        if min(self.max_context, self.micro_molecules, self.micro_tokens, self.cache_row_groups) < 1:
            raise ValueError("Context, microbatch limits and cache size must be positive")
        self.train_rows = int(self.manifest["train_rows"])
        self.validation_rows = int(self.manifest["validation_rows"])
        self._owner_pid = os.getpid()
        self._tables = OrderedDict()
        self._row_orders = OrderedDict()
        self._schedules = OrderedDict()
        self._tokenizer = None
        self._client = None
        if verify_sources:
            for source in self.manifest["source_files"]:
                stat = (self.data_dir / source["file"]).stat()
                if stat.st_size != source["size_bytes"] or stat.st_mtime_ns != source["mtime_ns"]:
                    raise ValueError(f"Original source changed: {source['file']}")

    def _ensure_owner(self):
        if self._owner_pid != os.getpid():
            # A parent's native child process must never be controlled from a
            # forked DataLoader worker. Each worker owns its private new client.
            self._owner_pid = os.getpid()
            self._tables = OrderedDict()
            self._row_orders = OrderedDict()
            self._schedules = OrderedDict()
            self._tokenizer = None
            self._client = None

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_tables", "_row_orders", "_schedules"):
            state[name] = OrderedDict()
        state["_tokenizer"] = None
        state["_client"] = None
        return state

    def _get_tokenizer(self):
        self._ensure_owner()
        if self._tokenizer is None:
            # Parallelism comes from DataLoader processes, not one Rayon pool
            # per worker. Explicit caller settings are respected.
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_file(self.tokenizer_path)
        return self._tokenizer

    def _table(self, kind, group_id):
        self._ensure_owner()
        key = (kind, int(group_id))
        if key not in self._tables:
            import pyarrow as pa
            import pyarrow.parquet as pq
            pa.set_cpu_count(1)
            if kind == "train":
                group = self._groups[int(group_id)]
                table = pq.ParquetFile(self.data_dir / group["file"]).read_row_group(
                    group["row_group"], columns=["UCI", "smiles"], use_threads=False)
            else:
                table = pq.ParquetFile(self.root / self.manifest["validation_file"]).read_row_group(
                    int(group_id), columns=["UCI", "smiles", "source_row_group_id", "source_row_index"],
                    use_threads=False)
            self._tables[key] = table
            while len(self._tables) > self.cache_row_groups:
                self._tables.popitem(last=False)
        self._tables.move_to_end(key)
        return self._tables[key]

    def _valid_ids(self, smiles, encoding):
        ids = encoding.ids
        if (not isinstance(smiles, str) or not smiles or not ids
                or "".join(encoding.tokens) != smiles):
            raise ValueError("ChemFM tokenization did not preserve the complete SMILES")
        if 265 in ids or min(ids) < 0 or max(ids) >= 265:
            raise ValueError("Unexpected original EOS or chemical vocabulary ID")
        if len(ids) + 1 > self.max_context:
            raise ValueError(f"SMILES has {len(ids) + 1} tokens; configured context is {self.max_context}")
        return np.asarray([*ids, 265], dtype=np.int64)

    def _encode_records(self, records, epoch, augment):
        tokenizer = self._get_tokenizer()
        views, info = [], []
        if augment:
            if self._client is None:
                client_class = _runtime(self.runtime_root, "isolated_augmentation").IsolatedAugmentationClient
                # Shared per-rank append-only audit: all workers load prior
                # decisions on resume even if worker assignment has changed.
                audit = Path(self.run_dir) / "augmentation_fallbacks" / f"rank{self.rank}.jsonl"
                self._client = client_class(audit, timeout_seconds=1.0)
            stable_seed = _runtime(self.runtime_root, "training_runtime").stable_seed
            for record in records:
                item = self._client.encode_record(
                    uci=record["uci"], smiles=record["smiles"], epoch=int(epoch),
                    seed=self.seed, augment=True,
                    occurrence=stable_seed(record["row_group_id"], record["row_index"]))
                views.append(item["smiles"])
                info.append({k: item[k] for k in ("reason", "changed", "used_original", "fallback")})
        else:
            views = [record["smiles"] for record in records]
            info = [{"reason": "augmentation_disabled", "changed": False,
                     "used_original": True, "fallback": False} for _ in records]
        encodings = tokenizer.encode_batch(views, add_special_tokens=False)
        encoded, counts = [], Counter()
        for record, view, encoding, details in zip(records, views, encodings, info, strict=True):
            try:
                ids = self._valid_ids(view, encoding)
            except ValueError as exc:
                if not augment or details["used_original"]:
                    raise ValueError(f"Cannot encode original UCI={record['uci']} "
                                     f"group={record['row_group_id']} row={record['row_index']}: {exc}") from exc
                # Unsupported or overly long random traversal keeps the same
                # original molecule without dropping or cutting any tokens.
                original = record["smiles"]
                original_encoding = tokenizer.encode(original, add_special_tokens=False)
                try:
                    ids = self._valid_ids(original, original_encoding)
                except ValueError as original_exc:
                    raise ValueError(f"Original fallback cannot encode UCI={record['uci']} "
                                     f"group={record['row_group_id']} row={record['row_index']}: {original_exc}") from original_exc
                details = {"reason": "long_augmentation_fallback" if len(encoding.ids) + 1 > self.max_context
                           else "chemfm_tokenization_fallback", "changed": False,
                           "used_original": True, "fallback": True}
            encoded.append(ids)
            counts["records"] += 1
            for name in ("changed", "used_original", "fallback"):
                counts[name] += int(details[name])
            counts["reason:" + details["reason"]] += 1
        return encoded, dict(counts)

    def _pack(self, encoded):
        micros, pending, token_count = [], [], 0

        def flush():
            if not pending:
                return
            lengths = np.asarray([len(x) for x in pending], dtype=np.int32)
            flat = np.concatenate(pending)
            cu = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
            labels = np.empty_like(flat)
            labels[:-1] = flat[1:]
            labels[-1] = -100
            labels[cu[1:] - 1] = -100
            positions = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
            micros.append({"ids": torch.from_numpy(flat), "positions": torch.from_numpy(positions),
                           "cu": torch.from_numpy(cu), "labels": torch.from_numpy(labels),
                           "max_length": int(lengths.max()), "molecules": len(pending),
                           "input_tokens": int(len(flat)),
                           "prediction_tokens": int(len(flat) - len(pending))})

        for ids in encoded:
            if len(ids) > self.micro_tokens:
                raise ValueError("One whole molecule exceeds the microbatch token budget; raise the budget")
            if pending and (len(pending) >= self.micro_molecules or token_count + len(ids) > self.micro_tokens):
                flush()
                pending, token_count = [], 0
            pending.append(ids)
            token_count += len(ids)
        flush()
        return micros

    def _item(self, records, *, epoch, step, global_molecules, augment):
        encoded, counts = self._encode_records(records, epoch, augment)
        micros = self._pack(encoded)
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

    def close(self):
        if self._client is not None and self._owner_pid == os.getpid():
            self._client.close()
        self._client = None
        self._tables.clear()
        self._row_orders.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class TrainDataset(_BaseDataset):
    def __init__(self, manifest_path, run_dir, *, rank=0, world_size=4,
                 global_batch_size=4096, augment=True, seed=20261101, **kwargs):
        super().__init__(manifest_path, **kwargs)
        self.run_dir = str(run_dir)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.global_batch_size = int(global_batch_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.split_seed = int(self.manifest["split_seed"])
        if not 0 <= self.rank < self.world_size or self.global_batch_size < 1:
            raise ValueError("Invalid rank/world/global batch size")
        self._groups = {int(group["group_id"]): group for group in self.manifest["row_groups"]}
        if sum(int(group["train_rows"]) for group in self._groups.values()) != self.train_rows:
            raise ValueError("Manifest train row accounting mismatch")
        self.steps_per_epoch = math.ceil(self.train_rows / self.global_batch_size)

    def __len__(self):
        return self.steps_per_epoch

    def _schedule(self, epoch):
        self._ensure_owner()
        if epoch not in self._schedules:
            runtime = _runtime(self.runtime_root, "training_data")
            ids = np.asarray([gid for gid, g in self._groups.items() if g["train_rows"]], dtype=np.uint64)
            keys = runtime.splitmix64(ids, runtime._epoch_seed(self.split_seed, epoch, 0, runtime._BLOCK_DOMAIN))
            order = [int(x) for x in ids[np.argsort(keys)]]
            ends = np.cumsum([self._groups[gid]["train_rows"] for gid in order], dtype=np.int64).tolist()
            if not ends or ends[-1] != self.train_rows:
                raise ValueError("Epoch row schedule accounting mismatch")
            self._schedules[epoch] = (order, ends)
            while len(self._schedules) > 2:
                self._schedules.popitem(last=False)
        self._schedules.move_to_end(epoch)
        return self._schedules[epoch]

    def _ordered_rows(self, epoch, group_id):
        key = (int(epoch), int(group_id))
        if key not in self._row_orders:
            runtime = _runtime(self.runtime_root, "training_data")
            group = self._groups[group_id]
            original = np.load(self.root / group["train_indices"], mmap_mode="r", allow_pickle=False)
            if len(original) != group["train_rows"] or original.dtype != np.uint32:
                raise ValueError("Train index artifact does not match the manifest")
            self._row_orders[key] = runtime._ordered_indices(
                original, seed=self.split_seed, epoch=epoch, group=group_id)
            while len(self._row_orders) > self.cache_row_groups:
                self._row_orders.popitem(last=False)
        self._row_orders.move_to_end(key)
        return self._row_orders[key]

    def source_records(self, epoch, global_step):
        """Materialize this rank's exact contiguous share of one global batch."""
        epoch, global_step = int(epoch), int(global_step)
        if epoch < 0 or not 0 <= global_step < self.steps_per_epoch:
            raise IndexError("Epoch/global-step index is out of range")
        global_start = global_step * self.global_batch_size
        global_count = min(self.global_batch_size, self.train_rows - global_start)
        quotient, remainder = divmod(global_count, self.world_size)
        start = global_start + self.rank * quotient + min(self.rank, remainder)
        stop = start + quotient + int(self.rank < remainder)
        order, ends = self._schedule(epoch)
        records = []
        import pyarrow as pa
        while start < stop:
            block = bisect_right(ends, start)
            group_id = order[block]
            group_start = ends[block - 1] if block else 0
            right = min(stop, ends[block])
            rows = self._ordered_rows(epoch, group_id)[start - group_start:right - group_start]
            selected = self._table("train", group_id).take(pa.array(rows)).to_pydict()
            records.extend({"uci": int(uci), "smiles": smiles,
                            "row_group_id": group_id, "row_index": int(row)}
                           for uci, smiles, row in zip(selected["UCI"], selected["smiles"], rows, strict=True))
            start = right
        if len(records) != quotient + int(self.rank < remainder):
            raise ValueError("Rank-local exact row accounting mismatch")
        return records, global_count

    def __getitem__(self, index):
        if not isinstance(index, (tuple, list)) or len(index) != 2:
            raise TypeError("TrainDataset indices must be (epoch, global_step)")
        epoch, step = int(index[0]), int(index[1])
        records, global_count = self.source_records(epoch, step)
        return self._item(records, epoch=epoch, step=step,
                          global_molecules=global_count, augment=self.augment)


class ValidationDataset(_BaseDataset):
    """Fixed original SMILES; partition item indices in the trainer's sampler."""
    def __init__(self, manifest_path, *, limit=10000, batch_size=256, **kwargs):
        super().__init__(manifest_path, **kwargs)
        self.batch_size = int(batch_size)
        self.record_count = self.validation_rows if limit is None else min(int(limit), self.validation_rows)
        if self.batch_size < 1 or self.record_count < 0:
            raise ValueError("Invalid validation batch size or limit")
        self._validation_groups = self.manifest["validation_row_groups"]

    def __len__(self):
        return math.ceil(self.record_count / self.batch_size)

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError("Validation batch index out of range")
        start = index * self.batch_size
        stop = min(start + self.batch_size, self.record_count)
        records = []
        for group in self._validation_groups:
            left = max(start, group["offset"])
            right = min(stop, group["offset"] + group["rows"])
            if left >= right:
                continue
            selected = self._table("validation", group["row_group"]).slice(
                left - group["offset"], right - left).to_pydict()
            records.extend({"uci": int(uci), "smiles": smiles,
                            "row_group_id": int(gid), "row_index": int(row)}
                           for uci, smiles, gid, row in zip(
                               selected["UCI"], selected["smiles"], selected["source_row_group_id"],
                               selected["source_row_index"], strict=True))
        if len(records) != stop - start:
            raise ValueError("Validation row accounting mismatch")
        return self._item(records, epoch=0, step=index,
                          global_molecules=len(records), augment=False)


__all__ = ["TrainDataset", "ValidationDataset", "identity"]
