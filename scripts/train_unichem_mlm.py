"""Resumable bidirectional MLM adaptation with one physical batch per GPU.

No training starts on import. ``--max-updates`` is an absolute completed-update
limit for resume checks. The configured two-epoch LR budget is preserved.
Only the existing train and validation partitions are read. Test stays sealed.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

from molecular_masked_model import MolecularMaskedLM
from unichem_mlm_data import MLMTrainDataset as TrainDataset, MLMValidationDataset as ValidationDataset


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path, value, keep_previous=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if keep_previous and path.exists():
        os.replace(path, path.with_name("previous.pt"))
    os.replace(temporary, path)


def limit_worker_threads(_worker_id):
    # Runs in a spawn worker before data is read or augmentation is initialized.
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


class EpochCursorSampler(Sampler):
    def __init__(self, steps):
        self.steps = int(steps)
        self.epoch = 0
        self.start = 0

    def set_cursor(self, epoch, start):
        self.epoch, self.start = int(epoch), int(start)

    def __len__(self):
        return max(0, self.steps - self.start)

    def __iter__(self):
        epoch, start = self.epoch, self.start
        yield from ((epoch, step) for step in range(start, self.steps))


class RankBatchSampler(Sampler):
    def __init__(self, size, rank, world):
        self.indices = range(rank, size, world)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def make_loader(dataset, sampler, workers, prefetch=2):
    kwargs = dict(dataset=dataset, sampler=sampler, batch_size=None,
                  num_workers=workers, pin_memory=True, worker_init_fn=limit_worker_threads)
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=prefetch,
                      multiprocessing_context="spawn")
    return DataLoader(**kwargs)


def close_loader(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
    close = getattr(loader.dataset, "close", None)
    if close is not None:
        close()


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state()}


def restore_rng(value):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"])
    torch.cuda.set_rng_state(value["torch_cuda"])


def model_hash(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def lr_for_update(index, total, warmup, peak, minimum):
    if index < warmup:
        return peak * (index + 1) / max(1, warmup)
    progress = min(1.0, max(0.0, (index - warmup) / max(1, total - warmup - 1)))
    return minimum + .5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config_hash = canonical_hash(config)
    data_cfg = config["data"]
    batch_cfg = config.get("batch", {})
    opt_cfg = config.get("optimizer", {})
    lr_cfg = config.get("lr_schedule", {})
    train_cfg = config.get("training", {})
    masking_cfg = config["masking"]
    warm_start_cfg = config["warm_start"]
    epochs = int(train_cfg.get("epochs", data_cfg.get("epochs", 10)))
    global_batch = int(batch_cfg.get("global_batch_size", batch_cfg.get("global_target_molecules", 4096)))
    micro_molecules = int(batch_cfg.get("micro_molecules", 256))
    micro_tokens = int(batch_cfg.get("micro_tokens", 32768))
    workers = int(batch_cfg.get("workers_per_rank", 6))
    validation_workers = int(batch_cfg.get("validation_workers_per_rank", 1))
    log_every = int(train_cfg.get("log_every_updates", 20))
    val_every = int(train_cfg.get("validation_every_updates", 2000))
    ckpt_every = int(train_cfg.get("checkpoint_every_updates", 2000))
    max_context = int(data_cfg.get("max_context", 4096))
    manifest_path = Path(data_cfg.get("manifest_path", data_cfg.get("manifest", "")))
    tokenizer_path = data_cfg["tokenizer_path"]
    runtime_root = data_cfg.get("runtime_root", "scripts/unichem_runtime")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world != int(train_cfg["world_size"]):
        raise ValueError("WORLD_SIZE differs from the authorized configuration")
    if global_batch != world * int(batch_cfg["per_gpu_batch_size"]):
        raise ValueError("Global batch must equal world size times the physical GPU batch")
    if int(batch_cfg["gradient_accumulation_steps"]) != 1:
        raise ValueError("This run requires one forward/backward and no gradient accumulation")
    if masking_cfg["strategy"] != "pure_mask":
        raise ValueError("Only pure MASK corruption is authorized")
    run_dir = args.run_dir.resolve()
    if epochs <= 0 or global_batch < world or min(log_every, val_every, ckpt_every) < 1:
        raise ValueError("Invalid training limits")
    run_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        if (run_dir / "latest.pt").exists() and args.resume is None:
            raise FileExistsError("Run already has a checkpoint; use --resume or a new run directory")
        if (run_dir / "config.json").exists():
            existing = json.loads((run_dir / "config.json").read_text())
            if canonical_hash(existing) != config_hash:
                raise RuntimeError("Run directory config does not match requested config")
        else:
            atomic_json(run_dir / "config.json", config)
    torch.set_num_threads(int(train_cfg.get("cpu_threads_per_rank", 4)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl", timeout=dt.timedelta(minutes=30), device_id=device)
    seed = int(config.get("seed", 20261101))
    random.seed(seed + rank)
    np.random.seed((seed + rank) % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    loaders = []
    final_status = "initializing"
    state = {"epoch": 0, "next_step": 0, "updates": 0, "molecule_visits": 0,
             "epoch_molecule_visits": 0, "best_validation_ce": None}
    launch_start = time.perf_counter()
    last_metrics = {}
    try:
        dataset = TrainDataset(
            manifest_path, run_dir, rank=rank, world_size=world, global_batch_size=global_batch,
            augment=True, seed=seed, max_context=max_context,
            micro_molecules=micro_molecules, micro_tokens=micro_tokens,
            masking_probability=float(masking_cfg["probability"]),
            mask_token_id=int(masking_cfg["mask_token_id"]),
            tokenizer_path=tokenizer_path, runtime_root=runtime_root,
            cache_row_groups=int(data_cfg.get("cache_row_groups", 1)), verify_sources=True)
        train_rows = int(dataset.train_rows)
        steps_per_epoch = int(dataset.steps_per_epoch)
        if steps_per_epoch != math.ceil(train_rows / global_batch):
            raise RuntimeError("Dataset step accounting does not match the global batch")
        if int(data_cfg.get("train_rows", train_rows)) != train_rows:
            raise RuntimeError("Configured train row count differs from the pinned split")
        if data_cfg.get("manifest_fingerprint", dataset.manifest_fingerprint) != dataset.manifest_fingerprint:
            raise RuntimeError("Configured structure-split fingerprint changed")
        actual_tokenizer_hash = file_hash(tokenizer_path)
        if data_cfg.get("tokenizer_sha256", actual_tokenizer_hash) != actual_tokenizer_hash:
            raise RuntimeError("Pinned ChemFM tokenizer contents changed")
        code_dir = Path(__file__).resolve().parent
        dependency_hashes = {name: file_hash(code_dir / name) for name in
                             ["train_unichem_mlm.py", "molecular_masked_model.py", "unichem_mlm_data.py", "unichem_full_data.py"]}
        dependency_hashes.update({"runtime/" + name: file_hash(Path(runtime_root) / name) for name in
                                  ["src/augmentation.py", "src/augmentation_worker.py",
                                   "src/isolated_augmentation.py", "src/training_data.py",
                                   "src/training_runtime.py", "src/smiles_tokenizer.py", "assets/vocab.json"]})
        total_updates = steps_per_epoch * epochs
        if total_updates != int(lr_cfg["total_updates"]):
            raise ValueError("Configured LR budget does not match the full-data epoch budget")
        warm_start_path = Path(warm_start_cfg["path"])
        if file_hash(warm_start_path) != warm_start_cfg["sha256"]:
            raise RuntimeError("Original AR best checkpoint changed")
        signature = {"config_sha256": config_hash, "manifest_fingerprint": dataset.manifest_fingerprint,
                     "train_rows": train_rows, "steps_per_epoch": steps_per_epoch,
                     "world_size": world, "total_updates": total_updates,
                     "tokenizer_sha256": actual_tokenizer_hash, "source_sha256": dependency_hashes,
                     "warm_start_sha256": warm_start_cfg["sha256"], "masking": masking_cfg,
                     "objective": "bidirectional same-position pure-MASK reconstruction"}
        module = MolecularMaskedLM(**config["model"],
            activation_checkpointing=bool(train_cfg.get("activation_checkpointing", True))).to(device)
        if args.resume is None:
            source = torch.load(warm_start_path, map_location="cpu", weights_only=False)
            if source.get("model_config") != config["model"]:
                raise RuntimeError("Original AR checkpoint architecture differs from the MLM model")
            module.load_state_dict(source["model_state_dict"], strict=True)
            del source
        parameters = sum(p.numel() for p in module.parameters())
        matrix = [p for p in module.parameters() if p.ndim >= 2]
        other = [p for p in module.parameters() if p.ndim < 2]
        peak_lr = float(opt_cfg.get("peak_lr", 7e-4))
        minimum_lr = float(lr_cfg.get("min_lr", opt_cfg.get("min_lr", 7e-5)))
        warmup = int(lr_cfg.get("warmup_updates", lr_cfg.get("warmup_optimizer_updates", 3000)))
        clip = float(opt_cfg.get("gradient_clip_norm", 1.0))
        optimizer = torch.optim.AdamW(
            [{"params": matrix, "weight_decay": float(opt_cfg.get("weight_decay", .05))},
             {"params": other, "weight_decay": 0.0}],
            lr=peak_lr, betas=tuple(opt_cfg.get("betas", [.9, .95])),
            eps=float(opt_cfg.get("eps", 1e-8)), fused=True)
        initial_hash = model_hash(module) if rank == 0 and args.resume is None else None
        if args.resume is not None:
            resume_path = run_dir / "latest.pt" if args.resume == "latest" else Path(args.resume)
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            if saved["signature"] != signature:
                raise RuntimeError("Checkpoint config, split, world size or LR budget changed")
            module.load_state_dict(saved["model_state_dict"], strict=True)
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            state = saved["cursor"]
            restore_rng(saved["rng_states"][rank])
            if int(state["molecule_visits"]) != state["epoch"] * train_rows + state["epoch_molecule_visits"]:
                raise RuntimeError("Checkpoint molecule visit cursor is inconsistent")
            if state["updates"] != state["epoch"] * steps_per_epoch + state["next_step"]:
                raise RuntimeError("Checkpoint update cursor is inconsistent")
            if state["epoch_molecule_visits"] != min(state["next_step"] * global_batch, train_rows):
                raise RuntimeError("Checkpoint within-epoch row cursor is inconsistent")
            if int(state["updates"]) != state["epoch"] * steps_per_epoch + state["next_step"]:
                raise RuntimeError("Checkpoint optimizer-update cursor is inconsistent")
            if not (0 <= state["epoch"] <= epochs and 0 <= state["next_step"] < steps_per_epoch):
                raise RuntimeError("Checkpoint cursor is outside the configured epoch budget")
            del saved
        model = DDP(module, device_ids=[local_rank], broadcast_buffers=False,
                    gradient_as_bucket_view=True, bucket_cap_mb=25,
                    find_unused_parameters=False) if world > 1 else module
        sampler = EpochCursorSampler(steps_per_epoch)
        loader = make_loader(dataset, sampler, workers, int(batch_cfg.get("prefetch_factor", 2)))
        loaders.append(loader)
        val_common = dict(manifest_path=manifest_path, batch_size=int(train_cfg.get("validation_batch_molecules", 256)),
                          tokenizer_path=tokenizer_path, runtime_root=runtime_root, max_context=max_context,
                          masking_probability=float(masking_cfg["probability"]),
                          mask_token_id=int(masking_cfg["mask_token_id"]), seed=seed,
                          micro_molecules=micro_molecules, micro_tokens=micro_tokens, verify_sources=True)
        val_subset = ValidationDataset(limit=int(train_cfg.get("validation_subset_rows", 10000)), **val_common)
        val_full = ValidationDataset(limit=None, **val_common)
        subset_loader = make_loader(val_subset, RankBatchSampler(len(val_subset), rank, world), validation_workers)
        full_loader = make_loader(val_full, RankBatchSampler(len(val_full), rank, world), validation_workers)
        loaders.extend([subset_loader, full_loader])
        metrics_path = run_dir / "metrics.jsonl"

        def emit(event):
            if rank != 0:
                return
            event = {"time": utc_now(), **event}
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n")
            print(json.dumps(event, ensure_ascii=True), flush=True)

        def status(status_name, **extra):
            if rank == 0:
                atomic_json(run_dir / "run_status.json", {
                    "status": status_name, "time": utc_now(), "pid": os.getpid(),
                    "parameters": parameters, "world_size": world,
                    "total_updates": total_updates, "epochs_target": epochs,
                    **state, "epoch_progress": state["epoch"] + state["epoch_molecule_visits"] / train_rows,
                    "latest_metrics": last_metrics, **extra})

        def save_checkpoint(reason):
            all_rng = [None] * world if rank == 0 else None
            current_rng = rng_state()
            if world > 1:
                dist.gather_object(current_rng, all_rng, dst=0)
            else:
                all_rng = [current_rng]
            if rank == 0:
                atomic_torch_save(run_dir / "latest.pt", {
                    "format_version": 1, "saved_utc": utc_now(), "reason": reason,
                    "signature": signature, "config": config, "cursor": dict(state),
                    "model_state_dict": module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "rng_states": all_rng}, keep_previous=True)
                emit({"event": "checkpoint", "reason": reason, "updates": state["updates"],
                      "molecule_visits": state["molecule_visits"], "file": "latest.pt"})
            if world > 1:
                dist.barrier()

        def evaluate(which, val_loader):
            module.eval()
            aggregate = torch.zeros(4, dtype=torch.float64, device=device)
            evaluation_start = time.perf_counter()
            with torch.no_grad():
                for batch in val_loader:
                    aggregate[3] += int(batch["molecules"])
                    for micro in batch["microbatches"]:
                        ids = micro["ids"].to(device, non_blocking=True)
                        positions = micro["positions"].to(device, non_blocking=True)
                        cu = micro["cu"].to(device, non_blocking=True)
                        labels = micro["labels"].to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = module(ids, positions, cu, int(micro["max_length"]))
                            ce = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
                        mask = labels != -100
                        aggregate[0] += ce.double()
                        aggregate[1] += mask.sum()
                        aggregate[2] += ((logits.argmax(-1) == labels) & mask).sum()
            if world > 1:
                dist.all_reduce(aggregate)
            values = aggregate.tolist()
            if values[1] <= 0 or not math.isfinite(values[0]):
                raise RuntimeError("Validation produced no valid targets or non-finite loss")
            if int(values[3]) != val_loader.dataset.record_count:
                raise RuntimeError("Distributed validation did not cover the requested fixed rows exactly once")
            result = {"event": "validation", "partition": which, "updates": state["updates"],
                      "epoch_progress": state["epoch"] + state["epoch_molecule_visits"] / train_rows,
                      "ce": values[0] / values[1], "token_accuracy": values[2] / values[1],
                      "prediction_tokens": int(values[1]), "molecules": int(values[3]),
                      "seconds": time.perf_counter() - evaluation_start, "augmentation": False,
                      "masking": masking_cfg, "mask_positions": "fixed per source row"}
            emit(result)
            if which == "fixed_validation_subset" and (state["best_validation_ce"] is None or result["ce"] < state["best_validation_ce"]):
                state["best_validation_ce"] = result["ce"]
                if rank == 0:
                    atomic_torch_save(run_dir / "best.pt", {
                        "format_version": 1, "saved_utc": utc_now(), "signature": signature,
                        "model_config": config["model"], "model_state_dict": module.state_dict(),
                        "updates": state["updates"], "validation": result})
            if world > 1:
                dist.barrier()
            module.train()
            return result

        if rank == 0:
            metadata_path = run_dir / "run_metadata.json"
            if args.resume is None:
                code_dir = Path(__file__).resolve().parent
                atomic_json(metadata_path, {
                    "started_utc": utc_now(), "hostname": socket.gethostname(),
                    "launcher_pid": os.getppid(), "rank0_pid": os.getpid(),
                    "signature": signature, "model_config": config["model"],
                    "parameters": parameters, "initial_model_sha256": initial_hash,
                    "objective": "bidirectional same-position pure-MASK reconstruction; all weights trainable",
                    "warm_start": warm_start_cfg, "masking": masking_cfg,
                    "activation_checkpointing": module.activation_checkpointing,
                    "per_gpu_physical_batch": batch_cfg["per_gpu_batch_size"],
                    "gradient_accumulation_steps": 1,
                    "precision": "BF16 autocast; FP32 parameters and AdamW states",
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "tokenizer_sha256": file_hash(tokenizer_path),
                    "sources": {name: file_hash(code_dir / name) for name in
                                ["train_unichem_mlm.py", "molecular_masked_model.py", "unichem_mlm_data.py", "unichem_full_data.py"]},
                    "all_train_rows_per_epoch": train_rows, "test_partition_used": False,
                    "augmentation": "one deterministic random SMILES per original train row per epoch",
                    "checkpoint_policy": "latest + previous optimizer checkpoints; best fixed-validation weights; epoch weights",
                })
        emit({"event": "started" if args.resume is None else "resumed", "updates": state["updates"],
              "epoch": state["epoch"], "next_step": state["next_step"], "parameters": parameters,
              "world_size": world, "train_rows": train_rows, "total_updates": total_updates})
        status("running")
        if args.resume is None and train_cfg.get("initial_validation", True):
            evaluate("fixed_validation_subset", subset_loader)
        module.train()
        window_start = time.perf_counter()
        window_molecules = window_predictions = window_inputs = 0
        window_updates = 0
        last_validation_update = -1
        while state["epoch"] < epochs:
            if args.max_updates is not None and state["updates"] >= args.max_updates:
                final_status = "stopped_at_update_limit"
                break
            epoch = state["epoch"]
            sampler.set_cursor(epoch, state["next_step"])
            iterator = iter(loader)
            for step in range(state["next_step"], steps_per_epoch):
                update_started = time.perf_counter()
                batch = next(iterator)
                if int(batch["epoch"]) != epoch or int(batch["global_step"]) != step:
                    raise RuntimeError("DataLoader returned a different epoch/update cursor")
                counts = torch.tensor([int(batch["prediction_tokens"]), int(batch["input_tokens"]),
                                       int(batch["molecules"])], dtype=torch.int64, device=device)
                if world > 1:
                    dist.all_reduce(counts)
                n_predictions, n_inputs, n_molecules = [int(x) for x in counts.tolist()]
                expected_molecules = min(global_batch, train_rows - step * global_batch)
                if n_molecules != expected_molecules or int(batch["global_molecules"]) != expected_molecules:
                    raise RuntimeError("Global batch cardinality differs from exact source accounting")
                if n_predictions <= 0:
                    raise RuntimeError("Training batch has no selected MLM targets")
                current_lr = lr_for_update(state["updates"], total_updates, warmup, peak_lr, minimum_lr)
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                optimizer.zero_grad(set_to_none=True)
                ce_sum = torch.zeros((), dtype=torch.float64, device=device)
                microbatches = batch["microbatches"]
                if len(microbatches) != 1:
                    raise RuntimeError("Physical batch was split: gradient accumulation is prohibited")
                quotient, remainder = divmod(expected_molecules, world)
                expected_local = quotient + int(rank < remainder)
                if int(batch["molecules"]) != expected_local or int(microbatches[0]["molecules"]) != expected_local:
                    raise RuntimeError("Rank physical batch cardinality changed")
                if step + 1 < steps_per_epoch and expected_local != int(batch_cfg["per_gpu_batch_size"]):
                    raise RuntimeError("A full update must process exactly 2048 molecules on each GPU")
                for micro_index, micro in enumerate(microbatches):
                    sync = model.no_sync() if world > 1 and micro_index + 1 < len(microbatches) else contextlib.nullcontext()
                    with sync:
                        ids = micro["ids"].to(device, non_blocking=True)
                        positions = micro["positions"].to(device, non_blocking=True)
                        cu = micro["cu"].to(device, non_blocking=True)
                        labels = micro["labels"].to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(ids, positions, cu, int(micro["max_length"]))
                            loss_sum = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
                            loss = loss_sum * (world / n_predictions)
                        loss.backward()
                    ce_sum += loss_sum.detach().double()
                if world > 1:
                    dist.all_reduce(ce_sum)
                ce_value = float(ce_sum / n_predictions)
                if not math.isfinite(ce_value):
                    raise RuntimeError("Non-finite training CE; optimizer was not stepped")
                grad_norm = torch.nn.utils.clip_grad_norm_(module.parameters(), clip,
                                                          error_if_nonfinite=True, foreach=True)
                optimizer.step()
                torch.cuda.synchronize(device)
                update_seconds = torch.tensor(time.perf_counter() - update_started, dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(update_seconds, op=dist.ReduceOp.MAX)
                state["updates"] += 1
                state["next_step"] = step + 1
                state["molecule_visits"] += n_molecules
                state["epoch_molecule_visits"] += n_molecules
                epoch_complete = state["next_step"] == steps_per_epoch
                if epoch_complete:
                    if state["epoch_molecule_visits"] != train_rows:
                        raise RuntimeError("Epoch did not visit every train row exactly once")
                    state["epoch"] += 1
                    state["next_step"] = 0
                    state["epoch_molecule_visits"] = 0
                window_molecules += n_molecules
                window_predictions += n_predictions
                window_inputs += n_inputs
                window_updates += 1
                stop_tensor = torch.tensor(int(stop_requested), dtype=torch.int32, device=device)
                if world > 1:
                    dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                should_stop = bool(int(stop_tensor))
                limit_reached = args.max_updates is not None and state["updates"] >= args.max_updates
                if state["updates"] % log_every == 0 or epoch_complete or should_stop or limit_reached:
                    seconds = time.perf_counter() - window_start
                    last_metrics = {
                        "event": "train", "updates": state["updates"],
                        "epoch_progress": state["epoch"] + state["epoch_molecule_visits"] / train_rows,
                        "molecule_visits": state["molecule_visits"], "ce": ce_value,
                        "lr": current_lr, "gradient_norm_before_clip": float(grad_norm),
                        "last_update_seconds_including_input_wait": float(update_seconds),
                        "window_updates": window_updates, "window_seconds": seconds,
                        "window_molecules_per_second": window_molecules / seconds,
                        "window_prediction_tokens_per_second": window_predictions / seconds,
                        "window_input_tokens_per_second": window_inputs / seconds,
                        "global_molecules": n_molecules, "global_prediction_tokens": n_predictions,
                        "global_input_tokens": n_inputs,
                        "observed_mask_fraction_excluding_eos": n_predictions / (n_inputs - n_molecules),
                        "rank0_physical_batch_molecules": int(batch["molecules"]),
                        "gradient_accumulation_steps": 1,
                        "rank0_microbatches": len(microbatches) if rank == 0 else None,
                        "rank0_augmentation_counts": batch.get("augmentation_counts", {}) if rank == 0 else {},
                        "rank0_source_rows_sha256": batch.get("source_rows_sha256") if rank == 0 else None,
                        "rank0_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                        "rank0_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
                    emit(last_metrics)
                    status("running")
                    window_start = time.perf_counter()
                    window_molecules = window_predictions = window_inputs = window_updates = 0
                periodic_validation = state["updates"] % val_every == 0
                if periodic_validation or epoch_complete:
                    evaluate("fixed_validation_subset", subset_loader)
                    last_validation_update = state["updates"]
                if epoch_complete:
                    evaluate("full_validation", full_loader)
                    if rank == 0:
                        atomic_torch_save(run_dir / f"epoch_{state['epoch']:02d}_model.pt", {
                            "model_config": config["model"], "model_state_dict": module.state_dict(),
                            "signature": signature, "updates": state["updates"], "epoch": state["epoch"]})
                if state["updates"] % ckpt_every == 0 or epoch_complete or should_stop or limit_reached:
                    save_checkpoint("signal" if should_stop else "update_limit" if limit_reached else "epoch" if epoch_complete else "periodic")
                    status("running")
                if should_stop or limit_reached:
                    final_status = "stopped_by_signal" if should_stop else "stopped_at_update_limit"
                    break
            if final_status.startswith("stopped"):
                break
        if state["epoch"] == epochs:
            final_status = "complete"
            # The final epoch path has already saved both validation and latest.
        elif not final_status.startswith("stopped"):
            final_status = "stopped_at_update_limit"
        status(final_status, launch_elapsed_seconds=time.perf_counter() - launch_start)
        emit({"event": final_status, "updates": state["updates"], "molecule_visits": state["molecule_visits"],
              "epoch": state["epoch"], "next_step": state["next_step"],
              "launch_elapsed_seconds": time.perf_counter() - launch_start,
              "last_fixed_validation_update": last_validation_update})
        if world > 1:
            dist.barrier()
    except BaseException as exc:
        if rank == 0:
            atomic_json(run_dir / "run_status.json", {
                "status": "failed", "time": utc_now(), **state,
                "error_type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc(), "automatic_restart": False})
        raise
    finally:
        for item in loaders:
            try:
                close_loader(item)
            except Exception:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
