"""Train a packed causal sequence model for one epoch on four CUDA GPUs."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from molecular_causal_model import MolecularCausalLM
from protein_packed_batches import ProteinDataset, benchmark_rows, make_training_plan


MODEL_CONFIG = {
    "hidden": 768, "layers": 12, "ffn_intermediate": 2048, "q_heads": 12, "kv_heads": 4,
    "head_dim": 64, "vocab_size": 64, "norm_eps": 1e-5, "rope_theta": 10000.0, "max_context": 8192,
}

# The previously published trainer has the same semantics for from-scratch runs.
PRE_CONTINUATION_TRAINER_HASHES = {
    "ce324d85ed2c3b4c8b9d59b5684918cf23eb0f351751d478440479095a0ffd3b",
    "9f8c86c8c3f00f40b2fd2e393e4422d9fff9aeb0034fdc7b7ac7c9286b0201b2",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, record):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path, record):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def emit(run_dir, record):
    line = json.dumps({"time": now(), **record}, allow_nan=False)
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, choices=(16384, 32768, 65536), required=True)
    parser.add_argument("--peak-lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--warmup-updates", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--train-seed", type=int, help="Independent training order seed")
    parser.add_argument("--continue-from", type=Path, help="Completed epoch checkpoint for a new training phase")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--validate-every", type=int, default=2000)
    parser.add_argument("--validation-examples", type=int, default=10000)
    parser.add_argument("--max-updates", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark-steps", type=int, default=0)
    mode.add_argument("--resume", nargs="?", const="latest")
    args = parser.parse_args()
    if args.train_seed is None:
        args.train_seed = args.seed + int(args.continue_from is not None)
    if not 0 < args.min_lr <= args.peak_lr:
        parser.error("Learning rates must be positive and ordered")
    if min(args.log_every, args.save_every, args.validate_every, args.validation_examples) <= 0:
        parser.error("Logging, checkpoint, and validation sizes must be positive")
    if min(args.benchmark_steps, args.seed, args.train_seed, args.warmup_updates) < 0:
        parser.error("Benchmark steps, seeds, and warmup must be non-negative")
    if args.max_updates is not None and (args.max_updates < 1 or args.benchmark_steps):
        parser.error("--max-updates requires a positive absolute training update limit")
    args.data_dir = args.data_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    if args.continue_from is not None:
        args.continue_from = args.continue_from.resolve()
        if args.benchmark_steps or args.continue_from.parent == args.run_dir:
            parser.error("A continuation phase requires a separate training run directory")
    return args


def learning_rate(step, total, warmup, peak, minimum, warmup_start=None):
    if step < warmup:
        if warmup_start is not None and warmup > 1:
            return warmup_start + (peak - warmup_start) * step / (warmup - 1)
        return peak * (step + 1) / warmup
    fraction = (step - warmup) / max(total - warmup - 1, 1)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * fraction))


def read_batch(dataset, rows, token_budget):
    batch = dataset.pack(rows)
    ids, _, _, maximum, labels = batch
    if len(ids) > token_budget or maximum > MODEL_CONFIG["max_context"]:
        raise ValueError(f"Packed batch exceeds physical budget: {len(ids)} tokens, longest sequence {maximum}")
    if len(ids) != len(labels):
        raise ValueError("Packed input and shifted label counts differ")
    targets = int(np.count_nonzero(labels != -100))
    if len(rows) == 0 and targets:
        raise ValueError("An empty rank may execute a dummy input with all targets ignored")
    return batch, (len(rows), len(ids) if len(rows) else 0, targets)


def to_device(batch, device):
    ids, positions, offsets, maximum, labels = batch
    tensors = [torch.from_numpy(array).to(device, non_blocking=True) for array in (ids, positions, offsets, labels)]
    return tensors[0], tensors[1], tensors[2], maximum, tensors[3]


def update(model, optimizer, batch, lr, global_targets, world, device):
    ids, positions, offsets, maximum, labels = to_device(batch, device)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, positions, offsets, maximum)
    loss_sum = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
    (loss_sum * (world / global_targets)).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=True)
    optimizer.step()
    return loss_sum.detach(), grad_norm.detach()


def benchmark(args, model, optimizer, data, rank, world, device):
    observations = []
    model.train()
    for step in range(args.benchmark_steps):
        torch.cuda.synchronize(device)
        dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        rows = benchmark_rows(data, args.token_budget, rank, world, step, args.benchmark_steps, args.train_seed)
        batch, local_counts = read_batch(data, rows, args.token_budget)
        counts = torch.tensor(local_counts, dtype=torch.int64, device=device)
        dist.all_reduce(counts)
        examples, tokens, targets = counts.tolist()
        if targets <= 0:
            raise ValueError("Benchmark batch contains no eligible targets")
        loss_sum, _ = update(model, optimizer, batch, args.peak_lr, targets, world, device)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        rank_stats = torch.tensor([
            seconds, len(rows), len(batch[0]), batch[3], local_counts[2],
            torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device),
        ], dtype=torch.float64, device=device)
        gathered = [torch.empty_like(rank_stats) for _ in range(world)]
        dist.all_gather(gathered, rank_stats)
        dist.all_reduce(loss_sum)
        if rank == 0:
            per_rank = [dict(zip(("seconds", "examples", "input_tokens", "max_length", "targets",
                                  "peak_allocated_bytes", "peak_reserved_bytes"), row.tolist())) for row in gathered]
            for index, row in enumerate(per_rank):
                row.update(rank=index, **{field: int(value) for field, value in row.items() if field != "seconds"})
            longest = max(row["seconds"] for row in per_rank)
            record = {
                "event": "benchmark_step", "step": step + 1, "examples": examples, "input_tokens": tokens,
                "prediction_tokens": targets, "seconds": longest, "input_tokens_per_second": tokens / longest,
                "prediction_tokens_per_second": targets / longest, "ce": float(loss_sum) / targets, "ranks": per_rank,
            }
            observations.append(record)
            emit(args.run_dir, record)
    if rank == 0:
        measured = observations[1:] if len(observations) > 1 else observations
        atomic_json(args.run_dir / "benchmark.json", {
            "world_size": world, "gpu": torch.cuda.get_device_name(device), "token_budget_per_gpu": args.token_budget,
            "activation_checkpointing": False, "gradient_accumulation": 1,
            "median_input_tokens_per_second": statistics.median(row["input_tokens_per_second"] for row in measured),
            "median_prediction_tokens_per_second": statistics.median(row["prediction_tokens_per_second"] for row in measured),
            "peak_allocated_bytes": max(rank_row["peak_allocated_bytes"] for row in observations for rank_row in row["ranks"]),
            "peak_reserved_bytes": max(rank_row["peak_reserved_bytes"] for row in observations for rank_row in row["ranks"]),
            "observations": observations,
        })


def validation_batches(dataset, row_ids, budget):
    start = used = 0
    for index, length in enumerate(dataset.input_lengths[row_ids]):
        length = int(length)
        if used and used + length > budget:
            yield row_ids[start:index]
            start, used = index, 0
        used += length
    if used:
        yield row_ids[start:]


@torch.inference_mode()
def evaluate(model, dataset, selected, budget, rank, world, device):
    model.eval()
    start = time.perf_counter()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for rows in validation_batches(dataset, selected[rank::world], budget):
        batch, counts = read_batch(dataset, rows, budget)
        ids, positions, offsets, maximum, labels = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, positions, offsets, maximum)
        loss_sum = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
        totals[0] += loss_sum.double()
        totals[1] += ((logits.argmax(-1) == labels) & (labels != -100)).sum()
        totals[2] += counts[2]
        totals[3] += counts[0]
    dist.all_reduce(totals)
    loss, correct, targets, rows = totals.tolist()
    model.train()
    if targets <= 0 or rows != len(selected) or not math.isfinite(loss):
        raise ValueError("Validation coverage or loss is invalid")
    ce = loss / targets
    return {"ce": ce, "perplexity": math.exp(ce), "token_accuracy": correct / targets,
            "rows": int(rows), "prediction_tokens": int(targets), "seconds": time.perf_counter() - start}


def data_signature(data_dir, split):
    files = {}
    for suffix in ("tokens.u8", "offsets.u64", "loss_from.u16"):
        path = data_dir / f"{split}.{suffix}"
        info = path.stat()
        files[path.name] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns}
    return files


def check_resume_signature(saved, current):
    if saved == current:
        return
    trainer = "train_chemfacet_protein.py"
    previous_hashes = saved.get("source_sha256", {})
    # Only recognize the known original source. Other code, data and settings stay pinned.
    if previous_hashes.get(trainer) in PRE_CONTINUATION_TRAINER_HASHES and "continuation" not in current:
        compatible = {**saved, "source_sha256": {**previous_hashes, trainer: current["source_sha256"][trainer]}}
        if compatible == current:
            return
    raise ValueError("Checkpoint signature differs from the current data, code, or training configuration")


def load_continuation(path, signature):
    before = path.stat()
    source = torch.load(path, map_location="cpu", weights_only=False)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("The continuation checkpoint changed while loading")
    previous = source["signature"]
    cursor = source["cursor"]
    if (
        source.get("reason") != "epoch" or cursor["updates"] != previous["total_updates"]
        or cursor["updates"] <= 0 or cursor["rows"] != previous["train_rows"]
        or cursor["input_tokens"] <= 0 or cursor["prediction_tokens"] <= 0
    ):
        raise ValueError("The continuation source must be a fully completed one-epoch latest checkpoint")
    for key in ("model_config", "world_size", "train_rows", "token_budget_per_gpu", "data_dir",
                "data_manifest_sha256", "data_files", "adamw", "seed", "validation_examples"):
        if previous[key] != signature[key]:
            raise ValueError(f"Continuation source differs in {key}")
    if source["model_config"] != signature["model_config"]:
        raise ValueError("Continuation model configuration does not match")
    adam = source["optimizer_state_dict"]
    lrs = {float(group["lr"]) for group in adam["param_groups"]}
    if len(lrs) != 1 or not adam["state"]:
        raise ValueError("Continuation source requires complete AdamW moments and one shared learning rate")
    if any(int(value["step"]) != cursor["updates"] for value in adam["state"].values()):
        raise ValueError("Continuation source AdamW update counts disagree with its cursor")
    parent_lr = lrs.pop()
    if not math.isfinite(parent_lr) or not 0 < parent_lr <= signature["peak_lr"]:
        raise ValueError("Continuation learning rate must be positive and at most the new peak rate")
    return source, {
        "checkpoint": str(path), "bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
        "saved_utc": source["saved_utc"], "parent_cursor": dict(cursor), "parent_optimizer_lr": parent_lr,
    }


def train(args, model, optimizer, data, rank, world, device, stopping):
    if rank == 0:
        atomic_json(args.run_dir / "run_status.json", {
            "status": "preparing_batch_plan", "time": now(), "pid": os.getpid(), "world_size": world,
            "train_rows": len(data), "token_budget_per_gpu": args.token_budget,
        })
    plan = make_training_plan(data, args.token_budget, world, args.train_seed)
    total = len(plan)
    if not total:
        raise ValueError("The training plan has no optimizer updates")
    if total <= args.warmup_updates and rank == 0:
        emit(args.run_dir, {"event": "schedule_notice", "total_updates": total,
                            "warmup_updates": args.warmup_updates,
                            "reason": "The one-epoch budget ends within the requested warmup"})
    val_split = "val" if (args.data_dir / "val.offsets.u64").is_file() else "valid"
    val_data = ProteinDataset(args.data_dir, val_split)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    selected = np.sort(rng.choice(len(val_data), size=min(args.validation_examples, len(val_data)), replace=False))
    if not len(selected):
        raise ValueError("Validation data must contain at least one row")
    manifest_path = args.data_dir / "manifest.json"
    source_dir = Path(__file__).resolve().parent
    signature = {
        "model_config": MODEL_CONFIG, "world_size": world, "train_rows": len(data), "total_updates": total,
        "token_budget_per_gpu": args.token_budget, "seed": args.seed, "data_dir": str(args.data_dir),
        "data_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "data_files": {**data_signature(args.data_dir, "train"), **data_signature(args.data_dir, val_split)},
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in ("train_chemfacet_protein.py", "molecular_causal_model.py", "protein_packed_batches.py")
        },
        "peak_lr": args.peak_lr, "min_lr": args.min_lr, "warmup_updates": args.warmup_updates,
        "adamw": {"betas": [0.9, 0.95], "weight_decay": 0.05, "gradient_clip_norm": 1.0},
        "validation_examples": len(selected), "validate_every": args.validate_every,
    }
    if args.train_seed != args.seed:
        signature["train_seed"] = args.train_seed
    state = {"updates": 0, "rows": 0, "input_tokens": 0, "prediction_tokens": 0, "best_validation_ce": None}
    latest_path = args.run_dir / "latest.pt"
    warmup_start = None
    if args.continue_from is not None:
        source, signature["continuation"] = load_continuation(args.continue_from, signature)
        warmup_start = signature["continuation"]["parent_optimizer_lr"]
        if args.resume is None:
            model.module.load_state_dict(source["model_state_dict"], strict=True)
            optimizer.load_state_dict(source["optimizer_state_dict"])
        del source
    if args.resume:
        resume_path = latest_path if args.resume == "latest" else Path(args.resume)
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        check_resume_signature(saved["signature"], signature)
        model.module.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        state = saved["cursor"]
        del saved
        if not (0 <= state["updates"] <= total and 0 <= state["rows"] <= len(data)):
            raise ValueError("Checkpoint cursor is outside the one-epoch budget")
        if state["updates"] == total and state["rows"] != len(data):
            raise ValueError("Completed checkpoint has incomplete coverage")

    def status(name, **extra):
        if rank == 0:
            atomic_json(args.run_dir / "run_status.json", {
                "status": name, "time": now(), "pid": os.getpid(), "world_size": world,
                "total_updates": total, "train_rows": len(data), "epoch_limit": 1,
                "token_budget_per_gpu": args.token_budget, **state, **extra,
            })

    def checkpoint(reason):
        if rank == 0:
            atomic_checkpoint(latest_path, {
                "format_version": 1, "reason": reason, "saved_utc": now(), "signature": signature,
                "cursor": dict(state), "model_config": MODEL_CONFIG, "model_state_dict": model.module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            })
        dist.barrier()

    if rank == 0:
        atomic_json(args.run_dir / "run_metadata.json", {
            **signature, "world_size": world, "epochs": 1, "gradient_accumulation": 1,
            "activation_checkpointing": False, "precision": "BF16 autocast, FP32 parameters and AdamW state",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "initialization": "previous epoch weights and AdamW" if args.continue_from else "random from scratch",
            "warmup_start_lr": warmup_start,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "validation_split": val_split, "validation_rows": selected.tolist(),
            "loss": "global mean next-token CE, masked overlap excluded",
        })
        event = "resumed" if args.resume else "continued" if args.continue_from else "started"
        emit(args.run_dir, {"event": event, "total_updates": total, **state})
    status("running")
    model.train()
    window_start = time.perf_counter()
    window_counts = np.zeros(3, dtype=np.int64)
    window_updates = 0
    loss_window = torch.zeros((), dtype=torch.float64, device=device)
    for step in range(state["updates"], total):
        if args.max_updates is not None and state["updates"] >= args.max_updates:
            break
        rows = plan.rows(step, rank)
        batch, local_counts = read_batch(data, rows, args.token_budget)
        counts = torch.tensor((*local_counts, int(stopping())), dtype=torch.int64, device=device)
        dist.all_reduce(counts)
        global_rows, global_inputs, global_targets, stop = counts.tolist()
        if stop:
            checkpoint("signal")
            status("stopped_by_signal")
            return
        if global_targets <= 0:
            raise ValueError(f"Update {step + 1} has no eligible targets")
        lr = learning_rate(step, total, args.warmup_updates, args.peak_lr, args.min_lr, warmup_start)
        loss_sum, grad = update(model, optimizer, batch, lr, global_targets, world, device)
        loss_window += loss_sum.double()
        state["updates"] = step + 1
        state["rows"] += global_rows
        state["input_tokens"] += global_inputs
        state["prediction_tokens"] += global_targets
        window_counts += (global_rows, global_inputs, global_targets)
        window_updates += 1
        final_update = state["updates"] == total
        if final_update and state["rows"] != len(data):
            raise ValueError("Training plan did not visit the expected number of rows in one epoch")
        limited = args.max_updates is not None and state["updates"] >= args.max_updates
        if step < 3 or state["updates"] % args.log_every == 0 or final_update or limited:
            dist.all_reduce(loss_window)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - window_start
            peaks = torch.tensor([
                torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device),
            ], dtype=torch.int64, device=device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            if rank == 0:
                metrics = {
                    "event": "train", **state, "epoch_progress": state["rows"] / len(data), "lr": lr,
                    "ce": float(loss_window) / int(window_counts[2]), "gradient_norm_before_clip": float(grad),
                    "window_seconds": elapsed, "window_updates": window_updates,
                    "input_tokens_per_second": int(window_counts[1]) / elapsed,
                    "prediction_tokens_per_second": int(window_counts[2]) / elapsed,
                    "peak_allocated_bytes": int(peaks[0]), "peak_reserved_bytes": int(peaks[1]),
                    "latest_global_input_tokens": global_inputs, "latest_global_prediction_tokens": global_targets,
                }
                emit(args.run_dir, metrics)
                status("running", latest_metrics=metrics)
            loss_window.zero_()
            window_counts.fill(0)
            window_updates = 0
            window_start = time.perf_counter()

        if state["updates"] % args.validate_every == 0 or final_update:
            status("validating")
            validation = evaluate(model.module, val_data, selected, args.token_budget, rank, world, device)
            if rank == 0:
                emit(args.run_dir, {"event": "validation", "updates": state["updates"], **validation})
            if state["best_validation_ce"] is None or validation["ce"] < state["best_validation_ce"]:
                state["best_validation_ce"] = validation["ce"]
                if rank == 0:
                    atomic_checkpoint(args.run_dir / "best.pt", {
                        "format_version": 1, "signature": signature, "model_config": MODEL_CONFIG,
                        "model_state_dict": model.module.state_dict(), "updates": state["updates"],
                        "validation": validation,
                    })
            dist.barrier()
            status("running", validation=validation)
            if not window_updates:
                window_start = time.perf_counter()
        if state["updates"] % args.save_every == 0 or final_update or limited:
            checkpoint("epoch" if final_update else "update_limit" if limited else "periodic")
            if not window_updates:
                window_start = time.perf_counter()
        if limited:
            break

    result = "complete" if state["updates"] == total else "stopped_at_update_limit"
    status(result)
    if rank == 0:
        emit(args.run_dir, {"event": result, **state})


def main():
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 4:
        raise ValueError("Launch with torchrun --standalone --nproc_per_node=4")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        if not args.benchmark_steps and not args.resume and any(
            (args.run_dir / name).is_file() for name in ("latest.pt", "best.pt")
        ):
            raise FileExistsError("This run already has a checkpoint. Use --resume or a fresh run directory")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        data = ProteinDataset(args.data_dir, "train")
        module = MolecularCausalLM(**MODEL_CONFIG).to(device)
        model = DDP(module, device_ids=[local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        matrices = [parameter for parameter in module.parameters() if parameter.ndim >= 2]
        vectors = [parameter for parameter in module.parameters() if parameter.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": matrices, "weight_decay": 0.05}, {"params": vectors, "weight_decay": 0.0}],
            lr=args.peak_lr, betas=(0.9, 0.95), fused=True,
        )
        if args.benchmark_steps:
            benchmark(args, model, optimizer, data, rank, world, device)
        else:
            train(args, model, optimizer, data, rank, world, device, lambda: stop_requested)
        dist.barrier()
    except BaseException as error:
        record = {"status": "failed", "time": now(), "rank": rank,
                  "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
        atomic_json(args.run_dir / f"failure_rank{rank}.json", record)
        if rank == 0:
            atomic_json(args.run_dir / "run_status.json", record)
        raise
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
