"""Warm-start bidirectional MLM on the existing packed UniRef50 splits."""

from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from molecular_masked_model import MolecularMaskedLM
from protein_masked_batches import (
    MASK, MASKING_SCHEME_VERSION, VARIABLE_MASKING_SCHEME_VERSION, ProteinMaskedDataset,
)
from protein_packed_batches import benchmark_rows, make_training_plan
from train_chemfacet_protein import (
    MODEL_CONFIG, atomic_checkpoint, atomic_json, data_signature, emit,
    learning_rate, now, to_device, update, validation_batches,
)


PEAK_LR = 1e-4
MIN_LR = 1e-5
WARMUP = 1000
EVAL_EVERY = 1000
LOG_EVERY = 10
PREVIOUS_TRAINER_SHA256 = {
    "1fc6eb54fd7233d766cf595d08f61ed511b9abcc2f5794b4d93700832d8df2f5",
    "90826472ea241524f841a744ac093c03e7d5b800783cf33c4b4abf42221c02c8",
    "442279d3d83f8777fabf45861853450b44a99efe8e0942f2afbce8de1750fa3c",
    "b1b9a0255815a7a1af20ffc1ee08ccb731e125e11cfde54d71d196b335a6ef7a",
}
FIXED_MASK_DATASET_SHA256 = "0b5664ddfb9fba7e385defd922c4618887d54c4c7ae8fdd38d8a9d70700a6e76"
_PRIOR_MASK_DATASET_SHA256 = "7c64133b4def007205a894d5f1be76c36f2f1f60a274ff24a3fed65d51376fbd"
_PRIOR_PACKING_SHA256 = "4118fb43d812a98426d389f0f4398624a3ab247cad98b0a717e01d04fa3ad04d"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-checkpoint", type=Path, help="Warm-start from AR weights")
    source.add_argument("--continue-from", type=Path, help="Continue from a completed MLM latest checkpoint")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--max-context", type=int, default=MODEL_CONFIG["max_context"])
    parser.add_argument("--reference-data-dir", type=Path, help="Keep the previous chunked validation protocol")
    parser.add_argument("--mask-probability", type=float, default=0.15, help="Fixed validation mask probability")
    parser.add_argument("--train-mask-range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        help="Draw a uniform training mask probability per sequence and epoch")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--start-lr", type=float, help="Expected LR stored in the continuation optimizer")
    parser.add_argument("--peak-lr", type=float, default=PEAK_LR)
    parser.add_argument("--min-lr", type=float, default=MIN_LR)
    parser.add_argument("--warmup-updates", type=int, default=WARMUP)
    parser.add_argument("--activation-checkpointing", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark-steps", type=int, default=0)
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 2 <= args.max_context <= min(args.token_budget, np.iinfo(np.uint16).max):
        parser.error("Specify at least one epoch and a token budget that fits the longest sequence")
    if args.reference_data_dir is not None:
        if args.continue_from is None or args.data_dir.resolve() == args.reference_data_dir.resolve():
            parser.error("Full-length continuation needs a distinct reference dataset and a parent checkpoint")
    elif args.max_context != MODEL_CONFIG["max_context"]:
        parser.error("A context extension requires the original reference dataset")
    args.model_config = {**MODEL_CONFIG, "max_context": args.max_context}
    if not 0 < args.mask_probability <= 1 or min(args.seed, args.benchmark_steps) < 0:
        parser.error("Invalid mask probability, seed or benchmark step count")
    if args.train_mask_range is not None:
        low, high = args.train_mask_range
        if not 0 < low < high <= 1:
            parser.error("Require 0 < LOW < HIGH <= 1 for --train-mask-range")
    if not 0 < args.min_lr <= args.peak_lr or args.warmup_updates < 0:
        parser.error("Invalid learning rate range or warmup count")
    if args.continue_from is not None:
        if args.continue_from.resolve().parent == args.run_dir.resolve() or args.benchmark_steps:
            parser.error("A continuation requires a new run directory and a training launch")
        if args.start_lr is None or not 0 < args.start_lr <= args.peak_lr or args.warmup_updates < 2:
            parser.error("A continuation requires an expected starting LR and at least two warmup updates")
    elif args.start_lr is not None:
        parser.error("--start-lr is only used with --continue-from")
    return args


def pack(data, rows, args, epoch):
    batch = data.pack(rows, mask_seed=args.seed, epoch=epoch, mask_probability=args.mask_probability,
                      mask_probability_range=args.train_mask_range if epoch is not None else None)
    ids, _, _, maximum, labels = batch
    if len(ids) > args.token_budget or maximum > args.max_context:
        raise ValueError(f"Batch exceeds physical budget: {len(ids)} tokens, max length {maximum}")
    return batch, (len(rows), len(ids) if len(rows) else 0, np.count_nonzero(labels != -100))


@torch.inference_mode()
def evaluate(module, data, rows, args, rank, world, device, token_budget):
    module.eval()
    start = time.monotonic()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    local_rows = rows[rank::world]
    for lo in range(0, len(local_rows), 256):
        for chunk in validation_batches(data, local_rows[lo:lo + 256], token_budget):
            batch, (examples, _, targets) = pack(data, chunk, args, None)
            ids, positions, offsets, maximum, labels = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = module(ids, positions, offsets, maximum)
            totals[0] += F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
            totals[1] += (logits.argmax(-1) == labels).sum()
            totals[2] += targets
            totals[3] += examples
    dist.all_reduce(totals)
    loss, correct, targets, seen = totals.tolist()
    module.train()
    if seen != len(rows) or not targets or not math.isfinite(loss):
        raise ValueError("Invalid MLM validation coverage or loss")
    ce = loss / targets
    return {"ce": ce, "perplexity": math.exp(ce), "masked_accuracy": correct / targets,
            "rows": int(seen), "prediction_tokens": int(targets), "seconds": time.monotonic() - start}


def benchmark(args, model, optimizer, data, rank, world, device):
    records = []
    for step in range(args.benchmark_steps):
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        start = time.monotonic()
        rows = benchmark_rows(data, args.token_budget, rank, world, step, args.benchmark_steps, args.seed)
        batch, (_, tokens, targets) = pack(data, rows, args, 0)
        counts = torch.tensor([tokens, targets], dtype=torch.int64, device=device)
        dist.all_reduce(counts)
        total_tokens, total_targets = counts.tolist()
        if not total_targets:
            raise ValueError("An MLM benchmark batch has no masked targets on any rank")
        loss, _ = update(model, optimizer, batch, args.peak_lr, total_targets, world, device)
        dist.all_reduce(loss)
        torch.cuda.synchronize(device)
        peaks = torch.tensor([time.monotonic() - start, batch[3], torch.cuda.max_memory_allocated(device),
                              torch.cuda.max_memory_reserved(device)], dtype=torch.float64, device=device)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        seconds, longest, allocated, reserved = peaks.tolist()
        record = {"event": "benchmark_step", "step": step + 1, "input_tokens": total_tokens,
                  "prediction_tokens": total_targets, "ce": float(loss) / total_targets,
                  "input_tokens_per_second": total_tokens / seconds, "seconds": seconds,
                  "max_length": int(longest), "peak_allocated_bytes": int(allocated),
                  "peak_reserved_bytes": int(reserved)}
        records.append(record)
        if rank == 0:
            emit(args.run_dir, record)
    if rank == 0:
        atomic_json(args.run_dir / "benchmark.json", {"status": "complete", "world_size": world,
                    "token_budget_per_gpu": args.token_budget, "observations": records})


def check_resume_signature(saved, current):
    trainer = Path(__file__).name
    batches = "protein_masked_batches.py"
    # These earlier revisions used the same fixed masking and optimizer semantics.
    saved_sources = dict(saved["source_sha256"])
    if saved_sources.get(trainer) in PREVIOUS_TRAINER_SHA256:
        saved_sources[trainer] = current["source_sha256"][trainer]
    if saved_sources.get(batches) in (FIXED_MASK_DATASET_SHA256, _PRIOR_MASK_DATASET_SHA256):
        saved_sources[batches] = current["source_sha256"][batches]
    packing = "protein_packed_batches.py"
    if saved_sources.get(packing) == _PRIOR_PACKING_SHA256:
        saved_sources[packing] = current["source_sha256"][packing]
    saved = {**saved, "source_sha256": saved_sources}
    # Rematerialization only affects runtime memory and compute. This model has no dropout.
    if saved["activation_checkpointing"] and not current["activation_checkpointing"]:
        saved = {**saved, "activation_checkpointing": False}
    if saved != current:
        raise ValueError("Checkpoint data, code, or run settings differ from this launch")


def load_continuation(args):
    path = args.continue_from.resolve()
    before = path.stat()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("The continuation checkpoint changed while loading")
    signature, cursor = checkpoint["signature"], checkpoint["cursor"]
    prior = signature.get("continuation", {})
    optimizer = checkpoint["optimizer_state_dict"]
    checkpoint_config = checkpoint["model_config"]
    expected_config = args.model_config
    if args.reference_data_dir is not None:
        if checkpoint_config["max_context"] >= args.max_context:
            raise ValueError("The requested context must extend the parent context")
        expected_config = {**expected_config, "max_context": checkpoint_config["max_context"]}
    if (
        checkpoint["reason"] != "epoch" or cursor["updates"] != signature["total_updates"]
        or cursor["rows"] != signature["train_rows"] * signature["epochs"]
        or checkpoint_config != expected_config or not optimizer["state"]
    ):
        raise ValueError("The continuation source must be a completed MLM run with AdamW state")
    completed_updates = prior.get("updates_before_phase", 0) + cursor["updates"]
    if any(int(state["step"]) != completed_updates for state in optimizer["state"].values()):
        raise ValueError("Optimizer update indices disagree with the continuation cursor")
    if any(not math.isclose(float(group["lr"]), args.start_lr) for group in optimizer["param_groups"]):
        raise ValueError("The requested starting LR differs from the saved AdamW LR")
    return checkpoint, {
        "checkpoint": str(path), "bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
        "epochs_before_phase": prior.get("epochs_before_phase", 0) + signature["epochs"],
        "updates_before_phase": completed_updates, "start_lr": args.start_lr,
    }


def check_full_length_data(args, parent_signature):
    reference = args.reference_data_dir.resolve()
    reference_manifest = (reference / "manifest.json").read_bytes()
    if (
        str(reference) != parent_signature["data_dir"]
        or hashlib.sha256(reference_manifest).hexdigest() != parent_signature["data_manifest_sha256"]
        or {**data_signature(reference, "train"), **data_signature(reference, "val")} != parent_signature["data_files"]
    ):
        raise ValueError("The reference dataset differs from the parent training data")
    original = json.loads(reference_manifest)
    full = json.loads((args.data_dir / "manifest.json").read_bytes())
    for key in ("input", "split_policy", "token_ids"):
        if full[key] != original[key]:
            raise ValueError(f"Full-length data provenance differs in {key}")
    for name in ("train", "val", "test"):
        before, after = original["splits"][name], full["splits"][name]
        if any(before[key] != after[key] for key in ("sequences", "residues", "sequence_length_max")):
            raise ValueError(f"The full-length {name} split differs from the original split")
        if after["chunks"] != after["sequences"] or after["stored_tokens"] != after["residues"] + 2 * after["sequences"]:
            raise ValueError(f"The full-length {name} split must store one entry per sequence")
    return {
        "reference_data_dir": str(reference),
        "reference_data_manifest_sha256": parent_signature["data_manifest_sha256"],
        "reference_data_files": parent_signature["data_files"],
        "reference_validation_token_budget": parent_signature["token_budget_per_gpu"],
    }


def train(args, model, optimizer, data, rank, world, device, stopping):
    run_dir = args.run_dir
    if rank == 0:
        atomic_json(run_dir / "run_status.json", {"status": "preparing_batch_plans", "time": now()})
    continuation = parent_signature = None
    if args.continue_from is not None:
        source, continuation = load_continuation(args)
        parent_signature = source["signature"]
        if not args.resume:
            model.module.load_state_dict(source["model_state_dict"], strict=True)
            optimizer.load_state_dict(source["optimizer_state_dict"])
        del source
    reference = check_full_length_data(args, parent_signature) if args.reference_data_dir is not None else {}
    epoch_offset = continuation["epochs_before_phase"] if continuation else 0
    epoch_seeds = np.random.SeedSequence(args.seed).generate_state(epoch_offset + args.epochs)[epoch_offset:]
    plans = [make_training_plan(data, args.token_budget, world, int(seed)) for seed in epoch_seeds]
    epoch_updates = [len(plan) for plan in plans]
    ends = np.cumsum([0, *epoch_updates]).tolist()
    total_updates = ends[-1]
    validation_budget = reference.get("reference_validation_token_budget", args.token_budget)
    val = ProteinMaskedDataset(args.reference_data_dir or args.data_dir, "val")
    if reference:
        from protein_long_eval import evaluate_long_context
        full_val = ProteinMaskedDataset(args.data_dir, "val", max_context=args.max_context)
    full_rows = np.arange(len(val))
    subset = np.sort(np.random.default_rng(np.random.SeedSequence([args.seed, 1])).choice(
        len(val), size=min(len(val), 10000), replace=False))
    source_dir = Path(__file__).resolve().parent
    source_files = (Path(__file__).name, "train_chemfacet_protein.py", "protein_packed_batches.py",
                    "protein_masked_batches.py", "molecular_masked_model.py")
    if reference:
        source_files += ("protein_long_eval.py",)
    init_path = args.continue_from or args.init_checkpoint
    init = init_path.stat()
    signature = {
        "model_config": args.model_config, "objective": "bidirectional pure-MASK reconstruction",
        "world_size": world, "epochs": args.epochs, "seed": args.seed, "train_rows": len(data),
        "epoch_updates": epoch_updates, "total_updates": total_updates,
        "data_dir": str(args.data_dir.resolve()),
        "data_manifest_sha256": hashlib.sha256((args.data_dir / "manifest.json").read_bytes()).hexdigest(),
        "data_files": {**data_signature(args.data_dir, "train"), **data_signature(args.data_dir, "val")},
        "source_sha256": {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                          for name in source_files},
        "token_budget_per_gpu": args.token_budget, "gradient_accumulation": 1,
        "activation_checkpointing": args.activation_checkpointing,
        "mask_probability": args.mask_probability, "mask_token_id": MASK, "mask_scheme": MASKING_SCHEME_VERSION,
        "peak_lr": args.peak_lr, "min_lr": args.min_lr, "warmup_updates": args.warmup_updates,
        "adamw": {"betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.05, "gradient_clip_norm": 1.0},
        "validation_every": EVAL_EVERY, "validation_subset_rows": len(subset),
        "init_checkpoint": {"path": str(init_path.resolve()), "bytes": init.st_size,
                            "mtime_ns": init.st_mtime_ns},
    }
    signature.update(reference)
    if args.train_mask_range is not None:
        signature["train_mask_probability_range"] = list(args.train_mask_range)
        signature["train_mask_scheme"] = VARIABLE_MASKING_SCHEME_VERSION
    if continuation is not None:
        for key in ("model_config", "objective", "world_size", "seed", "train_rows", "data_dir",
                    "data_manifest_sha256", "data_files", "token_budget_per_gpu", "gradient_accumulation",
                    "mask_probability", "mask_token_id", "mask_scheme", "adamw", "validation_subset_rows"):
            if reference and key in ("model_config", "train_rows", "data_dir", "data_manifest_sha256",
                                     "data_files", "token_budget_per_gpu"):
                continue
            if parent_signature[key] != signature[key]:
                raise ValueError(f"The continuation differs from the source in {key}")
        if args.warmup_updates >= total_updates:
            raise ValueError("The continuation phase must include a decay period")
        signature["continuation"] = continuation
    latest = run_dir / "latest.pt"
    state = {"updates": 0, "rows": 0, "input_tokens": 0, "prediction_tokens": 0, "best_validation_ce": None}
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        check_resume_signature(saved["signature"], signature)
        if rank == 0 and saved["signature"]["activation_checkpointing"] != args.activation_checkpointing:
            emit(run_dir, {"event": "activation_checkpointing_disabled", "updates": saved["cursor"]["updates"]})
        model.module.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        state = saved["cursor"]
        del saved
        if not 0 <= state["updates"] <= total_updates:
            raise ValueError("Invalid checkpoint update index")

    def status(name, **details):
        if rank == 0:
            atomic_json(run_dir / "run_status.json", {"status": name, "time": now(), "world_size": world,
                        "epoch_limit": args.epochs, "total_updates": total_updates,
                        "train_rows_per_epoch": len(data), **state, **details})

    def save(reason, filename=latest, **extra):
        if rank == 0:
            record = {"format_version": 1, "reason": reason, "saved_utc": now(), "signature": signature,
                      "cursor": dict(state), "model_config": args.model_config,
                      "model_state_dict": model.module.state_dict(), **extra}
            if filename == latest:
                record["optimizer_state_dict"] = optimizer.state_dict()
            atomic_checkpoint(filename, record)
        dist.barrier()

    def validate(scope, rows):
        status("validating", validation_scope=scope)
        result = evaluate(model.module, val, rows, args, rank, world, device, validation_budget)
        if rank == 0:
            emit(run_dir, {"event": "validation", "scope": scope, "updates": state["updates"], **result})
        if scope == "subset" and (state["updates"] or continuation is not None) and (
            state["best_validation_ce"] is None or result["ce"] < state["best_validation_ce"]
        ):
            state["best_validation_ce"] = result["ce"]
            save("best", run_dir / "best.pt", updates=state["updates"], validation=result)
        return result

    def validate_long_context():
        status("validating", validation_scope="long_context")
        result = evaluate_long_context(model.module, full_val, val, args, rank, world, device)
        if rank == 0:
            emit(run_dir, {"event": "validation", "scope": "long_context", "updates": state["updates"], **result})

    if rank == 0:
        atomic_json(run_dir / "run_metadata.json", {**signature,
                    "precision": "BF16 autocast with FP32 parameters and optimizer states",
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "validation_rows": subset.tolist(), "full_validation_each_epoch": True,
                    "test_usage": "held out", "initialization": (
                        "previous MLM weights and AdamW" if continuation else "strict AR weights and fresh AdamW")})
        event = "resumed" if args.resume else "continued" if continuation else "started"
        emit(run_dir, {"event": event, "total_updates": total_updates, **state})
    if not args.resume:
        validate("subset", subset)
        if reference:
            validate_long_context()
    for epoch, plan in enumerate(plans):
        if state["updates"] >= ends[epoch + 1]:
            continue
        start = time.monotonic()
        loss_window = torch.zeros((), dtype=torch.float64, device=device)
        window_inputs = window_targets = window_steps = 0
        status("running", epoch=epoch + 1)
        for step in range(state["updates"] - ends[epoch], len(plan)):
            rows = plan.rows(step, rank)
            batch, counts = pack(data, rows, args, epoch + epoch_offset)
            global_counts = torch.tensor([*counts, int(stopping())], dtype=torch.int64, device=device)
            dist.all_reduce(global_counts)
            seen, inputs, targets, stop = global_counts.tolist()
            if stop:
                save("signal")
                status("stopped_by_signal", epoch=epoch + 1)
                return
            if not targets:
                raise ValueError("An MLM training update has no masked targets on any rank")
            lr = learning_rate(state["updates"], total_updates, args.warmup_updates,
                               args.peak_lr, args.min_lr, warmup_start=args.start_lr)
            loss, grad = update(model, optimizer, batch, lr, targets, world, device)
            state["updates"] += 1
            state["rows"] += seen
            state["input_tokens"] += inputs
            state["prediction_tokens"] += targets
            loss_window += loss.double()
            window_inputs += inputs
            window_targets += targets
            window_steps += 1
            epoch_end = step + 1 == len(plan)
            if epoch_end and state["rows"] != (epoch + 1) * len(data):
                raise ValueError("The MLM plan did not visit every training row exactly once per epoch")
            if state["updates"] <= 3 or state["updates"] % LOG_EVERY == 0 or epoch_end:
                dist.all_reduce(loss_window)
                elapsed = time.monotonic() - start
                if rank == 0:
                    metrics = {"event": "train", "epoch": epoch + 1, "epoch_updates": step + 1,
                               **state, "lr": lr, "ce": float(loss_window) / window_targets,
                               "gradient_norm_before_clip": float(grad), "window_updates": window_steps,
                               "window_seconds": elapsed, "input_tokens_per_second": window_inputs / elapsed}
                    emit(run_dir, metrics)
                    status("running", epoch=epoch + 1, latest_metrics=metrics)
                loss_window.zero_()
                window_inputs = window_targets = window_steps = 0
                start = time.monotonic()
            if epoch_end or state["updates"] % EVAL_EVERY == 0:
                validate("subset", subset)
                if epoch_end:
                    validate("full", full_rows)
                save("epoch" if epoch_end else "periodic")
                start = time.monotonic()

    if reference:
        validate_long_context()
    status("complete", epoch=args.epochs)
    if rank == 0:
        emit(run_dir, {"event": "complete", **state})


def main():
    args = parse_args()
    rank, local_rank, world = (int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.run_dir / "latest.pt").is_file():
        raise FileExistsError("Use --resume or a new run directory")
    torch.set_num_threads(4)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    stop_requested = False

    def stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        torch.manual_seed(args.seed)
        data = ProteinMaskedDataset(args.data_dir, max_context=args.max_context)
        module = MolecularMaskedLM(**args.model_config, activation_checkpointing=args.activation_checkpointing)
        if not args.resume and args.init_checkpoint is not None:
            source = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
            if source["model_config"] != args.model_config:
                raise ValueError("The AR checkpoint architecture differs from the MLM encoder")
            module.load_state_dict(source["model_state_dict"], strict=True)
            del source
        module.to(device)
        matrices = [p for p in module.parameters() if p.ndim >= 2]
        vectors = [p for p in module.parameters() if p.ndim < 2]
        optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.05},
                                      {"params": vectors, "weight_decay": 0.0}],
                                      lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
        model = DDP(module, device_ids=[local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        if args.benchmark_steps:
            benchmark(args, model, optimizer, data, rank, world, device)
        else:
            train(args, model, optimizer, data, rank, world, device, lambda: stop_requested)
    except BaseException as error:
        record = {"status": "failed", "time": now(), "rank": rank, "error": str(error),
                  "traceback": traceback.format_exc()}
        atomic_json(args.run_dir / f"failure_rank{rank}.json", record)
        if rank == 0:
            atomic_json(args.run_dir / "run_status.json", record)
        raise
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
