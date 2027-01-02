"""Four-device training for ChemFacet Fold."""

from pathlib import Path
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager
import argparse, json, time, os, random, math
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from fold_model import Fold, S_CKPT, H_CKPT, FRAME, MODEL_NAME
from fold_optimizer import make_optimizer, set_lr, optimizer_report, validate_optimizer_state
from gate_stats import GateMonitor
from fold_data import device_batch
from optimized import TrainingCorpus as Corpus, OPTIONS, enable
import fast_loss as fl
from plan import BASE, PLANS, SEED, WORLD, BUDGET, sha, save
from preflight import smoke


def run_signature(plan):
    return dict(
        name=MODEL_NAME,
        mix_layout="channel_13x768",
        seed=SEED,
        plan=plan,
        seq=str(S_CKPT),
        structure=str(H_CKPT),
        lr=[1e-6, 1e-5, 1e-6],
        new_lr_multiplier=10,
        warmup=5000,
        optimizer="muon_match_rms_adamw+adamw",
        gr_rank=64,
        time_width=256,
        modulation_sites=25,
        noise=16,
        ema=0.999,
        world=WORLD,
        budget=BUDGET,
        activation_checkpointing=False,
        frame=FRAME,
        initialization=sha(BASE / "init.sha256"),
        code={p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
    )


def check_signature(ck, expected):
    if ck.get("version") != 1 or ck.get("signature") != expected:
        raise ValueError("Incompatible Fold checkpoint, data, optimizer or source files")


def emit(kind, **v):
    if rank:
        return
    event = dict(time=datetime.now(timezone.utc).isoformat(), event=kind, **v)
    line = json.dumps(event, allow_nan=False, ensure_ascii=False)
    print(line, flush=True)
    with open(metrics, "a") as f:
        f.write(line + "\n")
    save(status, event)


def link(src, dst):
    tmp = dst.with_suffix(".lnk")
    if tmp.exists():
        tmp.unlink()
    os.link(src, tmp)
    os.replace(tmp, dst)


def save_weights(path, model, opt, ema, state):
    tmp = path.with_suffix(".writing")
    spec = {
        "version": 1,
        "signature": signature,
        "state": state,
        "model": model.state_dict(),
        "optim": opt.state_dict(),
        "ema": {n: x for (n, p), x in zip(trainable(model), ema, strict=True)},
    }
    with open(tmp, "wb") as fp:
        torch.save(spec, fp)
        fp.flush()
        os.fsync(fp.fileno())
    if path.exists() and path.name == "latest.pt":
        link(path, path.with_name("previous.pt"))
    os.replace(tmp, path)


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def restore(path, model, opt, ema, expected=None):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check_signature(ck, signature)
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["optim"])
    train = trainable(model)
    assert len(ck["ema"]) == len(ema) == len(train)
    for (key, p), val in zip(train, ema, strict=True):
        val.copy_(ck["ema"][key])
    if expected is not None:
        assert ck["state"] == expected
    validate_optimizer_state(model, opt, ck["state"]["updates"])
    return ck["state"]


@contextmanager
def use_ema(params, ema):
    # Keep parameter locations unchanged for DDP, temporarily expose moving averages.
    backup = [p.detach().clone() for p in params]
    try:
        torch._foreach_copy_(params, ema)
        yield
    finally:
        torch._foreach_copy_(params, backup)


@torch.no_grad()
def evaluate(model, params, ema, data, device, step):
    model.eval()
    results = {}
    monitor = GateMonitor(device)
    with use_ema(params, ema):
        for source in ("old", "new", "pdb"):
            stats = torch.zeros(3, device=device, dtype=torch.float64)
            # In preflight, fewer workers can cover all four validation partitions.
            for partition in range(rank, WORLD, dist.get_world_size()):
                for j, raw in enumerate(data.validation(source, partition)):
                    torch.cuda.manual_seed(SEED + 321000 + 10000 * partition + j)
                    b = device_batch(raw, device)
                    prep = fl.prepare(b)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(b, prep["xt"], prep["t"], gate_probe=monitor.for_batch(b["ix"]))
                    fm, ld = fl.loss(pred, prep, b)
                    n = len(b["lengths"])
                    stats[:2] += torch.stack([fm, ld]) * n
                    stats[2] += n
                    del pred, prep, b
            dist.all_reduce(stats)
            a, b, c = stats.tolist()
            assert c == len(data.valid[source]) and math.isfinite(a + b)
            results[source] = {"n": int(c), "fm": a / c, "lddt_loss": b / c, "loss": (a + b) / c}
    rates = monitor.report()
    if rank == 0:
        save(BASE / "logs" / f"{prefix}_gates_{step:06}.json", rates)
    model.train()
    score = (
        0.9
        * sum(results[k]["loss"] * results[k]["n"] for k in ["old", "new"])
        / sum(results[k]["n"] for k in ["old", "new"])
        + 0.1 * results["pdb"]["loss"]
    )
    return results, score


def train_step(ddp, params, opt, ema, raw, step, total, device):
    torch.cuda.manual_seed(SEED + step * WORLD + rank)
    group_lr = set_lr(opt, step, total)
    b = device_batch(raw, device)
    bs = len(b["lengths"])
    n = torch.tensor(float(bs), device=device)
    dist.all_reduce(n)
    opt.zero_grad(set_to_none=True)
    prep = fl.prepare(b)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = ddp(b, prep["xt"], prep["t"])
    fm, ld = fl.loss(v, prep, b)
    loss = (fm + ld) * (bs * dist.get_world_size() / n)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=True)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("nonfinite loss")
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema, params, 0.001)
    stats = torch.tensor(
        [0, 0, bs, len(b["seq"]), b["pdbtokens"], len(b["labels"]), 0, 1],
        device=device,
        dtype=torch.float64,
    )
    stats[0] = fm.detach() * bs
    stats[1] = ld.detach() * bs
    stats[6] = grad
    return stats, group_lr


def stats_log(stats, ts):
    peak = torch.tensor(
        [torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
        device=stats.device,
    )
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    dist.all_reduce(stats)
    fm, ld, n, res, pdb, phys, grad, k = stats.tolist()
    dt = time.monotonic() - ts
    return dict(
        fm=fm / n,
        lddt_loss=ld / n,
        loss=(fm + ld) / n,
        grad_norm=grad / k,
        residues_s=round(res / dt),
        tokens_s=round(phys / dt),
        pdb_fraction=pdb / res,
        avg_batch_structures=round(n * dist.get_world_size() / k, 2),
        avg_gpu_tokens=round(phys / k, 2),
        sec_per_step=round(dt * dist.get_world_size() / k, 4),
        peak_allocated_gib=peak[0].item(),
        peak_reserved_gib=peak[1].item(),
    )


def run(model, ddp, opt, params, ema, device, args, plan):
    data = Corpus()
    total = plan["steps"]
    latest = BASE / "latest.pt"
    state = dict(updates=0, next_epoch=1, next_offset=0, best=None)
    if args.resume:
        state = restore(latest, model, opt, ema)
        dist.barrier()
        emit("resumed", frame=FRAME, optimizer_states=len(opt.state), ema_tensors=len(ema),
             execution=OPTIONS, world=dist.get_world_size(), **state)
    elif latest.exists():
        raise ValueError("Existing model, use --resume")
    if state["updates"] == 0:
        emit("baseline_start", steps=total, parameters=model.sizes())
        validation, score = evaluate(model, params, ema, data, device, state["updates"])
        emit("baseline", validation=validation, score=score, updates=0)
    emit(
        "training_started",
        **state,
        total_steps=total,
        world=WORLD,
        token_budget=BUDGET,
        epoch_steps=[p["steps"] for p in plan["epochs"]],
        copies=1,
        ema_decay=0.999,
        frame=FRAME,
    )
    for ep in range(state["next_epoch"], len(plan["epochs"]) + 1):
        start = state["next_offset"]
        end = plan["epochs"][ep - 1]["steps"]
        assert state["updates"] == sum(x["steps"] for x in plan["epochs"][: ep - 1]) + start
        data.open(ep)
        aggregate = torch.zeros(8, dtype=torch.float64, device=device)
        t0 = time.monotonic()
        for i, raw in enumerate(data.stream(ep, start, end, rank), start + 1):
            step = state["updates"] + 1
            stats, lrs = train_step(ddp, params, opt, ema, raw, step, total, device)
            aggregate.add_(stats)
            state.update(updates=step, next_epoch=ep, next_offset=i)
            if i == end or i == start + 1 or step % 50 == 0 or step in (2, 3, 5, 10, 20):
                report = stats_log(aggregate, t0)
                emit(
                    "train",
                    epoch=ep,
                    step=i,
                    steps_in_epoch=end,
                    updates=step,
                    total_updates=total,
                    lr_structure=lrs[0],
                    lr_new=lrs[1],
                    frame=FRAME,
                    **report,
                )
                aggregate.zero_()
                t0 = time.monotonic()
            validate = step % 5000 == 0 or i == end
            if validate:
                opt.zero_grad(set_to_none=True)
                validation, score = evaluate(model, params, ema, data, device, state["updates"])
                is_best = state["best"] is None or score < state["best"]
                if is_best:
                    state.update(best=score, best_step=step)
                emit(
                    "validation",
                    updates=step,
                    epoch=ep,
                    frame=FRAME,
                    validation=validation,
                    score=score,
                    best=state["best"],
                )
            if i == end:
                state.update(next_epoch=ep + 1, next_offset=0)
            if validate or step % 1000 == 0 or step in (10, 100, 500):
                if rank == 0:
                    save_weights(latest, model, opt, ema, state)
                    if validate and is_best:
                        link(latest, BASE / "best.pt")
                    if i == end:
                        link(latest, BASE / f"epoch{ep}.pt")
                    emit("epoch_complete" if i == end else "checkpoint", epoch=ep, **state)
                dist.barrier()
                t0 = time.monotonic()
    assert state["updates"] == total
    emit("complete", **state, epochs=len(plan["epochs"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not __debug__ or (args.preflight and args.resume):
        raise ValueError("Enable assertions and pick one mode")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    if dist.get_rank() != rank or dist.get_world_size() not in (
        (1, 2, 4) if args.preflight else (WORLD,)
    ):
        raise RuntimeError("Expected local single-node Fold workers")
    try:
        prefix = "preflight" if args.preflight else "train"
        metrics = BASE / "logs" / f"{prefix}.jsonl"
        status = BASE / f"{prefix}_status.json"
        plan = json.loads((PLANS / "ready.json").read_text())
        signature = run_signature(plan)
        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("high")
        model = enable(Fold().to(device).train())
        params = [p for p in model.parameters() if p.requires_grad]
        ddp = DDP(model, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        ema = [p.detach().clone() for p in params]
        opt = make_optimizer(model)
        report = optimizer_report(model, opt)
        if (
            report["by_branch"]
            != {
                "new": {"muon": 10747904, "adamw": 9960201},
                "pretrained": {"muon": 75497472, "adamw": 147456},
            }
            or report["n_frozen"] != 75677952
        ):
            raise ValueError("Unexpected optimizer allocation")
        if not rank:
            save(BASE / "checks" / f"{prefix}_optimizer.json", report)
        emit(
            "initialized",
            gpu=torch.cuda.get_device_name(),
            parameters=model.sizes(),
            world=dist.get_world_size(),
            trainable_tensors=len(params),
            checkpoints=[str(S_CKPT), str(H_CKPT)],
            optimizers=report["by_branch"],
            execution=OPTIONS,
            activation_checkpointing=False,
        )
        if args.preflight:
            smoke(
                model,
                ddp,
                opt,
                params,
                ema,
                device,
                plan,
                train_step,
                stats_log,
                save_weights,
                restore,
                evaluate,
                emit,
                signature,
            )
        else:
            run(model, ddp, opt, params, ema, device, args, plan)
    finally:
        dist.destroy_process_group()
