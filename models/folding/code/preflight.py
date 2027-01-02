"""Disposable training checks. Only temporary weights, no production checkpoints."""

import time
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from optimized import TrainingCorpus as Corpus
from fold_optimizer import validate_optimizer_state
from plan import BASE, BUDGET, REGS, WORLD, sha
from infer import load_model


def frame_samples(data, rank):
    # Use the exact scheduled batch containing the longest eligible input.
    rows, bounds, order, work = data.open(1)
    longest = int(np.argmax(np.where(data.split == 1, data.widths, 0)))
    loc = np.flatnonzero(rows == longest)[0]
    k = int(bounds.searchsorted(loc, side="right") - 1)
    load = np.add.reduceat(data.widths[rows] + REGS, bounds[:-1], dtype=np.int64)
    full = int(np.flatnonzero(load == BUDGET)[0])
    for mode, position in (
        ("warmup", rank),
        ("regular", WORLD + rank),
        ("full", int(np.flatnonzero(order == full)[0])),
        ("longest", int(np.flatnonzero(order == k)[0])),
    ):
        raw = data.fetch(1, position // WORLD, position % WORLD)
        if mode == "longest":
            assert max(raw["lengths"]) == data.widths[longest] == 32700
        if mode == "full":
            assert len(raw["labels"]) == BUDGET
        yield mode, raw


def smoke(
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
):
    data = Corpus()
    rank = dist.get_rank()
    size = dist.get_world_size()
    assert not model.structure.activation_checkpointing and not model.encoder.activation_checkpointing
    assert not model.encoder.training and not hasattr(model.structure, "coordinate_head")
    assert torch.count_nonzero(model.ada_proj.weight).item() == 0
    assert model.gr[-1].write is None
    assert torch.count_nonzero(model.velocity_head.weight).item() > 0
    total = plan["steps"]
    samples = []
    for step, (mode, raw) in enumerate(frame_samples(data, rank), 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = time.monotonic()
        stats, lr = train_step(ddp, params, opt, ema, raw, step, total, device)
        report = stats_log(stats, ts)
        assert all(p.grad is not None for p in params)
        assert all(p.grad is None for p in model.encoder.parameters())
        grads = [
            model.mix.grad,
            model.gr[23].write.weight.grad[1],
            model.gr[-1].up.weight.grad,
            model.velocity_head.weight.grad,
            model.ada_proj.weight.grad,
        ]
        if step > 1:
            grads.extend((model.time_proj[0].weight.grad, model.time_proj[2].weight.grad))
        assert torch.stack([g.detach().norm() for g in grads]).gt(0).all().item()
        assert model.ada_proj.weight.grad.view(25, -1).norm(dim=1).gt(0).all().item()
        assert torch.stack([p.detach().norm() for p in params]).isfinite().all().item()
        sample = dict(
            mode=mode,
            updates=step,
            max_length=max(raw["lengths"]),
            rank0_structure_tokens=len(raw["labels"]),
            **report,
        )
        samples.append(sample)
        emit("trial", **sample)
    validate_optimizer_state(model, opt, step)
    opt.zero_grad(set_to_none=True)
    # Verify the actual production serialization, including optimizer, EMA and inference.
    state = dict(updates=step, next_epoch=1, next_offset=step, best=None)
    with tempfile.TemporaryDirectory(dir=BASE / "checks") as temp:
        if rank == 0:
            check = Path(temp) / "probe.pt"
            save_weights(check, model, opt, ema, state)
            raw_model, upd = load_model(check, "cpu", ema=False)
            assert upd == step and torch.equal(
                raw_model.velocity_head.weight, model.velocity_head.weight.cpu()
            )
            del raw_model
            saved_model, upd = load_model(check, "cpu", ema=True)
            head_ema = next(
                e for p, e in zip(params, ema, strict=True) if p is model.velocity_head.weight
            )
            assert upd == step and torch.equal(saved_model.velocity_head.weight, head_ema.cpu())
            del saved_model
            before = [p.detach().clone() for p in params]
            ema_before = [p.clone() for p in ema]
            with torch.no_grad():
                params[0].zero_()
                ema[0].zero_()
            opt.state.clear()
            restore(check, model, opt, ema, expected=state)
            assert all(torch.equal(x, y) for x, y in zip(params, before, strict=True))
            assert all(torch.equal(x, y) for x, y in zip(ema, ema_before, strict=True))
            del before, ema_before
        dist.barrier()
    # A synchronized follow-up step also checks resumed momentum vs. non-reloaded ranks.
    stats, _ = train_step(ddp, params, opt, ema, data.fetch(1, step, rank), step + 1, total, device)
    norms = torch.stack([p.detach().norm() for p in params])
    other = norms.clone()
    dist.broadcast(other, src=0)
    assert torch.equal(norms, other)
    validate_optimizer_state(model, opt, step + 1)
    opt.zero_grad(set_to_none=True)
    val, score = evaluate(model, params, ema, data, device, step + 1)
    assert [val[k]["n"] for k in ("old", "new", "pdb")] == [85, 1024, 289]
    data.worker.shutdown()
    emit(
        "preflight_passed",
        world=size,
        steps=step + 1,
        roundtrip=True,
        optimizer_states=len(opt.state),
        frozen_no_grad=True,
        validation=val,
        score=score,
        samples=samples,
        ema=True,
        parameters=model.sizes(),
        activation_checkpointing=False,
        plan_sha=sha(BASE / "plans/ready.json"),
        code=signature["code"],
    )
