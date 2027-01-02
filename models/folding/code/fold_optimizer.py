"""Shape-batched Muon and fused AdamW for the two-stream Fold model.

Torch 2.6 has no torch.optim.Muon. Follow the PyTorch Muon update with
adjust_lr_fn="match_rms_adamw", batching only independent, equal-shaped
matrices. DDP has already averaged their gradients before step().
https://github.com/pytorch/pytorch/blob/main/torch/optim/_muon.py
"""

import math
import re

import torch
from torch.optim.adamw import adamw

# An explicit allowlist keeps small routing matrices, modulation projections
# and the output head on AdamW even if they happen to be two-dimensional.
_MUON_WEIGHTS = re.compile(
    r"(?:structure\.blocks\.\d+\.(?:attn\.[qkvo]_proj|ffn\.(?:gate|up|down)_proj)"
    r"|base\.1|proj\.(?:gate|up|down)_proj|time_proj\.[02]|gr\.\d+\.(?:down|up))\.weight"
)
PEAK_LR = {"pretrained": 1e-5, "new": 1e-4}
WARMUP = 5000


def _assignment(name, p):
    if name.startswith("encoder."):
        raise ValueError(f"Frozen MLM parameter is trainable: {name}")
    branch = "pretrained" if name.startswith("structure.") else "new"
    decay = 0.05 if p.ndim >= 2 and name not in ("mix", "structure.register_tokens") else 0.0
    if _MUON_WEIGHTS.fullmatch(name):
        if p.ndim != 2:
            raise ValueError(f"Muon requires a 2D projection: {name}")
        return "muon", branch, decay, tuple(p.shape)
    return "adamw", branch, decay, None


def make_optimizer(net):
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        key = _assignment(name, p)
        if key not in groups:
            algorithm, branch, decay, shape = key
            group = {
                "params": [],
                "param_names": [],
                "algorithm": algorithm,
                "branch": branch,
                "lr": 0.1 * PEAK_LR[branch],
                "weight_decay": decay,
            }
            if algorithm == "muon":
                group.update(
                    shape=shape,
                    momentum=0.95,
                    nesterov=True,
                    ns_steps=5,
                    eps=1e-7,
                    adjust_lr_fn="match_rms_adamw",
                    update_scale=0.2 * math.sqrt(max(shape)),
                )
            else:
                group.update(betas=(0.9, 0.95), eps=1e-8, fused=p.is_cuda)
            groups[key] = group
        groups[key]["params"].append(p)
        groups[key]["param_names"].append(name)
    opt = FoldOptimizer(list(groups.values()))
    optimizer_report(net, opt)
    return opt


def _zeropower(batch, steps, eps):
    # [matrices, rows, cols]. Normalize each matrix on its own. In particular,
    # do not fold the layer dimension into the Gram matrix or its norm.
    x = batch.to(torch.bfloat16)
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min_(eps)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.mT if tall else x


def _muon_step(group, params, grads, states):
    buffers = []
    for p, state in zip(params, states, strict=True):
        if not state:
            state["momentum_buffer"] = torch.zeros_like(p)
            # Only needed for resume validation. Muon has no bias correction.
            state["step"] = torch.zeros((), dtype=torch.int64, device="cpu")
        state["step"].add_(1)
        buffers.append(state["momentum_buffer"])
    momentum = group["momentum"]
    torch._foreach_lerp_(buffers, grads, 1 - momentum)
    # Do not overwrite gradient views owned by DDP.
    directions = torch._foreach_lerp(grads, buffers, momentum) if group["nesterov"] else buffers
    update = _zeropower(torch.stack(directions), group["ns_steps"], group["eps"])
    # Only the update uses the shape correction. The decay uses the base LR.
    lr = group["lr"]
    torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
    torch._foreach_add_(params, update.unbind(0), alpha=-lr * group["update_scale"])


def _adamw_step(group, params, grads, states):
    for p, state in zip(params, states, strict=True):
        if not state:
            state["step"] = torch.zeros(
                (), dtype=torch.float32, device=p.device if group["fused"] else "cpu"
            )
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
    beta1, beta2 = group["betas"]
    adamw(
        params,
        grads,
        [s["exp_avg"] for s in states],
        [s["exp_avg_sq"] for s in states],
        [],
        [s["step"] for s in states],
        amsgrad=False,
        beta1=beta1,
        beta2=beta2,
        lr=group["lr"],
        weight_decay=group["weight_decay"],
        eps=group["eps"],
        maximize=False,
        fused=group["fused"],
    )


class FoldOptimizer(torch.optim.Optimizer):
    """One state dictionary and LR schedule covering both update rules."""

    def __init__(self, groups):
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            if any(g.is_sparse for g in grads):
                raise ValueError("Fold optimizer requires dense gradients")
            states = [self.state[p] for p in params]
            if group["algorithm"] == "muon":
                _muon_step(group, params, grads, states)
            elif group["algorithm"] == "adamw":
                _adamw_step(group, params, grads, states)
            else:
                raise ValueError(f"Unknown Fold optimizer group: {group['algorithm']}")
        return loss

    def load_state_dict(self, state_dict):
        # Torch usually maps by parameter order alone. Require the original
        # names and optimizer assignments before accepting momentum or moments.
        saved = state_dict["param_groups"]
        if len(saved) != len(self.param_groups):
            raise ValueError("Optimizer group count changed")
        for old, new in zip(saved, self.param_groups, strict=True):
            for key, value in new.items():
                if key not in ("params", "lr") and old.get(key) != value:
                    raise ValueError(f"Optimizer group mismatch: {key} ({new['param_names'][0]})")
        super().load_state_dict(state_dict)


def set_lr(optimizer, step, total):
    """One-indexed warmup followed by cosine decay, both in base LR units."""
    if not 1 <= step <= total:
        raise ValueError(f"Invalid optimizer step {step}/{total}")
    if step <= WARMUP:
        scale = 0.1 + 0.9 * (step - 1) / (WARMUP - 1)
    else:
        scale = 0.1 + 0.45 * (1 + math.cos(math.pi * (step - WARMUP) / (total - WARMUP)))
    for group in optimizer.param_groups:
        group["lr"] = PEAK_LR[group["branch"]] * scale
    return PEAK_LR["pretrained"] * scale, PEAK_LR["new"] * scale


def optimizer_report(net, optimizer):
    """Check a bijection between each trainable named tensor and its update group."""
    named = dict(net.named_parameters())
    expected = {k for k, p in named.items() if p.requires_grad}
    counts = {"muon": 0, "adamw": 0}
    branches = {k: dict(counts) for k in PEAK_LR}
    seen = set()
    groups = []
    for g in optimizer.param_groups:
        algorithm, branch = g["algorithm"], g["branch"]
        assigned = (algorithm, branch, g["weight_decay"], g.get("shape"))
        size = 0
        for name, p in zip(g["param_names"], g["params"], strict=True):
            if name in seen or name not in expected or named[name] is not p:
                raise ValueError(f"Duplicate, frozen or unknown optimizer parameter: {name}")
            if _assignment(name, p) != assigned:
                raise ValueError(f"Wrong optimizer group for {name}")
            seen.add(name)
            size += p.numel()
        counts[algorithm] += size
        branches[branch][algorithm] += size
        info = {k: v for k, v in g.items() if k != "params"}
        groups.append(dict(info, numel=size, tensors=len(g["params"])))
    if seen != expected:
        raise ValueError(f"Unassigned trainable parameters: {sorted(expected - seen)}")
    return dict(
        n_trainable=sum(counts.values()),
        n_frozen=sum(p.numel() for p in named.values() if not p.requires_grad),
        **counts,
        by_branch=branches,
        groups=groups,
    )


def validate_optimizer_state(net, optimizer, updates):
    """On a real Fold checkpoint every trainable tensor must have updated each step."""
    optimizer_report(net, optimizer)
    if updates < 1 or len(optimizer.state) != sum(p.requires_grad for p in net.parameters()):
        raise ValueError("Incomplete optimizer checkpoint")
    for g in optimizer.param_groups:
        muon = g["algorithm"] == "muon"
        keys = ("momentum_buffer",) if muon else ("exp_avg", "exp_avg_sq")
        steps = []
        for name, p in zip(g["param_names"], g["params"], strict=True):
            state = optimizer.state.get(p, {})
            if state.keys() != {"step", *keys}:
                raise ValueError(f"Missing or unexpected optimizer state for {name}")
            for key in keys:
                buf = state[key]
                if buf.shape != p.shape or buf.dtype != p.dtype or buf.device != p.device:
                    raise ValueError(f"Invalid {key} for {name}")
            steps.append(state["step"])
        if not torch.stack(steps).eq(updates).all().item():
            raise ValueError(f"Optimizer step mismatch for {g['param_names'][0]}")
