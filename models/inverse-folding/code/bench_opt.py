"""Single-device capacity benchmark. PyTorch 2.7 lacks torch.optim.Muon.
See https://github.com/pytorch/pytorch/blob/main/torch/optim/_muon.py
for the single-tensor update and match_rms_adamw convention.
"""
import math
import torch
from torch import nn


class BenchMuon(torch.optim.Optimizer):
    """Fixed Nesterov, five BF16 Newton-Schulz iterations, AdamW RMS scaling."""
    def __init__(self, groups):
        super().__init__(groups, dict(momentum=.95, weight_decay=.05))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            mu, lr = group["momentum"], group["lr"]
            decay = 1.0 - lr * group["weight_decay"]
            for w in group["params"]:
                grad = w.grad
                if grad is None:
                    continue
                state = self.state[w]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                velocity = state["momentum_buffer"]
                velocity.lerp_(grad, 1.0 - mu)
                delta = grad.lerp(velocity, mu).bfloat16()
                tall = w.size(0) > w.size(1)
                x = delta.T if tall else delta
                x.div_(x.norm().clamp_min(1e-7))
                for _ in range(5):
                    g = x @ x.T
                    poly = torch.addmm(g, g, g, alpha=2.0315, beta=-4.775)
                    x = torch.addmm(x, poly, x, beta=3.4445)
                scale = 0.2 * math.sqrt(max(w.shape))
                w.mul_(decay).add_(x.T if tall else x, alpha=-lr * scale)


def make_opts(net):
    """Partition trainable parameters by module role, source and weight decay."""
    muon, adam = {}, {}
    modules = dict(net.named_modules())
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        owner, _, leaf = name.rpartition(".")
        is_hidden = (isinstance(modules[owner], nn.Linear) and leaf == "weight"
                     and "lm_head" not in owner.split(".")
                     and not owner.startswith("ada_proj") and owner.split(".")[-1] not in ("write","output_gate"))
        lr = 1e-6 if name.startswith("seq.") else 1e-5
        wd = .05 if p.ndim >= 2 and leaf != "mix" and "regist" not in name else 0.0
        groups = muon if is_hidden else adam
        groups.setdefault((lr, wd), []).append(p)
    def pack(groups):
        return [dict(params=params, lr=lr, weight_decay=wd)
                for (lr, wd), params in groups.items()]
    if hasattr(torch.optim, "Muon"):
        first = torch.optim.Muon(pack(muon), adjust_lr_fn="match_rms_adamw")
    else:
        first = BenchMuon(pack(muon))
    second = torch.optim.AdamW(pack(adam), betas=(.9, .95), eps=1e-8,
                               fused=next(iter(adam.values()))[0].is_cuda)
    return first, second
