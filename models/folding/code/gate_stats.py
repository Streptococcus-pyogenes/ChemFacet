"""Residue-weighted GR saturation on fixed validation examples (exclude register slots)."""

import math
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _count(Logits, IX, Counts, Threshold, FINAL: tl.constexpr):
    i = tl.program_id(0)
    row = i if FINAL else tl.load(IX + i)
    c = tl.arange(0, 1024)
    for side in tl.static_range(2):
        x = tl.load(Logits + row * 1536 + side * 768 + c, c < 768, 0.0).to(tl.float32)
        tl.store(Counts + i * 4 + side * 2, tl.sum((x <= -Threshold).to(tl.int32), 0))
        tl.store(Counts + i * 4 + side * 2 + 1, tl.sum((x >= Threshold).to(tl.int32), 0))


class GateMonitor:
    def __init__(self, device):
        self.totals = torch.zeros((25, 9), device=device, dtype=torch.int64)

    def for_batch(self, ix):
        def at(j):
            def observe(logits, weights):
                # sigmoid(z)<=.01 or >=.99 iff z<=-log(99) or z>=log(99).
                n = ix.numel()
                counts = logits.new_empty((n, 4), dtype=torch.int32)
                _count[(n,)](logits.contiguous(), ix, counts, math.log(99.0), j == 24, num_warps=4)
                self.totals[j, 0] += n
                self.totals[j, 1:5] += counts.sum(0)
                if weights is not None:
                    actual = weights.index_select(0, ix)
                    self.totals[j, 5:] += (
                        torch.stack((actual <= 0.02, actual >= 1.98), -1).sum(0).flatten()
                    )

            return observe

        return at

    def report(self):
        if dist.is_initialized():
            dist.all_reduce(self.totals)
        result = {}
        for j, values in enumerate(self.totals.tolist()):
            n = values[0]
            if n <= 0:
                raise RuntimeError("Missing GR gate statistics")
            key = "output" if j == 24 else f"block{j // 2 + 1:02}." + ("ffn" if j % 2 else "attn")
            layers = {}
            for k, kind in enumerate(("read_h", "read_s", "write_h", "write_s")):
                if j == 24 and k >= 2:
                    continue
                lo, hi = values[1 + 2 * k : 3 + 2 * k]
                denominator = n * (768 if k < 2 else 1)
                layers[kind] = dict(
                    count=denominator, lo01=lo, hi99=hi, sat01_pct=100 * (lo + hi) / denominator
                )
            result[key] = layers
        return result
