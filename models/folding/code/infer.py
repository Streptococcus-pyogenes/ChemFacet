"""ChemFacet Fold inference. A single FASTA describes one complex, one record per chain."""

import argparse
from pathlib import Path
import numpy as np
import torch
from fold_model import Fold, FRAME, MODEL_NAME
from fold_data import device_batch, position_info
from fold_loss import NOISE_STD
from plan import BASE


def fasta(path):
    names, records = [], []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            names.append(line[1:].strip() or f"chain_{len(names) + 1}")
            records.append([])
        elif not records:
            raise ValueError("Expected a FASTA header before the first sequence")
        else:
            records[-1].append("".join(line.split()))
    return names, ["".join(r) for r in records]


def sequence_input(sequences, device):
    # Build full chains directly. Training samples and inference inputs have
    # different packing requirements and never share a crop function.
    if not sequences or any(not s.isascii() or not s.isalpha() for s in sequences):
        raise ValueError("Each chain must contain one or more A-Z letters")
    sizes = list(map(len, sequences))
    length = sum(sizes)
    seq = np.frombuffer("".join(sequences).upper().encode("ascii"), np.uint8).astype(np.int64) - 65
    pos = np.concatenate([np.arange(size, dtype=np.int32) for size in sizes])
    b = position_info([length], [sizes], pos)
    tok = np.empty(length + 2 * len(sizes), dtype=np.int64)
    tok[b["lm_ix"]] = seq
    tok[b["cu_s"][:-1]] = 26
    tok[b["cu_s"][1:] - 1] = 27
    assert np.array_equal(seq, tok[b["lm_ix"]])
    assert np.array_equal(np.diff(b["cu_s"]), np.array(sizes) + 2)
    assert len(b["ix"]) == length
    b.update(tok=tok, lengths=[length], chains=[sizes])
    return device_batch(b, device)


def load_model(path, device, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    sig = ck["signature"]
    if sig.get("name") != MODEL_NAME or sig.get("frame") != FRAME or ck.get("version") != 1:
        raise ValueError("Expected a two-stream ChemFacet Fold velocity checkpoint in the input frame")
    model = Fold(initialize=False)
    weights = ck["model"].copy()
    if ema:
        if set(ck["ema"]) != {n for n, p in model.named_parameters() if p.requires_grad}:
            raise ValueError("Incomplete EMA tensors")
        weights.update(ck["ema"])
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), int(ck["state"]["updates"])


@torch.inference_mode()
def predict(model, sequences, *, steps=32, seed=0, noise=None):
    """Euler solve in one frame, caching the frozen-sequence condition."""
    if steps < 1:
        raise ValueError("steps must be positive")
    device = model.mix.device
    b = sequence_input(sequences, device)
    length = b["lengths"][0]
    if noise is None:
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((length, 3, 3), device=device, generator=generator) * NOISE_STD
    else:
        if tuple(noise.shape) != (length, 3, 3):
            raise ValueError("Noise must cover every N/CA/C slot of every chain")
        x = noise.to(device=device, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sequence = model.condition(b)
        assert len(sequence) == length
        times = torch.arange(steps, device=device, dtype=torch.float32) / steps
        for k in range(steps):
            velocity = model(b, x, times[k : k + 1], condition=sequence)
            x = x + velocity * (1.0 / steps)
    out = x
    if out.shape != (length, 3, 3) or not torch.isfinite(out).all():
        raise FloatingPointError("Incomplete or non-finite output")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=BASE / "latest.pt")
    p.add_argument("--fasta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output NPZ file, coordinates in Angstrom")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw", action="store_true", help="Use non-EMA weights")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path")
    names, seqs = fasta(args.fasta)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model, step = load_model(args.checkpoint, device, ema=not args.raw)
    try:
        coords = predict(model, seqs, steps=args.steps, seed=args.seed).cpu().numpy()
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError(
            f"Full input of {sum(map(len, seqs))} residues in {len(seqs)} chains exceeds available device memory. No partial prediction was saved."
        ) from e
    offsets = np.cumsum([0] + list(map(len, seqs)), dtype=np.int64)
    with args.out.open("xb") as f:
        np.savez(
            f,
            coords=coords,
            chain_offsets=offsets,
            headers=np.asarray(names),
            sequence="".join(seqs).upper(),
            atom_order=np.array(["N", "CA", "C"]),
            units="angstrom",
            frame=FRAME,
            checkpoint_step=step,
            ema=not args.raw,
            steps=args.steps,
            seed=args.seed,
        )
    print(
        f"Saved {len(coords)} residues, {len(seqs)} chains, {FRAME}, training step {step} to {args.out}"
    )


if __name__ == "__main__":
    main()
