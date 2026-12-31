"""Apply ChemFacet's released structure predictors to one backbone or a pair.

Run from the repository root with python -m scripts.structure_predict --help.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

from scripts.structure_topk_extract import extract, pair_features
from weights.download import valid
from weights.load_model import load_model


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "weights" / "downloads"
FIELDS = ("task_id", "source", "label_group", "prediction", "logit", "sigmoid")


def read_backbone(path):
    """Read all residue slots of one structure. Preserve positions with missing atoms."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False), None
    if path.suffix.lower() != ".npz":
        raise ValueError("Use a .npy backbone array or a .npz with coords and optional atom_mask.")
    with np.load(path, allow_pickle=False) as data:
        if "coords" not in data:
            raise ValueError("Missing coords array in the NPZ file.")
        mask = data["atom_mask"] if "atom_mask" in data else None
        return data["coords"], mask


def score(archive, row, vector):
    """Apply raw-space coefficients with float64 accumulation as in the test replay."""
    with np.load(io.BytesIO(archive.read(row["path"])), allow_pickle=False) as head:
        w = head["weights"]
        if w.shape != vector.shape or w.size != row["width"]:
            raise ValueError(f"Wrong input width for {row['task_id']}")
        value = float(np.einsum("i,i->", vector, w, dtype=np.float64) + head["intercept"])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite score for {row['task_id']}")
        result = dict(task_id=row["task_id"], source=row["source"], label_group=row["mode"],
                      prediction=value, logit=None, sigmoid=None)
        if row["kind"] == "classification":
            if head["threshold_score"].item() != 0 or row["threshold_probability"] != 0.5:
                raise ValueError("A fixed-cutoff classifier is required.")
            result.update(logit=value, sigmoid=math.exp(-float(np.logaddexp(0, -value))),
                          prediction="O" if value >= 0 else "X")
        return result


def predict(backbone, partner=None, *, tasks=None, device="cpu", weights=DOWNLOADS):
    """Yield results in index order. Each input is a (coords, atom_mask) tuple."""
    weights = Path(weights)
    manifest = json.loads((ROOT / "weights/manifest.json").read_bytes())
    record, = [r for r in manifest if r.get("domain") == "protein_structure"
               and r["file"].endswith(".zip")]
    path = weights / record["file"]
    if not valid(path, record):
        raise ValueError(f"Missing or corrupt archive. Run python weights/download.py {path.name}")
    with ZipFile(path) as archive:
        rows = [r for r in json.loads(archive.read("index.json")) if r["paired"] == (partner is not None)]
        if tasks is not None:
            wanted = set(tasks)
            rows = [r for r in rows if r["task_id"] in wanted]
            missing = wanted.difference(r["task_id"] for r in rows)
            if missing or not rows:
                raise ValueError(f"Check the task IDs and number of inputs. Unmatched IDs: {sorted(missing)}")
        model = load_model(weights / "structure.safetensors").to(device)
        directions = weights / "structure-directions-bf16.npy"
        features = extract(model, *backbone, directions=directions)
        if partner is not None:
            right = extract(model, *partner, directions=directions)
            features = pair_features(features, right)
        vector = features.cpu().numpy()
        for row in rows:
            yield score(archive, row, vector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", type=Path, help="N, Cα, C coordinates in angstroms, shape (L, 3, 3)")
    parser.add_argument("--partner", type=Path, help="Second backbone for BioPlex pair tasks only")
    parser.add_argument("--task", action="append", help="Exact task ID. Repeat to select several tasks.")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    parser.add_argument("--weights", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    try:
        left = read_backbone(args.backbone)
        right = read_backbone(args.partner) if args.partner else None
        results = predict(left, right, tasks=args.task, weights=args.weights, device=args.device)
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
