"""Check the released classifier results and summarize held-out scores at 0.5."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("tp", "fp", "fn", "tn")
METRICS = ("precision", "recall", "f1")
PANELS = {"SMILES": 2353, "Protein PN": 268, "Protein PU": 1107, "Pair PU": 2}


def metrics(counts):
    """Return missing values for undefined ratios, including precision with no calls."""
    tp, fp, fn, _ = counts
    return (tp / (tp + fp) if tp + fp else None,
            tp / (tp + fn) if tp + fn else None,
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def summarize(rows):
    columns = list(zip(*(metrics(row) for row in rows)))
    macro = [mean(x for x in col if x is not None) for col in columns]
    pooled = metrics([sum(col) for col in zip(*rows)])
    return len(rows), sum(x is not None for x in columns[0]), *macro, pooled[2]


def main():
    with gzip.open(ROOT / "results/seed-20261210.csv.gz", "rt", encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    index = {(r["domain"], r["task_id"]): r for r in records if r["metric"] in ("ap", "annotation_ap")}
    if len(records) != 9011 or len(index) != sum(PANELS.values()):
        raise ValueError("Unexpected task catalog.")
    panels = defaultdict(list)
    with (ROOT / "analysis/counts.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["domain"], row["task_id"]
            ref = index.pop(key)
            counts = tuple(int(row[field]) for field in FIELDS)
            if (min(counts) < 0 or sum(counts) != int(ref["test_n"])
                    or any(row[k] != ref[k] for k in FIELDS)
                    or float(ref["threshold_probability"]) != 0.5 or float(ref["threshold_score"]) != 0):
                raise ValueError(f"Invalid cutoff or counts for {key}")
            for field, expected in zip(METRICS, metrics(counts)):
                actual = ref[field]
                if (expected is None and actual) or (expected is not None and
                        (not actual or not math.isclose(float(actual), expected, abs_tol=1e-12))):
                    raise ValueError(f"Incorrect {field} for {key}")
            panel = ("SMILES" if key[0] == "smiles" else "Pair PU" if ref["paired"] == "True"
                     else "Protein PU" if ref["metric"] == "annotation_ap" else "Protein PN")
            panels[panel].append(counts)
    if index or {p: len(rows) for p, rows in panels.items()} != PANELS:
        raise ValueError("Incomplete or inconsistent test counts.")
    print("Panel        Tasks   P defined   Precision   Recall   Macro F1   Pooled F1")
    for name in PANELS:
        n, defined, pr, rec, f1, pooled = summarize(panels[name])
        print(f"{name:12} {n:5d} {defined:11d} {pr:11.4f} {rec:8.4f} {f1:10.4f} {pooled:11.4f}")


if __name__ == "__main__":
    main()
