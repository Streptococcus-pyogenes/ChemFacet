"""Check the released structure scores and reproduce the comparison tables."""

import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from thresholds import FIELDS, METRICS, metrics, summarize


ROOT = Path(__file__).resolve().parents[1]
TIE = 1e-7
GROUPS = {"ap": 268, "annotation_ap": 1109, "r2": 868}
PANELS = {"Structure PN": 268, "Structure PU": 1107, "Pair PU": 2}


def check_cutoff(row):
    """Verify decisions against held-out labels, including missing PU annotations."""
    counts = tuple(int(row[key]) for key in FIELDS)
    if (min(counts) < 0 or sum(counts) != int(row["test_n"])
            or float(row["threshold_probability"]) != 0.5 or float(row["threshold_score"]) != 0):
        raise ValueError(f"Invalid counts or cutoff for {row['task_id']}")
    for name, expected in zip(METRICS, metrics(counts)):
        value = row[name]
        if expected is None:
            if value:
                raise ValueError(f"Undefined {name} for {row['task_id']}")
        elif not math.isclose(float(value), expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Inconsistent {name} for {row['task_id']}")
    return counts


def compare(records, column):
    """Return four-view wins, ties and losses against one baseline."""
    deltas = [float(row[row["metric"]]) - float(row[column]) for row in records]
    wins = sum(d > TIE for d in deltas)
    losses = sum(d < -TIE for d in deltas)
    return wins, len(deltas) - wins - losses, losses


def main():
    with gzip.open(ROOT / "results/structure-four-view.csv.gz", "rt", encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    if (Counter(r["metric"] for r in records) != GROUPS
            or len({r["task_id"] for r in records}) != sum(GROUPS.values())
            or len({r["source"] for r in records}) != 52
            or sum(int(r["test_n"]) for r in records) != 4_510_230
            or sum(int(r["identical_sequence_splits"]) for r in records) != 54):
        raise ValueError("Unexpected structure test panel.")

    panels = defaultdict(list)
    for row in records:
        metric = row["metric"]
        scores = [float(row[k]) for k in ("single_view_score", metric, "sequence_score")]
        if not all(math.isfinite(s) for s in scores):
            raise ValueError(f"Missing or invalid score for {row['task_id']}")
        sizes = tuple(int(row[k]) for k in ("train_n", "calibration_n", "test_n"))
        seq = tuple(int(row[k]) for k in ("sequence_train_n", "sequence_calibration_n",
                                          "sequence_total_test_n"))
        if (any(x <= 0 or x > y for x, y in zip(sizes, seq))
                or row["identical_sequence_splits"] not in ("0", "1")
                or (row["identical_sequence_splits"] == "1" and sizes != seq)):
            raise ValueError(f"Inconsistent split sizes for {row['task_id']}")
        if metric == "r2":
            if any(row[k] for k in (*FIELDS, *METRICS, "threshold_probability", "threshold_score")):
                raise ValueError(f"Unexpected regression cutoff or counts for {row['task_id']}")
            continue
        # A perfect AP may exceed 1 by one floating-point rounding unit.
        if not all(-1e-12 <= s <= 1 + 1e-12 for s in scores):
            raise ValueError(f"AP outside [0, 1] for {row['task_id']}")
        panel = ("Pair PU" if row["paired"] == "True" else
                 "Structure PU" if metric == "annotation_ap" else "Structure PN")
        panels[panel].append(check_cutoff(row))
    if {k: len(v) for k, v in panels.items()} != PANELS:
        raise ValueError("Unexpected structure classifier panel.")

    print("Metric           Tasks   Single     Four  Sequence   W/T/L vs single   W/T/L vs sequence")
    for metric in GROUPS:
        rows = [r for r in records if r["metric"] == metric]
        aggregate = median if metric == "r2" else mean
        values = [aggregate(float(r[k]) for r in rows)
                  for k in ("single_view_score", metric, "sequence_score")]
        single, sequence = (compare(rows, k) for k in ("single_view_score", "sequence_score"))
        print(f"{metric:16} {len(rows):5d} {values[0]:8.4f} {values[1]:8.4f} {values[2]:9.4f}"
              f" {str(single):>17} {str(sequence):>19}")
    for column in ("single_view_score", "sequence_score"):
        print(f"Four views vs {column} (wins, ties, losses) = {compare(records, column)}")
    print()
    print("Dataset or task           Metric        Tasks   Single     Four  Sequence")
    for source in ("CATH", "SCOPe", "TAPE:remote_homology", "deepsol",
                   "secnet_dssp:dssp_alpha_fraction_observed",
                   "secnet_dssp:dssp_beta_sheet_fraction_observed"):
        rows = [r for r in records if source in (r["source"], r["task_id"])]
        metric = rows[0]["metric"]
        aggregate = median if metric == "r2" else mean
        values = [aggregate(float(r[k]) for r in rows)
                  for k in ("single_view_score", metric, "sequence_score")]
        print(f"{source:25} {metric:12} {len(rows):5d} {values[0]:8.4f} {values[1]:8.4f} {values[2]:9.4f}")
    print()
    print("Panel        Tasks   P defined   Precision   Recall   Macro F1   Pooled F1")
    for name in PANELS:
        n, defined, pr, rec, f1, pooled = summarize(panels[name])
        print(f"{name:12} {n:5d} {defined:11d} {pr:11.4f} {rec:8.4f} {f1:10.4f} {pooled:11.4f}")


if __name__ == "__main__":
    main()
