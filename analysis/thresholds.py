"""Reproduce the threshold comparison from per-task test confusion counts."""

import csv
from pathlib import Path
from statistics import mean


COUNT_FIELDS = ("tp", "fp", "fn", "tn")


def counts(row, policy):
    values = tuple(int(row[f"{policy}_{field}"]) for field in COUNT_FIELDS)
    if min(values) < 0 or not sum(values):
        raise ValueError(f"Invalid counts for task {row['task']}")
    return values


def metrics(confusion):
    """Use zero for undefined ratios, including precision with no positive calls."""
    tp, fp, fn, _ = confusion
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def summarize(rows):
    task_metrics = [metrics(row) for row in rows]
    macro = tuple(mean(column) for column in zip(*task_metrics))
    pooled = metrics(tuple(sum(column) for column in zip(*rows)))
    return macro, pooled


def read_panels(path):
    panels = {}
    seen = set()
    with path.open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            key = row["panel"], row["task"]
            if key in seen:
                raise ValueError(f"Duplicate task {key}")
            seen.add(key)
            fixed, tuned = counts(row, "fixed"), counts(row, "tuned")
            if (sum(fixed) != sum(tuned) or
                    fixed[0] + fixed[2] != tuned[0] + tuned[2]):
                raise ValueError(f"Test population mismatch for {key}")
            panels.setdefault(row["panel"], []).append((fixed, tuned))
    return panels


def main():
    panels = read_panels(Path(__file__).with_name("counts.csv"))
    print("Panel     Tasks   Policy   Precision   Recall   Macro F1   Pooled F1")
    for panel, pairs in panels.items():
        for policy, rows in zip(("0.5", "tuned"), zip(*pairs)):
            (precision, recall, f1), (_, _, pooled) = summarize(rows)
            print(f"{panel:<9} {len(pairs):>5}   {policy:<5}    {precision:>8.4f}"
                  f"   {recall:.4f}     {f1:.4f}      {pooled:.4f}")


if __name__ == "__main__":
    main()
