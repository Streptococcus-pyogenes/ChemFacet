# Downstream results

## Figure 5

[Summary](summary.csv) and [per-task scores](per-task.csv.gz) compare original features (`raw`), a trained sparse autoencoder (`sae`) and zero-bias random Top-K (`random`) on 8,837 matched tasks. The random score averages three seeds per task. Each group reports mean average precision (AP) or median R². The final column summarizes the within-task differences.

## Released predictors

[Seed 20261210](seed-20261210.csv.gz) lists held-out scores for 6,766 SMILES and 2,245 protein predictors. The protein set includes 2,243 single-sequence tasks and two BioPlex pair tasks. The SMILES set includes 12 large regression tasks in the fourth archive.

Use `domain` and `task_id` to match rows across tables. The `archive` and `path` columns locate each predictor. The `metric` column names its primary score.

### Binary decisions at 0.5

Every classifier uses **sigmoid ≥ 0.5**. The equivalent raw decision is **logit ≥ 0**. The columns `threshold_probability` and `threshold_score` store the sigmoid and logit cutoffs respectively. The sigmoid outputs are uncalibrated. These cutoffs determine all 2,353 molecular, 1,375 single-protein and two protein-pair classification results.

The columns `tp`, `fp`, `fn` and `tn` count held-out decisions against the supplied labels. Precision is TP / (TP + FP), recall is TP / (TP + FN) and F1 is 2TP / (2TP + FP + FN). Blank fields indicate an undefined ratio or an inapplicable metric. For positive–unlabeled tasks, the labels distinguish recorded from unrecorded cases. A missing record can be a true positive.

AP, annotation AP and AUROC evaluate ranking independently of the cutoff. The 5,281 regressions retain their original metrics. [Reproduce the fixed-cutoff summaries](../notes/003-thresholds.md) from the [per-task counts](../analysis/counts.csv).

Figure 5 excludes 124 auxiliary controls, 48 tasks outside the strict evaluation set and two lacking an earlier control score.
