# Downstream results

## Protein structure

[Structure task table](structure-four-view.csv.gz) · [Reproduce the summaries](../analysis/structure_scores.py) · [Evaluation and interpretation](../notes/004-structure.md)

The table contains 2,245 rows across 52 datasets. Use `task_id` to find the equivalent sequence task. The structure domain is `protein_structure`. Each row includes the ZIP archive and internal path for its final four-view predictor.

| Fields | Interpretation |
|---|---|
| `metric` | Selects `ap`, `annotation_ap` or `r2` for the four-view test score. |
| `single_view_score`, `sequence_score` | Scores for the same metric on the same test examples. |
| `train_n`, `calibration_n`, `test_n` | Structure split counts. Both structure variants used these exact rows. |
| `sequence_train_n`, `sequence_calibration_n`, `sequence_total_test_n` | Original sequence split sizes before restricting test scoring to shared examples. |
| `identical_sequence_splits` | 1 when all three splits match across the two encoders. |
| `paired` | True for the two BioPlex tasks. Each test example represents a pair. |
| `tp`, `fp`, `fn`, `tn` | Four-view counts at sigmoid ≥ 0.5. In PU tasks these compare predictions with recorded annotations. |

Classification precision, recall and F1 use the fixed cutoff. Average precision uses continuous rankings. Compare against `sequence_score` in this table because the original sequence results below can include additional proteins. Regression summaries use the median of the per-task R² values. The release includes single-view comparison scores and only four-view structure weights.

## Figure 5

[Summary](summary.csv) and [per-task scores](per-task.csv.gz) compare original features (`raw`), a trained sparse autoencoder (`sae`) and zero-bias random Top-K (`random`) on 8,837 matched tasks. The random score averages three seeds per task. Each group reports mean average precision (AP) or median R². The final column summarizes the within-task differences.

## SMILES and sequence predictors

[Seed 20261210](seed-20261210.csv.gz) lists held-out scores for 6,766 SMILES and 2,245 protein sequence predictors. The protein set includes 2,243 single-sequence tasks and two BioPlex pair tasks. The SMILES set includes 12 large regression tasks in the fourth archive.

Use `domain` and `task_id` to match rows across tables. The `archive` and `path` columns locate each predictor. The `metric` column names its primary score.

### Binary decisions at 0.5

Every classifier uses **sigmoid ≥ 0.5**. The equivalent raw decision is **logit ≥ 0**. The columns `threshold_probability` and `threshold_score` store the sigmoid and logit cutoffs respectively. The sigmoid outputs are uncalibrated. These cutoffs determine all 2,353 molecular, 1,375 single-protein and two protein-pair classification results.

The columns `tp`, `fp`, `fn` and `tn` count held-out decisions against the supplied labels. Precision is TP / (TP + FP), recall is TP / (TP + FN) and F1 is 2TP / (2TP + FP + FN). Blank fields indicate an undefined ratio or an inapplicable metric. For positive–unlabeled tasks, the labels distinguish recorded from unrecorded cases. A missing record can be a true positive.

AP, annotation AP and AUROC evaluate ranking independently of the cutoff. The 5,281 language model regressions retain their original metrics. [Reproduce the fixed-cutoff summaries](../notes/003-thresholds.md) from the [per-task counts](../analysis/counts.csv).

Figure 5 excludes 124 auxiliary controls, 48 tasks outside the strict evaluation set and two lacking an earlier control score.
