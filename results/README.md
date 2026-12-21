# Downstream results

## Figure 5

[Summary](summary.csv) and [per-task scores](per-task.csv.gz) compare original features (`raw`), a trained sparse autoencoder (`sae`) and zero-bias random Top-K (`random`) on 8,837 matched tasks. The random score averages three seeds per task. Each group reports mean average precision (AP) or median R². The final column summarizes the within-task differences.

## Released predictors

[Seed 20261210](seed-20261210.csv.gz) lists held-out scores for 6,766 SMILES and 2,245 protein predictors. The protein set includes 2,243 single-sequence tasks and two BioPlex pair tasks. The SMILES set includes 12 large regression tasks in the fourth archive.

Use `domain` and `task_id` to match rows across tables. The `archive` and `path` columns locate each predictor. The `metric` column names its primary score. Binary F1, precision and recall use calibration-selected thresholds. For positive–unlabeled tasks, AP measures retrieval of recorded labels. Blank fields are unavailable or inapplicable.

Figure 5 excludes 124 auxiliary controls, 48 tasks outside the strict evaluation set and two lacking an earlier control score.
