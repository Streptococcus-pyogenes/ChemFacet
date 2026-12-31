[ChemFacet](../README.md) / Research notes / 04

# How does orientation affect structure predictions?

I trained linear predictors on a frozen [backbone encoder](../models/structure.md). Changing the orientation of a protein in its coordinate file changed which features reached those predictors. Combining four views improved the test score on **1,788 of 2,245 tasks**. The sequence encoder still scored higher overall.

[Full article](https://medium.com/@hnai06290225/downstream-prediction-with-chemfacets-protein-structure-encoder-13a47a1905a7) · [Task scores](../results/structure-four-view.csv.gz) · [Run inference](../models/structure.md#predict-from-coordinates)

## Rotation tests

![One backbone at five angles. The bars average cosine similarity across 4,096 test structures.](../assets/figures/structure-rotation.png)

In the single-view experiment I rotated 4,096 test structures. With 16 random rotations per structure, corresponding residue embeddings at block 9 had mean cosine similarity **0.9537**. After centering the embeddings with their training mean, similarity fell to **0.2803**. Only 4.1 of the original 64 selected features per residue remained on average. The pooled vectors used by the linear predictors had mean similarity **0.4345**.

I centered all observed backbone atoms and computed a right-handed PCA frame. Each principal axis admits two signs. Four of the eight sign combinations preserve handedness. Encoding all four and pooling them symmetrically removes dependence on their ordering. The [feature diagram](../models/structure.md#four-view-features) shows the complete transformation.

I checked this procedure on a separate sample of 512 test structures after a random rotation, a translation and a change in view order. Cosine similarity between the resulting vectors averaged **0.9992** with a median of 1.0000 and a minimum of 0.9883. The samples and transformation protocols differed between the two checks.

## Matched test comparisons

The panel covers 52 datasets and 1,698,497 structures, including 34,734 with missing coordinates. The sources were ESMFold2-Fast (1,362,224), AlphaFold DB (237,741), ESMFold2 (47,817) and PDB (50,715). The encoder received N, Cα and C coordinates and observation flags. Amino acid identities and side chains were absent.

I kept the epoch 14 checkpoint, block 9, seed 20261210 and the original structure splits fixed. I refit the linear predictors using four-view features. The calibration split selected the regularization strength by highest AP for classification and lowest RMSE for regression. The two structure runs also differ in alignment, aggregation and feature width, so the comparison measures the combined effect.

| Metric | Tasks | Single view | Four views | Sequence | Four vs. single W / T / L | Four vs. sequence W / T / L |
|---|---:|---:|---:|---:|---:|---:|
| Mean AP | 268 | 0.5873 | 0.7162 | 0.7721 | 240 / 1 / 27 | 33 / 3 / 232 |
| Mean annotation AP | 1,109 | 0.4690 | 0.5297 | 0.7253 | 1,027 / 1 / 81 | 7 / 1 / 1,101 |
| Median R² | 868 | 0.0125 | 0.0164 | 0.0572 | 521 / 0 / 347 | 221 / 0 / 647 |

Wins, ties and losses compare individual task scores, with absolute differences up to 10⁻⁷ counted as ties. I rescored the sequence predictors on the **same test rows** as the structure predictors. The sequence model could use additional training and calibration examples. All three splits matched on only 54 tasks.

| Dataset | Tasks | Metric | Single view | Four views | Sequence |
|---|---:|---|---:|---:|---:|
| CATH | 90 | Mean AP | 0.5158 | 0.7963 | 0.8552 |
| SCOPe | 12 | Mean AP | 0.6591 | 0.9025 | 0.9601 |
| TAPE remote homology | 10 | Mean AP | 0.6840 | 0.9034 | 0.9634 |
| DeepSol | 1 | AP | 0.7460 | 0.7714 | 0.7328 |
| SecNet DSSP α-helix fraction | 1 | R² | 0.8920 | 0.9402 | 0.8510 |
| SecNet DSSP β-sheet fraction | 1 | R² | 0.8450 | 0.9015 | 0.8099 |

The sequence model led on CATH and SCOPe. The structure encoder led on all eight secondary structure content tasks, which had identical splits. These targets are computed from backbone geometry, giving the coordinate model a direct advantage. They provide a separate test from biological function annotation.

## Classification at 0.5

I replayed the final heads on the archived test features. These results use **logit ≥ 0** (sigmoid ≥ 0.5), including the positive–unlabeled tasks. AP and annotation AP above use continuous rankings. The 868 regression tasks have no cutoff.

| Panel | Tasks | Defined precision | Mean precision | Mean recall | Macro F1 | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| Explicit labels | 268 | 263 | 0.7624 | 0.5969 | 0.6264 | 0.7573 |
| Positive–unlabeled, one structure | 1,107 | 1,105 | 0.5714 | 0.5154 | 0.4642 | 0.4830 |
| Positive–unlabeled, BioPlex pairs | 2 | 2 | 0.1178 | 0.9965 | 0.2107 | 0.2125 |

Mean precision excludes tasks with no predicted positives. Macro F1 averages task F1 scores. Pooled F1 combines the decision counts before computing F1. For positive–unlabeled data the reference is the recorded annotation. An unrecorded example can still be positive.

## Reproduce the tables

Run `python analysis/structure_scores.py` from the repository root. The [script](../analysis/structure_scores.py) checks the split sizes, per-task cutoff metrics and matched comparisons using the [task table](../results/structure-four-view.csv.gz). It requires only Python and the repository files.

There were 4,510,230 test observations across tasks, including 3,634,128 classification decisions. An observation can contribute to several tasks. A separate replay of the fitted coefficients with FP64 accumulation reproduced the archived primary scores for all 2,245 tasks. The repository contains aggregate task statistics. Individual records and embedding caches remain outside the release.
