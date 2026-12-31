# What changes when every classifier uses 0.5?

The app reports **O** for a sigmoid score of **0.5 or higher** and **X** below it. Equivalently, a logit of zero belongs to O. This rule also determines the held-out results for every released classifier. A sigmoid score of 0.8 is an uncalibrated model output. Interpreting it as an 80% probability would require a separate calibration study.

## Test results for the released predictors

The 3,730 SMILES and protein sequence classifiers share one cutoff. The [structure results](004-structure.md) report the 1,377 structure classifiers separately. Each task has its own linear weights on the frozen layer 9 Pure Random Top-K representation, seed 20261210. The table covers 31,452,364 task–example decisions. A molecule or protein can appear in more than one task.

| Panel | Tasks | Tasks with defined precision | Mean precision | Mean recall | Macro F1 | Pooled F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMILES | 2,353 | 2,258 | 0.7817 | 0.5833 | 0.6102 | 0.6683 |
| Protein, explicit positive and negative labels | 268 | 264 | 0.7808 | 0.6668 | 0.6888 | 0.7983 |
| Protein, positive–unlabeled | 1,107 | 1,092 | 0.6401 | 0.7765 | 0.6362 | 0.5665 |
| Protein pairs, positive–unlabeled | 2 | 2 | 0.1174 | 0.9980 | 0.2100 | 0.2118 |

Precision is undefined for the 114 tasks with no positive calls. Mean precision omits those tasks. Recall and F1 include them because every test set has at least one recorded positive. **Macro F1** gives each task equal weight. **Pooled F1** adds the confusion counts before computing F1, so tasks with larger test sets carry more weight.

## Reading the labels

The molecular panel includes 2,217 source-labeled tasks and 136 annotation controls. Protein PN tasks have explicit positive and negative labels. For positive–unlabeled (PU) tasks and annotation controls, the comparison is between recorded and unrecorded examples in the test sample. A missing annotation may conceal a true positive.

The two protein-pair classifiers illustrate the tradeoff. At this cutoff they recover nearly every recorded pair and also flag most of the unrecorded pairs. Their results are reported separately because the app accepts one protein sequence at a time.

## Reproduction

Run `python analysis/thresholds.py` from the [repository root](../README.md). The script uses the standard library. It matches [confusion counts](../analysis/counts.csv) to the [released scores](../results/seed-20261210.csv.gz) by domain and task ID, checks the test sizes and cutoffs, verifies each metric and prints the table above.

AP and AUROC use the original continuous rankings. The fixed-cutoff counts use the held-out logits for the exported predictors. Replaying exported weights at their stored precision can yield small differences in the ordering of nearly tied scores. The regression tasks have no decision cutoff.

[Back to ChemFacet](../README.md)
