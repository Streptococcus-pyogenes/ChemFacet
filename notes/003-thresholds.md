# What changes when every classifier uses 0.5?

The prototype displays a positive call when the sigmoid score reaches **0.5**. A score of 0.8 is a model output. Interpreting it as an 80% probability would require a separate calibration study.

I compared the fixed rule with choosing a separate threshold for each task. For both policies, I kept the model and test examples fixed. Only the conversion from a continuous score to a binary call changed.

## Results on the test splits

![Tuning lowered mean precision and raised mean recall in both panels. The horizontal axis runs from 0.5 to 0.9.](../assets/precision-recall.svg)

| Panel | Policy | Mean precision | Mean recall | Macro F1 | Pooled F1 |
|---|---|---:|---:|---:|---:|
| SMILES · 2,353 tasks | Fixed at 0.5 | 0.7386 | 0.5899 | 0.6149 | 0.6710 |
| SMILES · 2,353 tasks | Tuned | 0.6521 | 0.7275 | 0.6744 | 0.6252 |
| Protein · 268 tasks | Fixed at 0.5 | 0.7692 | 0.6668 | 0.6888 | 0.7983 |
| Protein · 268 tasks | Tuned | 0.7217 | 0.8413 | 0.7593 | 0.8030 |

### Why did the molecular results move in opposite directions?

**Macro F1** gives each task one vote. Tuning helped 1,618 molecular tasks, hurt 573 and left 162 unchanged. The mean improved by 0.0595.

**Pooled F1** sums the confusion counts first. Here the tuned thresholds recovered 176,686 additional positives and added 514,585 false positives. Tasks with many decisions can move this result considerably. Pooled F1 fell by 0.0458.

The prototype uses a common cutoff so a reader can see how the displayed score maps to the call. Fixed thresholds gave higher mean precision in these panels. Tuned thresholds gave higher mean recall. For a real screening decision, the relative cost of missed positives and unnecessary follow-up matters.

## Evaluation design

- **Selection.** For each task, the tuned policy used the threshold with the highest validation F1, choosing the larger threshold in a tie. Test labels were reserved for evaluation.
- **Molecules.** The analysis used a scaffold split and sparse autoencoder features. The full panel includes tasks with single-class splits and proxy labels. In the stricter 2,307-task subset, macro F1 rose from 0.6099 to 0.6702.
- **Proteins.** The analysis used a sequence-cluster split, random Top-K features from one seed and tasks with explicit positive and negative labels. The positive–unlabeled and regression panels are excluded.
- **Averaging.** Precision and recall are unweighted means across tasks. The calculation assigns zero to ratios with zero denominators.

## Reproduction

Run `python analysis/thresholds.py` from the [repository root](../README.md).

```text
Panel     Tasks   Policy   Precision   Recall   Macro F1   Pooled F1
SMILES     2353   0.5        0.7386   0.5899     0.6149      0.6710
SMILES     2353   tuned      0.6521   0.7275     0.6744      0.6252
Protein     268   0.5        0.7692   0.6668     0.6888      0.7983
Protein     268   tuned      0.7217   0.8413     0.7593      0.8030
```

Each row of [counts.csv](../analysis/counts.csv) identifies a task by a panel-local number and supplies true positives, false positives, false negatives and true negatives under both policies. The [script](../analysis/thresholds.py) checks that the number of examples and positives stays constant across the two policies. These counts reproduce the main table. Repeating the threshold search or the stricter subset analysis would require additional data.

[Back to ChemFacet](../README.md)
