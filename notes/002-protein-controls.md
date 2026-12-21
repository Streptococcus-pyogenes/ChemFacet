# ChemFacet 002 · Did learning the sparse features improve prediction?

**10 December 2026 · Protein representations · Classification**

I compared three representations on the same 268 tasks with explicit positive and negative labels. The question was whether the gain over the original embeddings also held up against a random Top-K control.

| Representation | Mean AP across tasks |
|---|---:|
| Original embeddings | 0.7465 |
| Learned sparse autoencoder (SAE) features | 0.7653 |
| Random Top-K features, averaged over three seeds | 0.7729 |

AP measures how well a model ranks positive examples ahead of negatives across decision thresholds. Each task receives the same weight here.

The SAE gained 0.0187 AP over the original embeddings. The random control gained 0.0264. The SAE beat the seed-averaged control on 82 of 268 tasks.

The random projection in this experiment retained the SAE’s learned input bias. A [later comparison](../README.md#downstream-experiments) set both biases to zero and measured 0.7735 mean AP on the same 268 tasks.

## Where did the ranking change?

The two largest task families accounted for 228 of the 268 tasks. Their results pointed in different directions.

| Task family | Tasks | Original AP | SAE AP | Random Top-K AP | Tasks where SAE beat random |
|---|---:|---:|---:|---:|---:|
| HPA | 138 | 0.6497 | 0.6530 | 0.6699 | 8 |
| CATH | 90 | 0.8149 | 0.8594 | 0.8567 | 52 |

HPA alone accounted for more than half the tasks, so its result carried substantial weight in the task average. On CATH, the SAE narrowly led the random control. The overall ranking hides this reversal.

## What the comparison supports

An improvement over the original embeddings leaves open how much of the gain comes from learning the sparse representation. A random control also improved predictive performance here. Assessing whether people can interpret the learned features requires a separate evaluation.

## Scoring details

- Each task contributes one average precision (AP) score per representation. For the random control, I averaged the three seed scores within each task before computing the mean across tasks.
- The three random-control runs had mean APs of 0.7723, 0.7721 and 0.7743. Their seeds were `20261210`, `20261211` and `20261212`.
- This study used 268 of 2,245 tasks. It excluded 1,109 annotation tasks and 868 regression tasks because those use different scoring criteria. The prototype has a separate, slightly smaller catalog.
- Differences use unrounded scores. The comparisons are descriptive. No statistical significance claim is made.
- Comparison table SHA-256 — `4bc7eeca4208da0be0199203f87e1e04732b08281efeee35dff298eeb9612291`.

[Protein sequence model and training curves](../models/protein.md) · [Back to ChemFacet](../README.md)
