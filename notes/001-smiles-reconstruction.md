# ChemFacet 001 · How often did the model reconstruct the whole molecule?

**10 November 2026 · Validation analysis · SMILES MLM, 76.1M parameters**

The model recovered **94.07% of masked tokens**. It recovered every missing token in **57.20% of eligible molecules**. Allowing alternate SMILES that encode the same structure raised that figure to **57.63%**.

## One set of predictions, three scoring rules

I evaluated the selected MLM checkpoint at update 46,000 on 188,337 original SMILES from the structure-based UniChem validation split. I sampled masks with probability 0.30 per eligible token, held them fixed for each row, and filled all masked positions in one pass. Special tokens were excluded. The selection subset overlaps this split.

| Question | Numerator | Denominator | Result |
|---|---:|---:|---:|
| Was each hidden token predicted correctly? | 2,676,428 | 2,845,295 tokens | 94.0650% |
| Did every prediction in the molecule match? | 107,717 | 188,309 molecules | 57.2023% |
| Was the same isomeric structure recovered? | 108,530 | 188,309 molecules | 57.6340% |

Twenty-eight rows had no masked tokens. I excluded them from molecule-level scoring. For strings with a token mismatch, I compared canonical isomeric SMILES using RDKit. The structural score includes 813 alternate spellings of the same structure.

![Two mismatches from validation. A predicted chlorine replaced bromine in one example and a carbon replaced nitrogen in the other.](../assets/masked-smiles.png)

*Each row shows a reference on the left and a reconstruction on the right. Both predictions change the molecular structure.*

## Accounting for every eligible molecule

| Mutually exclusive outcome | Count | Share |
|---|---:|---:|
| Every masked token correct | 107,717 | 57.20% |
| Different tokens, same isomeric structure | 813 | 0.43% |
| Same connectivity, different stereochemistry | 865 | 0.46% |
| Valid SMILES, different connectivity | 56,506 | 30.01% |
| Could not be parsed by RDKit | 22,408 | 11.90% |
| Total | 188,309 | 100.00% |

## Where did errors concentrate?

I grouped each masked token by the length of the contiguous masked span containing it.

| Span length | Wrong tokens | Masked tokens | Error rate |
|---:|---:|---:|---:|
| 1 | 60,180 | 1,416,144 | 4.25% |
| 2 | 48,356 | 835,998 | 5.78% |
| 3 | 29,625 | 366,576 | 8.08% |
| 4 or more | 30,706 | 226,577 | 13.55% |

Longer spans had a higher error rate. Isolated masks still accounted for the largest absolute number of errors because they were much more common. A controlled follow-up could hold the molecule and total mask count fixed while varying the spacing of masks. This analysis alone cannot isolate the effect of adjacency.

## Model and evaluation details

I trained a 12-layer Transformer with 76,120,320 parameters on 188,425,089 UniChem training rows. Four epochs of autoregressive training preceded two epochs of masked language modeling. I adapted the tokenizer from ChemFM/ChemFM-3B. A fixed subset of 10,000 validation molecules informed checkpoint selection.

- Original MLM checkpoint SHA-256 — `ba8ac53f7f0583f0680a6f277a1bd88616a5adc52d6264fae67e0855dfedf065`
- Split manifest fingerprint — `fe56ea5b6b8e38988d3ffdcca1189d1901081d49e56c57a8d6b4752096acb10f`
- Mask seed — `20261108`, validation domain, epoch 0, fixed per source row
- Precision — BF16 inference with FP32 softmax
- Scope — checkpoint-selection validation data. Free generation, property prediction and held-out test performance require separate evaluations.

[SMILES model and training curves](../models/smiles.md) · [Back to ChemFacet](../README.md)
