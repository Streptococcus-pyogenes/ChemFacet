[ChemFacet](../README.md) / [Models](../README.md#model-design)

# SMILES language model

The same molecule can have several valid SMILES strings. I trained on randomized spellings, then evaluated how often the model could fill every blank in the original string. It recovered **94.07% of masked tokens** and every masked token in **57.20% of eligible molecules**. [See the reconstruction analysis](../notes/001-smiles-reconstruction.md).

![SMILES tokens enter a 12-block Transformer. Block 9 supplies features for property prediction. Block 12 feeds a separate language modeling head.](../assets/figures/02-smiles.png)

**Figure 2.** Causal training predicts the next token. Masked training uses context on both sides of each hidden token. [View SVG](../assets/figures/02-smiles.svg)

## Training loss

![SMILES causal and masked training loss over the first 2,000 steps and the remaining updates. Final fixed validation cross-entropy is 0.6285 for the causal model and 0.1572 for the masked model.](../assets/figures/smiles-loss.png)

**Figure 6A.** The upper panels show logged batch losses. The lower panels summarize up to 101 neighboring records with the median and the 10th–90th percentiles. [View SVG](../assets/figures/smiles-loss.svg)

The black points track the same 10,000 validation molecules throughout training. Each objective starts a new step counter and has its own target tokens. Cross-entropy (CE) is lower when the model assigns more probability to those targets.

| Objective | Final step | Final subset CE | Selected step | CE at selection |
|---|---:|---:|---:|---:|
| Causal | 92,008 | 0.628523 | 86,000 | 0.628360 |
| Masked | 46,004 | 0.157210 | 46,000 | 0.157206 |

The selected causal weights initialized masked training. I used the masked checkpoint at step 46,000 for the reconstruction analysis and the frozen encoder. At step 46,004, the model reached **0.161500 CE** across 188,337 validation molecules.

## What the encoder learns

I trained the 76,120,320 model parameters from scratch on 188,425,089 UniChem training rows. The tokenizer adapts ChemFM-3B and adds a mask token. It has 267 registered IDs. The input embedding and the output head each have 320 rows and separate weights.

Each epoch samples one randomized SMILES view per source row. If the new spelling fails or exceeds the 4,096-token context, the original string is used. During masked training each eligible token has a 30% chance of being hidden.

## From tokens to properties

The app takes 768 features per token from block 9. A fixed random projection with seed 20261210 expands each normalized token to 32,768 coordinates. It keeps up to 64 positive activations per token and pools their maxima across the molecule, excluding the end token. Each linear predictor reads this pooled vector.

The prototype lists 2,353 classification tasks and 4,413 regressions. The [downstream comparison](../README.md#downstream-experiments) also evaluates the original features and a trained sparse autoencoder.

[Protein sequence model](protein.md) · [Structure encoder](structure.md) · [All training curves](../README.md#training-loss)
