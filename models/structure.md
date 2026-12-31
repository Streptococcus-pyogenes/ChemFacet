[ChemFacet](../README.md) / [Models](../README.md#model-design)

# Protein structure encoder

The encoder takes backbone coordinates without amino acid identities. During pretraining it recovers masked atoms. For downstream prediction I freeze the encoder and use its ninth block to represent each structure.

[Predict from coordinates](#predict-from-coordinates) · [Test results](../notes/004-structure.md) · [Weights](../weights/) · [Pretraining on Medium](https://medium.com/@hnai06290225/pretraining-chemfacets-protein-structure-encoder-8fb74496956b)

## Pretraining

![Backbone positions and visibility flags enter a 12-block structure encoder. A coordinate head predicts the masked atoms. The learning-rate curve spans 807,512 updates.](../assets/figures/04-structure.png)

**Figure 4.** The encoder has 75,651,849 parameters. The learning-rate trace follows the optimizer updates recorded over 14 epochs. [View SVG](../assets/figures/04-structure.svg)

Each residue contributes the coordinates of N, Cα and C and one visibility flag for each atom. I center the visible positions and rotate the structure at random during training. A linear layer projects the 12 inputs into 768 dimensions. Eight learned register tokens accompany the residues.

The mask rate varies from 30% to 90% per structure. A coordinate head reads the masked positions after block 12. Only observed target atoms contribute to the loss.

## Training loss

![Training MSE and validation MSE on two ESMFold2 sets and one PDB set.](../assets/figures/structure-loss.png)

**Figure 6C.** The training curve summarizes 16,172 logged values with a centered 101-record median. The validation plots show mean squared error per coordinate. [View SVG](../assets/figures/structure-loss.svg)

The training curve still shows occasional large spikes late in the run. The gap at epoch 12 marks a change in the training context and in the number of evaluated PDB atoms. The second ESMFold2 series begins with a fresh evaluation of the epoch 12 checkpoint.

## What the error measures

| Validation set at 60% masking | Coordinate MSE (Å²) | Atom RMSD (Å) | Weight |
|---|---:|---:|---:|
| ESMFold2 · original set | 0.236318 | 0.8420 | 45% |
| ESMFold2 · added set | 0.312290 | 0.9679 | 45% |
| PDB | 5.706329 | 4.1375 | 10% |

For each set, atom RMSD is the square root of three times the coordinate MSE. The weighted mean of the three RMSDs reached **1.2282 Å** at epoch 14. The PDB error was substantially higher than either ESMFold2 error. These measurements describe reconstruction given a partially observed backbone.

## Final training phase

The training context grew from 8,192 to 32,768 tokens at epoch 12. Epochs 13 and 14 added ESMFold2 structures and each began with a 5,000-update warmup. Weighted RMSD fell from 1.2558 Å at epoch 12 to 1.2393 Å at epoch 13 and 1.2282 Å at epoch 14. The [final checkpoint](../weights/) also had the lowest validation error.

## Four-view features

<p align="center">
  <img src="../assets/figures/structure-views.png" width="650" alt="Four right-handed PCA views pass through the same frozen encoder. Each yields 32,768 features. Their means and population standard deviations form a 65,536-dimensional vector.">
</p>

PCA fixes the order of the principal axes but leaves their signs ambiguous. I use the four sign choices that preserve handedness. Rearranging these views leaves their mean and population standard deviation unchanged. See the [rotation tests and performance comparison](../notes/004-structure.md).

The [extractor](../scripts/structure_topk_extract.py) keeps every residue position through attention. Max pooling excludes register tokens and residues missing all three atoms. It processes the projection in blocks to limit temporary memory. Each view still attends over the full input. Available memory and attention runtime determine what fits. The training context describes the original run.

## Predict from coordinates

Use Python 3.11 from the repository root. The same encoder and projection serve every task.

```sh
python -m pip install "numpy>=1.26" "torch>=2.5" "safetensors>=0.4"
python weights/download.py structure.safetensors structure-directions-bf16.npy heads-structure-frame4-20261210-p05.zip
python -m scripts.structure_predict backbone.npy --task secnet_dssp:dssp_alpha_fraction_observed
python -m scripts.structure_predict backbone.npy > predictions.csv
python -m scripts.structure_predict backbone.npy --partner second.npz > pair-predictions.csv
```

Supply one protein per file in residue order. Coordinates are in ångströms.

| File | Contents |
|---|---|
| `.npy` | Array shaped `(L, 3, 3)` with atoms ordered N, Cα, C and axes x, y, z. Use NaN for missing atoms. |
| `.npz` | The same array named `coords`. Add a Boolean `atom_mask` of shape `(L, 3)` for zero-filled missing atoms. True means observed. |

Keep a row with all flags false for an entirely missing residue if its position is known. The [app viewer](../app/) shows a Cα trace. For the closest match to the evaluation inputs, supply all available backbone atoms.

The [command](../scripts/structure_predict.py) runs on CPU by default. Add `--device cuda` for CUDA. The archived run used BF16 and FlashAttention. Other kernels can produce small numerical differences that affect which features enter the top 64. The download includes the original BF16 projection because a seed alone can produce different matrices across PyTorch builds.

One input returns **2,243** rows. Two inputs return the **two BioPlex** association predictions using the absolute difference and elementwise product of the two feature vectors. Repeat `--task` to select several [task IDs](../results/structure-four-view.csv.gz) for the chosen input type.

For regression, `prediction` is the numeric output. For classification, `prediction` is **O** when `logit ≥ 0` and **X** otherwise. The corresponding `sigmoid` cutoff is 0.5. These scores are uncalibrated. Positive–unlabeled classifiers rank recorded annotations, and an X does not establish biological absence.

Run `python -m unittest discover -s tests -v` for PCA, masking, attention and integration checks. Use `python analysis/structure_scores.py` to reproduce the [held-out comparisons](../notes/004-structure.md) without downloading any weights.

[Protein sequence model](protein.md) · [SMILES model](smiles.md) · [All training curves](../README.md#training-loss)
