[ChemFacet](../README.md) / [Models](../README.md#model-design)

# Protein structure encoder

Given a partially observed protein backbone, how accurately can the model recover the hidden coordinates? After 14 epochs, the weighted validation error was **1.228 Å RMSD** with 60% masking. This experiment starts with a structure whose visible atoms provide spatial context. Predicting a full structure from an amino acid sequence remains a separate goal.

![Backbone positions and visibility flags enter a 12-block structure encoder. A coordinate head predicts the masked atoms. The learning-rate curve spans 807,512 updates.](../assets/figures/04-structure.png)

**Figure 4.** The encoder has 75,651,849 parameters. The learning-rate trace follows the optimizer updates recorded over 14 epochs. [View SVG](../assets/figures/04-structure.svg)

## Training loss

![A logarithmic training plot shows 16,172 recorded losses including spikes late in training. Linear validation plots separate two ESMFold2 sets from PDB.](../assets/figures/structure-loss.png)

**Figure 6C.** Training and validation use mean squared error (MSE) per coordinate. The blue training curve shows the median of up to 101 nearby records. [View SVG](../assets/figures/structure-loss.svg)

The training median falls quickly, with occasional large spikes even late in the run. The validation panels separate data sources because their errors differ substantially. At epoch 12 the context limit increased and the number of evaluated PDB atoms changed. The gap marks that boundary. The second ESMFold2 validation set starts with a fresh evaluation of the epoch 12 checkpoint.

## What the error measures

For each protein residue, the model receives nine coordinate values for the N, Cα and C atoms and three visibility flags. I center each structure on its visible atoms and apply a random rotation. A linear projection maps 12 inputs to 768 channels. Each structure also gets eight learned register tokens.

During training, the mask rate ranges from 30% to 90% per structure. The output head reads masked positions after block 12. Only atoms with known target coordinates contribute to the loss.

| Final validation set | Coordinate MSE (Å²) | Atom RMSD (Å) | Weight |
|---|---:|---:|---:|
| ESMFold2 · original set | 0.236318 | 0.8420 | 45% |
| ESMFold2 · added set | 0.312290 | 0.9679 | 45% |
| PDB | 5.706329 | 4.1375 | 10% |

MSE averages over the three coordinate axes. For each set, atom RMSD equals the square root of three times the coordinate MSE. I then take the weighted mean of the three RMSDs. The higher PDB error matters when interpreting the overall score.

## Final training phase

The context limit grew from 8,192 to 32,768 tokens at epoch 12. Epochs 13 and 14 added ESMFold2 structures and each began with a 5,000-update warmup. On the same three validation sets, weighted RMSD fell from 1.2558 Å at the epoch 12 checkpoint to 1.2393 Å after epoch 13 and 1.2282 Å after epoch 14.

The best and final checkpoints coincide. The [downstream comparison](../README.md#downstream-experiments) covers the SMILES and protein sequence models only.

[Protein sequence model](protein.md) · [SMILES model](smiles.md) · [All training curves](../README.md#training-loss)
