[ChemFacet](../../README.md) / [Protein models](../../README.md#protein-folding-and-inverse-folding) / [Inverse folding](../inverse-folding/)

# Protein folding

**In development** · [Model](code/fold_model.py) · [Training](code/train.py) · [Inference](code/infer.py)

The [structure encoder](../structure.md) learned to fill gaps in a partially observed backbone. Folding starts from an amino acid sequence alone. The model predicts the positions of three backbone atoms per residue, N, Cα and C.

## Architecture

```mermaid
flowchart TD
    seq["Amino acid sequence"] --> enc["Frozen sequence encoder"]
    enc --> mix["Learned mixture of 13 states"]
    mix --> blocks["12 trainable structure blocks"]
    xyz["Noisy backbone coordinates"] --> blocks
    time["Flow time"] --> blocks
    blocks --> head["Velocity head"]
    head --> step["Update N, Cα and C coordinates"]
    step -. next step .-> blocks
```

I keep the sequence features fixed while the coordinates change. The [sequence encoder](../protein.md) supplies the input embedding and the outputs of all 12 layers. A learned mixture combines them separately for each of the 768 channels.

The trainable network starts from the structure encoder. Each block reads from two streams, one carrying the sequence features and the other carrying the current geometry. Gates distribute the attention and feed-forward updates across both streams. The last read feeds a nine-value head, one 3D velocity for each atom. The [inference routine](code/infer.py) integrates these velocities while reusing the sequence features.

## Training record

| Setting | Value |
|---|---|
| Parameters | 172,030,985 total · 96,353,033 trainable |
| Objective | Flow matching with a smooth local distance difference test (lDDT) loss |
| Hardware | 4 × NVIDIA RTX A6000 |
| Planned schedule | 8 epochs · 237,018 optimizer updates |
| Packed batch budget | 65,536 slots per GPU per update |
| Optimizers | Muon and AdamW · BF16 computation |

The [optimized training path](code/optimized.py) reuses encoder features for identical chains within a batch. [Fused kernels](code/fast_model.py) handle updates to the two streams. The [parallel loader](fold_input.py) prepares upcoming batches while preserving the order of the training plan.

## Source scope

This snapshot contains the [network](code/fold_model.py), [loss](code/fold_loss.py), [optimizer](code/fold_optimizer.py), [training loop](code/train.py) and [coordinate prediction code](code/infer.py). The original run used this directory as its working directory and `code/` on the Python import path. The [initialization checksums](init.sha256) refer to the two parent encoders.

The [shared data split and dependencies](../../SOURCE.md#folding-and-inverse-folding) describe the training environment. Folding weights and final evaluation results are pending.
