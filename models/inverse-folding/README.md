[ChemFacet](../../README.md) / [Protein models](../../README.md#protein-folding-and-inverse-folding) / [Folding](../folding/)

# Protein inverse folding

**In development** · [Model](code/model.py) · [Training](code/train.py) · [Input pipeline](input_pipeline.py)

Inverse folding starts with backbone coordinates and scores the 20 standard amino acids at each position. Multiple sequences can be compatible with a backbone. Sequence recovery measures agreement with the recorded sequence.

## Architecture

```mermaid
flowchart TD
    xyz["Backbone coordinates and atom mask"] --> frame["One PCA frame per complex"]
    frame --> enc["Frozen structure encoder"]
    enc --> mix["Learned mixture of 13 states"]
    mix --> blocks["12 trainable sequence blocks"]
    seq["Masked sequence"] --> blocks
    time["Flow time"] --> blocks
    blocks --> head["20 amino acid scores per residue"]
```

I use a single coordinate frame for all chains in a complex to preserve their relative positions. The [structure encoder](../structure.md) stays frozen. A learned mixture combines its input representation and the outputs of its 12 blocks.

The trainable network starts from the [sequence model](../protein.md). It keeps the structural features and the masked sequence in two streams. Each attention and feed-forward sublayer reads from both and writes gated updates back to them. The final read produces one score per amino acid at each residue.

## Training record

| Setting | Value |
|---|---|
| Parameters | 172,039,424 total · 96,394,496 trainable |
| Objective | Masked discrete flow matching · cross-entropy at masked positions |
| Hardware | 1 × NVIDIA H100 PCIe |
| Planned schedule | 8 epochs · 236,279 optimizer updates |
| Packed batch budget | 131,072 slots per physical batch · 2 batches per update |
| Optimizers | Muon and AdamW · BF16 computation |

For routine validation, the [trainer](code/train.py) masks the entire sequence and measures cross-entropy and recovery in one forward pass. This measures single-pass prediction. A multi-step sampler would require a separate evaluation.

## Source scope

The snapshot includes the [network](code/model.py), [coordinate reader](code/reader.py), [optimized operations](code/fast_ops.py), [optimizer](code/bench_opt.py) and [training loop](code/train.py). The [parallel loader](input_pipeline.py) maps the data files once and passes batches to the trainer in their original order.

The original run used this directory as its working directory and both `code/` and `code/ref/` on the Python import path. The [initialization checksums](code/ref/init.sha256) refer to the two parent encoders. See the [shared data split and dependencies](../../SOURCE.md#folding-and-inverse-folding). Inverse folding weights and final evaluation results are pending.
