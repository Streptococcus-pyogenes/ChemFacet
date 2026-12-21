[ChemFacet](../README.md) / [Models](../README.md#model-design)

# Protein sequence model

One pass through the frozen encoder gives a feature vector for each residue. I use those vectors to predict properties of the whole protein from its amino acid sequence. The model takes sequence tokens as input. The [structure encoder](structure.md) handles coordinates separately.

![A 12-block protein Transformer with 768 hidden channels and an output head with 64 logits. The schedule shows two causal and eleven masked epochs.](../assets/figures/03-protein.png)

**Figure 3.** The model has 75,727,104 parameters. The context limit increases from 8,192 to 47,540 tokens in the last epoch. [View SVG](../assets/figures/03-protein.svg)

## Training loss

![Loss by optimizer step for both objectives. Final fixed validation cross-entropy is 2.4792 for causal modeling and 2.3218 for masked modeling.](../assets/figures/protein-loss.png)

**Figure 6B.** Training records average token losses within each logging interval. The lower panels show their local median and 10th–90th percentiles over up to 101 records. [View SVG](../assets/figures/protein-loss.svg)

The step counter resets between the causal and masked objectives. Within each objective, the plots accumulate updates across training runs. The fixed validation subset contains 10,000 examples. Masked validation keeps the mask rate at 15% throughout.

| Objective | Updates | Fixed validation CE at step 2,000 | Final fixed validation CE |
|---|---:|---:|---:|
| Causal | 188,315 | 2.728543 | 2.479163 |
| Masked | 1,007,306 | 2.526154 | 2.321791 |

The causal checkpoint at cumulative step 188,158 initialized masked training. The frozen model uses the final masked checkpoint from epoch 11. Its cross-entropy (CE) on the full validation split was **2.329434**. Training loss for steps 8,231–8,236 of masked training was unavailable after a restart.

## Reading the changes in the curve

I pretrained on 38,762,511 sequences from UniRef50 release 2026_03. Two changes affect how to read the masked training curve.

- **Epoch 8.** After seven epochs of fixed 15% masking, I sampled a rate between 5% and 25% for each sequence. The training curve shifts at this point while the validation protocol stays fixed.
- **Epoch 11.** I switched from windows of up to 8,192 tokens to full sequences up to 47,540 tokens, including the start and end tokens.

## From residues to functions

For the prototype, a fixed random projection maps each 768-dimensional block 9 state to 32,768 coordinates. Both biases are zero. The model keeps up to 64 positive activations per residue, then takes the maximum of each coordinate across residues. Start and end tokens are excluded.

The prototype contains 268 binary tasks, 1,107 positive–unlabeled annotation tasks and 868 regressions. The research comparison includes 1,109 annotation tasks. For these tasks, unrecorded labels remain unknown.

[Why the random control changed](../notes/002-protein-controls.md) · [SMILES model](smiles.md) · [All training curves](../README.md#training-loss)
