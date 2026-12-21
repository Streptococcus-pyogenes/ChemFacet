![ChemFacet · a small molecule and a protein visualized in the prototype](assets/chemfacet.jpg)

**ChemFacet is a desktop screening tool in development for small molecules and proteins.** It brings molecular structures, protein sequences and property predictions into one local workspace.

I want to make screening practical on a personal computer. A language model encodes each input once. Thousands of small predictors can then reuse the same features, and adding a new property only requires fitting another predictor.

[Prototype](#prototype) · [Models](#model-design) · [Code](SOURCE.md) · [Weights](weights/) · [Results](results/) · [Training loss](#training-loss) · [Research notes](#research-notes)

## Prototype

Follow the [local setup guide](app/) to run the released models on new SMILES strings and protein sequences using a CPU. For a quick preview, download [ChemFacet.html](app/ChemFacet.html) using **Download raw file** and open it in a browser.

The interface accepts pasted inputs and files, links structural views to individual atoms or residues, and exports results. Selecting a record runs the corresponding model locally. The screenshots show an earlier version of the examples.

<p align="center">
  <a href="assets/molecule.jpg"><img width="48%" src="assets/molecule.jpg" alt="SMILES input, a 3D molecular viewer, and the first six property and activity predictions"></a>
  <a href="assets/sequence.jpg"><img width="48%" src="assets/sequence.jpg" alt="Protein sequence, reference structure, linked residue map and function predictions"></a>
</p>

| Input | What the prototype shows |
|---|---|
| [Small molecule](assets/molecule.jpg) | Switch between 2D and 3D, select an atom, and inspect property values with units or classification scores. |
| [Protein sequence](assets/sequence.jpg) | Select a residue to locate it in the sequence map and a reference structure when one is available. |
| [Protein coordinates](assets/structure.jpg) | Inspect a Cα trace and coordinates. The example can reveal a reference sequence on request. |

The illustrated protein structures come from the Protein Data Bank, entries [1UBQ](https://www.rcsb.org/structure/1UBQ) and [1MBN](https://www.rcsb.org/structure/1MBN). The prototype labels these references separately from model predictions.

## Model design

[Training code and settings](SOURCE.md) · [Download model weights](weights/) · [Tokenizers and input statistics](assets/)

I pretrained three encoders. The SMILES and amino acid models share a Transformer design and learn separate weights. The third encoder reads partially observed 3D coordinates and reconstructs the missing positions.

![Three encoders for SMILES, amino acid sequences and protein backbone coordinates. The two language models feed linear predictors. The structure encoder reconstructs masked coordinates.](assets/figures/01-overview.png)

**Figure 1.** The prototype shows saved examples from the two language models. The structure branch shows its pretraining task. [View SVG](assets/figures/01-overview.svg)

| Model and architecture | Pretraining | Training curves |
|---|---|---|
| [SMILES language model](models/smiles.md) | UniChem · 4 causal epochs, then 2 masked epochs | [SMILES loss](models/smiles.md#training-loss) |
| [Protein sequence model](models/protein.md) | UniRef50 · 2 causal epochs, then 11 masked epochs | [Sequence loss](models/protein.md#training-loss) |
| [Protein structure encoder](models/structure.md) | ESMFold2 and PDB · 14 epochs of masked coordinate reconstruction | [Coordinate loss](models/structure.md#training-loss) |

## Downstream experiments

How much does learning a sparse representation help? I compared the original hidden states, a trained sparse autoencoder (SAE) and a fixed random projection. I kept the data split and linear prediction task the same across all three representations.

![Three feature maps compared on 8,837 tasks. Random Top-K has the highest summary score in all five groups. The last column reports paired differences.](assets/figures/05-downstream.png)

**Figure 5.** Classification uses mean average precision (AP). Regression uses median R². The last column takes the difference within each task before summarizing. [View SVG](assets/figures/05-downstream.svg)

The comparison covers **8,837 tasks** across the two language models. Each task had scores for all three representations. The prototype counts in Figure 1 describe its own catalog. For positive–unlabeled tasks, AP measures how well the model retrieves recorded annotations among unlabeled examples.

Across 268 protein binary tasks, mean AP reached **0.7735** with both random projection biases set to zero. The [earlier control](notes/002-protein-controls.md) retained the SAE’s learned input bias and reached **0.7729**. The rankings vary by task family.

### Released predictors

The [released models](weights/) use a single fixed Random Top-K projection per domain with seed 20261210. Each task has its own linear predictor. The [task index](results/) links held-out scores to the individual weight files for 6,766 molecular tasks, 2,243 single-protein tasks and two protein-pair tasks. Figure 5 summarizes the matched comparison across three seeds. The app uses the single-input predictors for both live analysis and saved examples.

All **3,730 classifiers** use a sigmoid cutoff of **0.5**. A score at or above the cutoff gives **O**. Lower scores give **X**. [Test precision, recall and F1](notes/003-thresholds.md) use the same rule. For positive–unlabeled tasks, the reference labels indicate whether an annotation was recorded.

## Training loss

![Training and validation loss by optimizer step for the SMILES and protein language models, followed by training and validation coordinate errors for the structure encoder.](assets/figures/06-loss.png)

**Figure 6.** The language panels start at step 2,000 and show token cross-entropy. The structure panels cover the entire run and use mean squared error per coordinate (Å²). [View SVG](assets/figures/06-loss.svg)

[Download the interactive loss viewer](app/loss-steps.html) with **Download raw file** and open it locally to explore individual logged steps.

The blue training curves use a centered window of up to 101 logged values. The language panels show the 10th–90th percentile band and a fixed validation subset of 10,000 examples. Each objective has its own step counter.

View the first 2,000 steps for [SMILES](models/smiles.md#training-loss) and [protein sequences](models/protein.md#training-loss), or inspect [coordinate errors by validation source](models/structure.md#training-loss).

## Research notes

**[01  ·  How often did the model reconstruct the whole molecule?](notes/001-smiles-reconstruction.md)**  
The model recovered 94.07% of masked tokens on validation. It filled every blank in 57.20% of eligible molecules. Comparing structures recovered another 813 cases where the spelling differed.

**[02  ·  Did learning the sparse features improve prediction?](notes/002-protein-controls.md)**  
Across 268 protein classification tasks, a sparse autoencoder improved mean average precision from 0.7465 to 0.7653. A random Top-K control reached 0.7729. The ranking changed across task families.

**[03  ·  What changes when every classifier uses 0.5?](notes/003-thresholds.md)**  
The fixed cutoff makes predictions comparable across the app and the released weights. See how precision, recall and F1 differ across molecular tasks, single proteins and protein pairs.

## Reproduce an analysis

Run this command from the repository root with Python 3.9 or later. It uses the standard library and [per-task confusion counts](analysis/counts.csv).

```sh
python analysis/thresholds.py
```

The script recomputes test precision, recall, macro F1 and pooled F1 at 0.5 and checks every classifier against the published score table. [See the expected output and evaluation design](notes/003-thresholds.md).

## Development

Pretraining is complete for all three encoders. The app runs local inference on SMILES strings and protein sequences. The next milestones are CPU latency and memory measurements and downstream evaluation of structure embeddings. Predicting a full structure from a sequence and a sequence from coordinates are longer-term goals.

The browser connects to a local Python server for inference. The model weights are distributed through [GitHub Releases](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/tag/v0.1.1). Training datasets and intermediate checkpoints are excluded.

## License

The [MIT License](LICENSE) covers original ChemFacet code, weights, research notes, evaluation results and figures. Third-party materials retain their own terms. See the [tokenizer attribution](assets/) and [example credits](app/CREDITS.md).
