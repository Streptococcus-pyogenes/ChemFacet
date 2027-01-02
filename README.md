![ChemFacet · a small molecule and a protein visualized in the prototype](assets/chemfacet.jpg)

**ChemFacet is a desktop screening tool in development for small molecules and proteins.** It brings molecular structures, protein sequences and property predictions into one local workspace.

ChemFacet accepts SMILES strings, amino acid sequences and protein backbone coordinates. Each encoder produces features that thousands of linear predictors can share. The [local app](app/) runs the two language models. The [structure command](models/structure.md#predict-from-coordinates) runs directly on coordinates.

[Prototype](#prototype) · [Models](#model-design) · [Folding and inverse folding](#protein-folding-and-inverse-folding) · [Structure results](#protein-structure) · [Code](SOURCE.md) · [Weights](weights/) · [Results](results/) · [Training loss](#training-loss) · [Research notes](#research-notes)

## Prototype

Follow the [local setup guide](app/) to run the released models on new SMILES strings and protein sequences using a CPU. For a quick preview, download [ChemFacet.html](app/ChemFacet.html) using **Download raw file** and open it in a browser.

The interface accepts pasted inputs and files, links structural views to individual atoms or residues, and exports results. Selecting a molecule or sequence runs its model locally. The screenshots show an earlier version of the examples.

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

**Figure 1.** This overview shows the two language models and coordinate reconstruction during pretraining. [The four-view pipeline](models/structure.md#four-view-features) follows the structure encoder through downstream prediction. [View SVG](assets/figures/01-overview.svg)

| Model and architecture | Pretraining | Training curves |
|---|---|---|
| [SMILES language model](models/smiles.md) | UniChem · 4 causal epochs, then 2 masked epochs | [SMILES loss](models/smiles.md#training-loss) |
| [Protein sequence model](models/protein.md) | UniRef50 · 2 causal epochs, then 11 masked epochs | [Sequence loss](models/protein.md#training-loss) |
| [Protein structure encoder](models/structure.md) | ESMFold2 and PDB · 14 epochs of masked coordinate reconstruction | [Coordinate loss](models/structure.md#training-loss) |

### Protein folding and inverse folding

I built two 172M-parameter models from the same pretrained encoders. For folding, I froze the sequence encoder and trained the structure network. For inverse folding, I reversed their roles.

| Model | Input | Prediction | Source |
|---|---|---|---|
| [Folding](models/folding/) | Amino acid sequence | 3D backbone coordinates for N, Cα and C | [Model](models/folding/code/fold_model.py) · [Training](models/folding/code/train.py) |
| [Inverse folding](models/inverse-folding/) | 3D backbone coordinates | Amino acid scores at each residue | [Model](models/inverse-folding/code/model.py) · [Training](models/inverse-folding/code/train.py) |

**In development.** Both folders include architecture diagrams, training settings and optimized source code. Weights and final evaluations for these two models are pending. The desktop prototype still uses reference structures and sequences for its examples.

## Downstream experiments

### SMILES and protein sequences

How much does learning a sparse representation help? I compared the original hidden states, a trained sparse autoencoder (SAE) and a fixed random projection. I kept the data split and linear prediction task the same across all three representations.

![Three feature maps compared on 8,837 tasks. Random Top-K has the highest summary score in all five groups. The last column reports paired differences.](assets/figures/05-downstream.png)

**Figure 5.** Classification uses mean average precision (AP). Regression uses median R². The last column takes the difference within each task before summarizing. [View SVG](assets/figures/05-downstream.svg)

The comparison covers **8,837 tasks** across the two language models. Each task had scores for all three representations. The prototype counts in Figure 1 describe its own catalog. For positive–unlabeled tasks, AP measures how well the model retrieves recorded annotations among unlabeled examples.

Across 268 protein binary tasks, mean AP reached **0.7735** with both random projection biases set to zero. The [earlier control](notes/002-protein-controls.md) retained the SAE’s learned input bias and reached **0.7729**. The rankings vary by task family.

### Protein structure

Rotating the same protein changed which features reached the linear predictors. I aligned each backbone with its principal axes and encoded four orientations to resolve the sign ambiguity. I then combined their feature means and standard deviations. This improved **1,788 of 2,245 tasks** over one orientation on the same train, calibration and test splits.

![A protein rotated by 0, 5, 15, 45 and 90 degrees. Mean single-view cosine similarity across 4,096 structures falls from 1.0000 to 0.4639.](assets/figures/structure-rotation.png)

The upper row shows one backbone. The bars show the mean cosine similarity of the original single-view features after rotation over 4,096 test structures. [Four-view architecture](models/structure.md#four-view-features) · [Rotation tests](notes/004-structure.md)

| Test metric | Tasks | Single view | Four views | Sequence |
|---|---:|---:|---:|---:|
| Mean AP, explicit labels | 268 | 0.5873 | 0.7162 | **0.7721** |
| Mean annotation AP, positive–unlabeled | 1,109 | 0.4690 | 0.5297 | **0.7253** |
| Median R², regression | 868 | 0.0125 | 0.0164 | **0.0572** |

The sequence model led overall. The structure model scored higher on all eight secondary structure content tasks. Each row compares the models on the same test examples within each task. Training and calibration coverage differed between encoders. Only 54 tasks had identical splits throughout.

[Predict from coordinates](models/structure.md#predict-from-coordinates) · [Per-task results](results/structure-four-view.csv.gz) · [Read the experiment on Medium](https://medium.com/@hnai06290225/downstream-prediction-with-chemfacets-protein-structure-encoder-13a47a1905a7)

### Released predictors

| Input | Single input | Pairs | Interface |
|---|---:|---:|---|
| SMILES | 6,766 | — | [App](app/) |
| Protein sequence | 2,243 | 2 | [App](app/) for single sequences |
| Protein backbone | 2,243 | 2 | [Python](scripts/structure_predict.py) |

The two protein encoders cover the same task IDs using separate weights. The [released predictors](weights/) use a fixed Random Top-K projection with seed 20261210. The [task tables](results/) map each predictor to its file and held-out metrics.

All **5,107 classifiers** use a sigmoid cutoff of **0.5**. A score at or above the cutoff gives **O**. Lower scores give **X**. Positive–unlabeled tasks measure recovery of recorded annotations. See [language model decisions](notes/003-thresholds.md) and [structure decisions](notes/004-structure.md#classification-at-05).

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

**[04  ·  How does orientation affect structure predictions?](notes/004-structure.md)**<br>
Four views made the features more stable under rotation. The note compares the two structure representations with the sequence model across 52 datasets.

## Reproduce an analysis

Both analyses use the Python standard library and the committed [score tables](results/). Run them from the repository root without downloading model weights.

```sh
python analysis/thresholds.py
python analysis/structure_scores.py
```

The first checks the language model classifiers at 0.5. The second reproduces the structure comparisons and verifies the structure classifiers at the same cutoff.

## Development

All three encoders have downstream evaluations. The local app runs SMILES and sequence inference and visualizes supplied structures. The Python interface predicts properties from supplied coordinates. [Folding and inverse folding](#protein-folding-and-inverse-folding) are separate research models under development.

The [download guide](weights/) lists the files for the released encoders and downstream predictors on [GitHub Releases](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/tag/v0.2.0). Training datasets, embedding caches and intermediate checkpoints stay outside the repository.

## License

The [MIT License](LICENSE) covers original ChemFacet code, weights, research notes, evaluation results and figures. Third-party materials retain their own terms. See the [tokenizer attribution](assets/) and [example credits](app/CREDITS.md).
