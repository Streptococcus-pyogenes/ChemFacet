![ChemFacet · a small molecule and a protein visualized in the prototype](assets/chemfacet.jpg)

**ChemFacet is a desktop screening tool in development for small molecules and proteins.** The goal is to enter a SMILES string or a protein sequence, inspect its structure, and screen a wide range of properties on a local computer.

I want to add a new property by training a small predictor, without retraining the entire model. The molecule or protein encoder does the expensive work once, and many predictors reuse its output.

[Prototype](#prototype) · [Model design](#model-design) · [Research notes](#research-notes) · [Reproduce an analysis](#reproduce-an-analysis)

## Prototype

The interface accepts pasted inputs and files, links structural views to individual atoms or residues, and exports results. The screenshots show **saved example predictions**. Running the models on new inputs inside the desktop app is still in development.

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

![Each input passes through its own frozen encoder. Several linear predictors share the resulting embedding.](assets/architecture.svg)

I pretrained separate language models for SMILES and amino acid sequences. Keeping the encoder fixed lets me fit a linear classifier or regressor for each task, even when few examples carry that particular label. The diagram shows the shared computation. The experiments below also test different ways of transforming the embedding before fitting the predictors.

| Model | Pretraining | Prediction tasks in the prototype |
|---|---|---|
| SMILES · 76.1M parameters | UniChem · autoregressive training followed by masked language modeling | 2,353 classification and 4,413 regression |
| Protein · 75.7M parameters | UniRef50 · masked language modeling | 268 binary classification, 1,107 positive–unlabeled annotation and 868 regression |

The counts describe the example catalog. Each task has its own evaluation set and metric. For positive–unlabeled tasks, a missing annotation leaves the true label unknown.

## Research notes

**[01  ·  How often did the model reconstruct the whole molecule?](notes/001-smiles-reconstruction.md)**  
The model recovered 94.07% of masked tokens on validation. It filled every blank in 57.20% of eligible molecules. Comparing structures recovered another 813 cases where the spelling differed.

**[02  ·  Did learning the sparse features improve prediction?](notes/002-protein-controls.md)**  
Across 268 protein classification tasks, a sparse autoencoder improved mean average precision from 0.7465 to 0.7653. A random Top-K control reached 0.7729. The ranking changed across task families.

**[03  ·  What changes when every classifier uses 0.5?](notes/003-thresholds.md)**  
Tuning the decision threshold raised average F1 across molecular tasks but lowered F1 when all decisions were pooled. The two summaries answer different questions about screening.

## Reproduce an analysis

Run this command from the repository root with Python 3.9 or later. It uses the standard library and [per-task confusion counts](analysis/counts.csv).

```sh
python analysis/thresholds.py
```

The script recomputes test precision, recall, macro F1 and pooled F1 for both threshold policies. [See the expected output and evaluation design](notes/003-thresholds.md).

## Development

The next milestones are local inference for new inputs, CPU latency and memory measurements, and a structure encoder for coordinate-based predictions. Longer-term work includes predicting structure from sequence and sequence from structure.

This repository currently contains research notes, analysis code and prototype screenshots. The desktop installer, model weights and training data are outside this release.

## License

The [MIT License](LICENSE) covers all original ChemFacet materials in this repository, including code, research notes, evaluation data, figures and screenshots. Future releases of the desktop app and model weights will use the same license. Third-party materials remain subject to their own terms.
