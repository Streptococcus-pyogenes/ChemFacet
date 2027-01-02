# ChemFacet source

## Encoders

| Encoder | Model and training | Settings |
| --- | --- | --- |
| SMILES | [Masked Transformer](scripts/molecular_masked_model.py) · [UniChem trainer](scripts/train_unichem_mlm.py) | [Two epochs, 30% masking](config/mlm12_full_unichem_2ep_mask30_bs8192.json) |
| Protein sequence | [Masked Transformer](scripts/molecular_masked_model.py) · [UniRef50 trainer](scripts/train_chemfacet_protein_mlm.py) | [Stage records](config/protein/) |
| Protein structure | [Backbone coordinate encoder](scripts/molecular_structure_model.py) · [Mixed-data continuation](scripts/train_mix.py) | [Training stages](config/structure/) · [Final schedule](scripts/epoch14_lr.py) |

The two language encoders started from causal pretraining on [SMILES](scripts/train_unichem_dense.py) and [protein sequences](scripts/train_chemfacet_protein.py). The structure encoder reconstructs masked N, Cα and C coordinates from a partially observed backbone. Its final training stage uses a 32,768-token context.

## Folding and inverse folding

| Source snapshot | Network | Training loop | Optimized input pipeline |
|---|---|---|---|
| [Folding](models/folding/) | [Fold](models/folding/code/fold_model.py) | [Distributed training](models/folding/code/train.py) | [Parallel loader](models/folding/fold_input.py) |
| [Inverse folding](models/inverse-folding/) | [InverseFold](models/inverse-folding/code/model.py) | [Single GPU training](models/inverse-folding/code/train.py) | [Mapped reader](models/inverse-folding/input_pipeline.py) |

The two runs share a split of **25,068,227 training records** and a fixed panel of **1,398 validation examples**. The original split excluded 1,739 training records and five validation records longer than 32,760 residues. The runs kept each included complex intact. The token budgets in the training tables refer to packed batches.

These folders preserve the model and training logic for review. Each uses its own local imports. Both depend on Linux, Python 3.11 or later, CUDA, PyTorch, NumPy, FlashAttention and Triton. The runs used prepared data shards, batch plans and the original sequence and structure checkpoints. The bundled checksum files identify those two initialization checkpoints. Folding and inverse folding weights are pending.

I replaced machine-specific paths with relative paths and left out server launchers, data preparation for the original split and run artifacts. Both trainers include source files in their checkpoint signatures, so the public snapshots cannot resume the private runs unchanged.

## Random Top-K

[Extraction](scripts/pure_topk_extract.py) takes layer 9 token states from either language encoder. [The projection](scripts/random_topk_control.py) uses domain-specific mean and scale, zero bias and seed `20261210`. It keeps up to 64 positive activations per token from 32,768 fixed directions and takes the maximum per feature across the input.

Call `extract(model, domain, rows)` with a CUDA encoder in evaluation mode, `"smiles"` or `"protein"`, and a batch of canonical SMILES or uppercase sequences. [Fitting](scripts/pure_topk_fit.py) accepts separate train, calibration and test matrices and labels in that order. It selects regularization on calibration data and returns metrics and fitted parameters for one task. Positive-unlabeled tasks use the task-specific prior supplied at fitting time.

## Protein backbone coordinates

[Extract structure features](scripts/structure_topk_extract.py) with the [epoch 14 encoder](models/structure.md). Each of the four right-handed PCA orientations uses block 9, the same [training statistics](assets/random_topk/structure/stats.npz) and the same archived projection. Features are max-pooled over observed residues, then joined as the mean and population standard deviation across the four views. The vector has 65,536 entries. A BioPlex pair has 131,072 entries.

[Inference](scripts/structure_predict.py) applies each exported head to the raw feature vector. The archive contains the fitted coefficients and intercept in this space. The portable [fitting routine](scripts/pure_topk_fit.py) accepts `domain="protein_structure"` and the same train, calibration and test convention as the sequence model. Use `mode="positive_unlabeled"` and `prior=(annotation_frequency, prevalence)` together for nnPU. The archived full run used GPU solvers on four RTX A6000s. The portable routine fits individual tasks with SciPy. Small differences in numerical precision and optimizer convergence can change the selected penalty.

[Reproduce the comparisons](analysis/structure_scores.py) · [Read the evaluation protocol](notes/004-structure.md)

## Requirements

Use PyTorch, safetensors and NumPy for [structure inference](models/structure.md#predict-from-coordinates). The original attention kernel runs on CUDA with FlashAttention. The PyTorch fallback handles each packed input independently. Language extraction and fitting also use tokenizers, SciPy and scikit-learn. Training requires prepared data, split manifests and any parent checkpoints. The configuration files preserve the original training settings.
