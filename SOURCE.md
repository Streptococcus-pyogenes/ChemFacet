# Encoder source

| Encoder | Model and training | Settings |
| --- | --- | --- |
| SMILES | [Masked Transformer](scripts/molecular_masked_model.py) · [UniChem trainer](scripts/train_unichem_mlm.py) | [Two epochs, 30% masking](config/mlm12_full_unichem_2ep_mask30_bs8192.json) |
| Protein sequence | [Masked Transformer](scripts/molecular_masked_model.py) · [UniRef50 trainer](scripts/train_chemfacet_protein_mlm.py) | [Stage records](config/protein/) |
| Protein structure | [Backbone coordinate encoder](scripts/molecular_structure_model.py) · [Mixed-data continuation](scripts/train_mix.py) | [Training stages](config/structure/) · [Final schedule](scripts/epoch14_lr.py) |

The two language encoders started from causal pretraining on [SMILES](scripts/train_unichem_dense.py) and [protein sequences](scripts/train_chemfacet_protein.py). The structure encoder reconstructs masked N, Cα and C coordinates from a partially observed backbone. Its final training stage uses a 32,768-token context.

## Random Top-K

[Extraction](scripts/pure_topk_extract.py) takes layer 9 token states from either language encoder. [The projection](scripts/random_topk_control.py) uses domain-specific mean and scale, zero bias and seed `20261210`. It keeps up to 64 positive activations per token from 32,768 fixed directions and takes the maximum per feature across the input.

Call `extract(model, domain, rows)` with a CUDA encoder in evaluation mode, `"smiles"` or `"protein"`, and a batch of canonical SMILES or uppercase sequences. [Fitting](scripts/pure_topk_fit.py) accepts separate train, calibration and test matrices and labels in that order. It selects regularization on calibration data and returns metrics and fitted parameters for one task. Positive-unlabeled tasks use the task-specific prior supplied at fitting time.

## Requirements

The [loader](weights/load_model.py) checks release files before loading. The encoders use PyTorch, safetensors and FlashAttention. Extraction and fitting also use NumPy, tokenizers, SciPy and scikit-learn. Training requires the corresponding prepared data, split manifests and any parent checkpoints. Run from the repository root and set data paths for your environment. The configuration files preserve the original run settings, including references to intermediate training artifacts.
