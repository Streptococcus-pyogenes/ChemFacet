# Final model weights

[GitHub release](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/tag/v0.2.0) · [SHA-256 checksums](SHA256SUMS) · [Manifest](manifest.json) · [Architecture and training](../SOURCE.md)

All three frozen encoders have linear predictors. The two protein archives cover the same 2,245 task IDs. Use the sequence archive with sequence features and the four-view archive with backbone coordinates. The structure model reuses the original epoch 14 checkpoint.

| File | Contents | MiB |
|---|---|---:|
| [protein-mlm.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/protein-mlm.safetensors) | Protein sequence MLM at the end of epoch 11 | 288.9 |
| [smiles-mlm.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/smiles-mlm.safetensors) | Selected SMILES MLM at masked step 46,000 | 290.4 |
| [structure.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/structure.safetensors) | Structure encoder at the end of epoch 14 | 288.6 |
| [heads-protein-pure-20261210-01-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-protein-pure-20261210-01-p05.zip) | 2,245 protein sequence predictors | 262.4 |
| [heads-smiles-pure-20261210-01-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-smiles-pure-20261210-01-p05.zip) | 3,289 SMILES predictors | 772.9 |
| [heads-smiles-pure-20261210-02.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/heads-smiles-pure-20261210-02.zip) | 3,361 SMILES predictors | 772.9 |
| [heads-smiles-pure-20261210-03-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-smiles-pure-20261210-03-p05.zip) | 104 SMILES predictors | 23.7 |
| [heads-smiles-pure-20261210-04.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/heads-smiles-pure-20261210-04.zip) | 12 SMILES predictors | 2.9 |
| [structure-directions-bf16.npy](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.2.0/structure-directions-bf16.npy) | Fixed 32,768 × 768 projection, BF16 bits stored as int16 | 48.0 |
| [heads-structure-frame4-20261210-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.2.0/heads-structure-frame4-20261210-p05.zip) | 2,243 structure predictors and two BioPlex pair predictors | 523.5 |

The three archives marked `-p05` in v0.1.1 replace the earlier archives that contain classifiers. The learned weights and intercepts are unchanged. The downloader reuses the three encoders and two regression-only archives from v0.1.0. Each ZIP opens independently. All four SMILES archives together contain 6,766 predictors. The sequence ZIP contains 2,243 single-sequence and two BioPlex pair predictors. Use the [language model](../results/seed-20261210.csv.gz) and [structure](../results/structure-four-view.csv.gz) task tables to find a task by its identifier, archive name and path inside that archive.

## Download and verify

Run these commands from the repository root. The downloader uses the Python standard library and verifies each file against the manifest. It saves files in `weights/downloads/`.

```sh
python weights/download.py --list
python weights/download.py structure.safetensors structure-directions-bf16.npy heads-structure-frame4-20261210-p05.zip
python weights/download.py protein-mlm.safetensors "heads-protein-*.zip"
python weights/download.py --check protein-mlm.safetensors
python weights/load_model.py weights/downloads/protein-mlm.safetensors
```

The last command loads the original PyTorch module in evaluation mode on CPU. Model loading uses PyTorch and safetensors. FlashAttention is optional for structure inference. Use `--verify-only` to check the file without those dependencies. The exported tensors retain their training precision. The source hashes refer to the original training checkpoints, which also stored training metadata.

## Structure inference

[Predict from backbone coordinates](../models/structure.md#predict-from-coordinates). One backbone gives 65,536 features, and two give 131,072 after combining absolute differences and elementwise products. Each head in the structure archive records its input width, pair flag and selected regularization strength in `index.json`. The archive contains only the final four-view heads.

## Inspect a predictor

The index in each archive maps tasks to NumPy files. This example reads the first protein predictor without unpacking the archive.

```python
import io
import json
import zipfile

import numpy as np

with zipfile.ZipFile("weights/downloads/heads-protein-pure-20261210-01-p05.zip") as archive:
    row = json.loads(archive.read("index.json"))[0]
    with np.load(io.BytesIO(archive.read(row["path"])), allow_pickle=False) as head:
        print(row["task_id"], head["weights"].shape, head["intercept"])
```

The [language](../scripts/pure_topk_extract.py) and [structure](../scripts/structure_topk_extract.py) extractors use the released encoders and [normalization statistics](../assets/). Apply the matching linear weights and intercept to the resulting features. Every classifier in this manifest stores a raw logit cutoff of 0.0 in `threshold_score`. A logit at or above zero gives **O**, equivalent to a sigmoid score of at least 0.5. The [app](../app/) and [test results](../results/) use that cutoff for both explicit and positive–unlabeled tasks.
