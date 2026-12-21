# Final model weights

[GitHub release](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/tag/v0.1.1) · [SHA-256 checksums](SHA256SUMS) · [Manifest](manifest.json) · [Architecture and training](../SOURCE.md)

The SMILES and protein sequence encoders feed separate sets of linear predictors. Each uses layer 9 features, domain-specific normalization and Pure Random Top-K with seed 20261210. The structure encoder reconstructs masked coordinates and has no linear heads in this release.

| File | Contents | MiB |
|---|---|---:|
| [protein-mlm.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/protein-mlm.safetensors) | Protein sequence MLM at the end of epoch 11 | 288.9 |
| [smiles-mlm.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/smiles-mlm.safetensors) | Selected SMILES MLM at masked step 46,000 | 290.4 |
| [structure.safetensors](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/structure.safetensors) | Structure encoder at the end of epoch 14 | 288.6 |
| [heads-protein-pure-20261210-01-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-protein-pure-20261210-01-p05.zip) | 2,245 protein predictors | 262.4 |
| [heads-smiles-pure-20261210-01-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-smiles-pure-20261210-01-p05.zip) | 3,289 SMILES predictors | 772.9 |
| [heads-smiles-pure-20261210-02.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/heads-smiles-pure-20261210-02.zip) | 3,361 SMILES predictors | 772.9 |
| [heads-smiles-pure-20261210-03-p05.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.1/heads-smiles-pure-20261210-03-p05.zip) | 104 SMILES predictors | 23.7 |
| [heads-smiles-pure-20261210-04.zip](https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/v0.1.0/heads-smiles-pure-20261210-04.zip) | 12 SMILES predictors | 2.9 |

The three archives marked `-p05` in v0.1.1 replace the earlier archives that contain classifiers. The learned weights and intercepts are unchanged. The downloader reuses the three encoders and two regression-only archives from v0.1.0. Each ZIP opens independently. All four SMILES archives together contain 6,766 predictors. The protein ZIP contains 2,243 single-sequence and two BioPlex pair predictors. Use the [task table](../results/seed-20261210.csv.gz) to find a task by its identifier, archive name and path inside that archive.

## Download and verify

Run these commands from the repository root. The downloader uses the Python standard library and verifies each file against the manifest. It saves files in `weights/downloads/`.

```sh
python weights/download.py --list
python weights/download.py protein-mlm.safetensors "heads-protein-*.zip"
python weights/download.py --check protein-mlm.safetensors
python weights/load_model.py weights/downloads/protein-mlm.safetensors
```

The last command loads the original PyTorch module in evaluation mode on CPU. Model imports require PyTorch, safetensors and FlashAttention. Use `--verify-only` to check the file without those dependencies. The exported tensors retain their training precision. The source hashes refer to the original training checkpoints, which also stored training metadata.

## Inspect a predictor

The index in each archive maps tasks to NumPy files. This example reads the first protein predictor without unpacking the archive.

```python
import io
import json
import zipfile

import numpy as np

with zipfile.ZipFile("weights/downloads/heads-protein-pure-20261210-01-p05.zip") as archive:
 | 262.4 |
    row = json.loads(archive.read("index.json"))[0]
    with np.load(io.BytesIO(archive.read(row["path"])), allow_pickle=False) as head:
        print(row["task_id"], head["weights"].shape, head["intercept"])
```

The [feature extractor](../scripts/pure_topk_extract.py) uses the released encoders and [normalization statistics](../assets/). Apply the matching linear weights and intercept to the resulting features. Every classifier in this manifest stores a raw logit cutoff of 0.0 in `threshold_score`. A logit at or above zero gives **O**, equivalent to a sigmoid score of at least 0.5. The [app](../app/) and [test results](../results/) use that cutoff for both explicit and positive–unlabeled tasks.
