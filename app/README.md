# ChemFacet local app

## Run on a CPU

From the repository root, use a Python 3.11 environment and run the following commands.

```shell
python -m pip install -r app/requirements.txt
python weights/download.py smiles-mlm.safetensors protein-mlm.safetensors "heads-protein-*.zip" "heads-smiles-*.zip"
python app/serve.py --open
```

The app opens at [127.0.0.1:8766](http://127.0.0.1:8766/). Keep the terminal open during use. Press Ctrl+C to stop the server. On Windows, double-click [ChemFacet.cmd](ChemFacet.cmd) to reopen the app after setup. The launcher looks for Python in the repository's `.venv` first.

The seven model files take 2.36 GiB in `weights/downloads`. On first use, each domain verifies its weights and builds a memory-mapped matrix in `cache` (2.20 GiB total). Use `--weights` and `--cache` to select other directories. The server listens only on the loopback address. It keeps up to 12 recent predictions in memory and writes no submitted inputs to disk.

## Analyze a record

Switch between Small Molecule, Protein Sequence and Protein Structure in the left rail. Paste a SMILES string or a sequence and choose **Analyze**. **Attach file** lets you select one record at a time. The app computes predictions for the current record, including examples. You can search the results, open a task for held-out metrics, and export predictions as CSV or XLSX. The language control switches between Korean and English.

| Input | File types | Saved examples |
| --- | --- | --- |
| Small molecule | SMI, SMILES, MOL, SDF, CSV, TSV, TXT | Three molecules, 6,766 tasks |
| Protein sequence | FASTA, FA, FAA, CSV, TSV, TXT | Three sequences, 2,243 tasks |
| Protein structure | PDB, ENT, CIF, mmCIF, CSV, TXT | Three reference structures with Cα coordinates |

Both language models use the released block 9 features, Pure Random Top-K (seed 20261210), max pooling and a frozen linear predictor per task. RDKit canonicalizes SMILES with stereochemistry before tokenization. The model accepts up to 511 SMILES tokens plus EOS. Longer protein sequences are split at the encoder context limit and pooled across pieces. Small differences in BF16 arithmetic across CPUs and GPUs can change predictions near the cutoff.

The sequence tab excludes the two predictors that require protein pairs. Protein references are identified by PDB accession. Structure prediction and inverse folding remain unconnected. The [structure predictors](../models/structure.md#predict-from-coordinates) run separately from the command line. The viewer uses Cα traces, while the predictors take N, Cα and C coordinates with a mask for missing atoms.

Classification uses **O** for sigmoid scores ≥ 0.5 and **X** below 0.5. The scores are uncalibrated. For positive–unlabeled tasks, **X** does not establish biological absence. Regression values use task-specific units where available.

Test F1, precision and recall use the same 0.5 rule as the current prediction. The app reports precision as unavailable when the classifier made no positive calls. CSV and XLSX exports include the cutoff and leave undefined values empty. AP and AUROC summarize rankings across scores. The [results guide](../results/) explains the labels and metrics.

Open [loss-steps.html](loss-steps.html) separately to inspect the five training histories. Select a run, then use the pointer or arrow keys to read recorded steps.

## Source and dependencies

Run `python app/build.py` from the repository root with Python 3.11+ to rebuild the browser app. The builder inlines the CSS, JavaScript and gzip-compressed example payloads from [src](src). The loss viewer is a separate export.

The app loads [SmilesDrawer 2.1.7](https://www.npmjs.com/package/smiles-drawer/v/2.1.7), [OpenChemLib JS 8.21.0](https://www.npmjs.com/package/openchemlib/v/8.21.0) and [Pretendard](https://github.com/orioncactus/pretendard) from jsDelivr. Google Fonts supplies Newsreader, Inter, IBM Plex Mono, Geist Mono and Noto Serif KR. Without network access, use the built-in examples and system fonts. Rendering new molecules and converting MOL/SDF files may require the external libraries.

## Standalone preview

Open [ChemFacet.html](ChemFacet.html) directly for a preview with six saved sets of predictions from the same CPU pipeline. This file supports input visualization and example results without loading weights. Use the local server above to analyze new inputs.

See [credits](CREDITS.md) for the example sources.
