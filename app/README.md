# ChemFacet browser prototype

Download [ChemFacet.html](ChemFacet.html) and open it in a current browser. Switch between Small Molecule, Protein Sequence and Protein Structure in the left rail. The language control switches between Korean and English. Use **Examples** to explore saved outputs, or **Attach file** to select a record for visualization and export.

| Input | File types | Saved examples |
| --- | --- | --- |
| Small molecule | SMI, SMILES, MOL, SDF, CSV, TSV, TXT | Three molecules, 6,766 tasks |
| Protein sequence | FASTA, FA, FAA, CSV, TSV, TXT | Three sequences, 2,243 tasks |
| Protein structure | PDB, ENT, CIF, mmCIF, CSV, TXT | Three reference structures with Cα coordinates |

The browser runs the viewers locally. Prediction tables contain saved example scores and held-out metrics. New inputs have no live inference backend here. Protein references are identified by PDB accession. Structure prediction, inverse folding and structure-based function prediction remain unconnected.

Classification uses **O** for sigmoid scores ≥ 0.5 and **X** below 0.5. The scores are uncalibrated. For positive–unlabeled tasks, **X** does not establish biological absence. Regression values use task-specific units where available.

Open [loss-steps.html](loss-steps.html) separately to inspect the five training histories. Select a run, then use the pointer or arrow keys to read recorded steps.

## Source and dependencies

Run `python app/build.py` from the repository root with Python 3.11+ to rebuild the browser app. The builder inlines the CSS, JavaScript and gzip-compressed example payloads from [src](src). The loss viewer is a separate export.

The app loads [SmilesDrawer 2.1.7](https://www.npmjs.com/package/smiles-drawer/v/2.1.7), [OpenChemLib JS 8.21.0](https://www.npmjs.com/package/openchemlib/v/8.21.0) and [Pretendard](https://github.com/orioncactus/pretendard) from jsDelivr. Google Fonts supplies Newsreader, Inter, IBM Plex Mono, Geist Mono and Noto Serif KR. Without network access, use the built-in examples and system fonts. Rendering new molecules and converting MOL/SDF files may require the external libraries.

## Saved examples

The SMILES examples use an earlier trained sparse autoencoder. The protein sequence examples use Pure Random Top-K with seed 20261210. The [released linear predictors](../weights/) use Pure Random Top-K for both domains. The browser reads the saved examples without loading any weights.

See [credits](CREDITS.md) for the example sources.
