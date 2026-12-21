# Encoder inputs

[ChemFM-3B](https://huggingface.co/ChemFM/ChemFM-3B) supplies the [causal tokenizer](chemfm_tokenizer/). The [masked variant](chemfm_mlm_tokenizer/) adds `[MASK]`. The [original MIT license](LICENSE-ChemFM) accompanies the tokenizer files. ChemFacet trained its own model parameters.

The [SMILES statistics](random_topk/smiles/stats.npz) and [protein statistics](random_topk/protein/stats.npz) supply the layer 9 normalization for [Pure Random Top-K](../scripts/pure_topk_extract.py). Both files contain a 768-element `input_mean` and scalar `input_scale`. Use the statistics for the selected domain. The projection uses seed 20261210 and zero bias.
