"""Pack UniRef50 sequences with deterministic same-position MLM targets."""

from hashlib import blake2b

import numpy as np

from protein_packed_batches import BOS, IGNORE_TARGET, MAX_CONTEXT, ProteinDataset


MASK = 29
MASKING_SCHEME_VERSION = "pure-mask-bernoulli-blake2b-splitmix64-v1"
VARIABLE_MASKING_SCHEME_VERSION = "per-row-uniform-blake2b-splitmix64-v1"
_MASK_DRAW_SCALE = 1 << 53


def _uniform_bits(indices, domain):
    """Return deterministic 53-bit uniform draws for absolute indices in this domain."""
    key_bytes = blake2b(domain.encode(), digest_size=8).digest()
    key = np.uint64(int.from_bytes(key_bytes, "little"))
    bits = indices.astype(np.uint64) ^ key
    bits += np.uint64(0x9E3779B97F4A7C15)
    bits = (bits ^ (bits >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    bits = (bits ^ (bits >> 27)) * np.uint64(0x94D049BB133111EB)
    bits ^= bits >> 31
    return bits >> 11


class ProteinMaskedDataset(ProteinDataset):
    def __init__(self, data_dir, split="train", *, max_context=MAX_CONTEXT):
        super().__init__(data_dir, split, max_context=max_context)
        self.input_lengths += 1

    def pack(self, rows, *, mask_seed, epoch, mask_probability, mask_probability_range=None):
        """Pack MLM rows with optional per-row training rates and fixed validation masks."""
        probability = float(mask_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("Masking probability must be in (0, 1]")
        if epoch is not None and epoch < 0:
            raise ValueError("Training epoch must be non-negative")
        rows = np.asarray(rows)
        if not len(rows):
            return super().pack(rows)

        lengths = self.input_lengths[rows]
        boundaries = np.empty(len(rows) + 1, dtype=np.int32)
        boundaries[0] = 0
        np.cumsum(lengths, dtype=np.int32, out=boundaries[1:])
        positions = np.arange(boundaries[-1], dtype=np.int64) - np.repeat(boundaries[:-1], lengths)
        source = np.repeat(self.offsets[rows].astype(np.int64), lengths) + positions
        ids = self.tokens[source].astype(np.int64)
        # The stored start offset describes shifted AR targets. Move it to the original token position.
        loss_from = np.repeat(self.loss_from[rows] + 1, lengths)
        eligible = (ids < BOS) & (positions >= loss_from)
        domain = "validation" if epoch is None else f"train:{epoch}"
        threshold = int(probability * _MASK_DRAW_SCALE)
        if epoch is not None and mask_probability_range is not None:
            lower, upper = map(float, mask_probability_range)
            if not 0 <= lower < upper <= 1:
                raise ValueError("The training masking probability range must be increasing within [0, 1]")
            # Use a separate key so the per-row rate and per-position draws are independent.
            row_draws = _uniform_bits(rows, f"protein-mask-rate:{mask_seed}:{domain}")
            row_thresholds = (lower * _MASK_DRAW_SCALE + (upper - lower) * row_draws).astype(np.uint64)
            threshold = np.repeat(row_thresholds, lengths)
        # Original token offsets make selection independent of batch boundaries and rank.
        selected = eligible & (_uniform_bits(source, f"protein-mask:{mask_seed}:{domain}") < threshold)
        labels = np.full(ids.shape, IGNORE_TARGET, dtype=np.int64)
        labels[selected] = ids[selected]
        ids[selected] = MASK
        return ids, positions, boundaries, int(lengths.max()), labels
