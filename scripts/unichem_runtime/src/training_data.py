"""Deterministic UniChem row and block schedules."""
import numpy as np

DEFAULT_SPLIT_SEED = 20261101
MASK64 = (1 << 64) - 1
_BLOCK_DOMAIN = 0xA24BAED4963EE407
_ROW_DOMAIN = 0x9FB21C651E98DF25

def _mix_scalar(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


def splitmix64(values, seed: int = DEFAULT_SPLIT_SEED) -> np.ndarray:
    """Stable uint64 keys, including two's-complement handling of signed UCIs."""
    if not 0 <= int(seed) <= MASK64:
        raise ValueError("seed must fit in uint64")
    source = np.asarray(values)
    if source.dtype.kind not in "iu":
        raise TypeError("UCI/hash inputs must be integer arrays")
    output = source.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        output += np.uint64(int(seed))
        output += np.uint64(0x9E3779B97F4A7C15)
        output = (output ^ (output >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        output = (output ^ (output >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        output ^= output >> np.uint64(31)
    return output


def _epoch_seed(seed: int, epoch: int, group: int, domain: int) -> int:
    if epoch < 0:
        raise ValueError("epoch is zero-based and must be nonnegative")
    return _mix_scalar(int(seed) ^ _mix_scalar(int(epoch)) ^ _mix_scalar(int(group)) ^ domain)


def _ordered_indices(indices: np.ndarray, *, seed: int, epoch: int, group: int) -> np.ndarray:
    keys = splitmix64(indices, _epoch_seed(seed, epoch, group, _ROW_DOMAIN))
    # SplitMix64 is a bijection, so distinct row indices have no key ties.
    return np.asarray(indices[np.argsort(keys)], dtype=np.uint32)
