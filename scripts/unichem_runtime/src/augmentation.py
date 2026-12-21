"""Deterministic one-view SMILES augmentation and fixed-vocabulary encoding.

Each visit is determined by (seed, UCI, epoch, occurrence), independently of
worker order.  No mutable augmentation RNG state, truncation, UNK replacement,
or sample dropping is used.  RDKit graph checks belong in the verification
probe, not in the hot training loop.  Unsupported input forms retain their
original, previously audited lexical representation.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import operator
from pathlib import Path
import struct
from typing import TypedDict

from .smiles_tokenizer import TokenizationError, detokenize, tokenize


DEFAULT_SEED = 20261101
AUGMENTATION_VERSION = "rdkit-random-smiles-v1"
VOCAB_PATH = Path(__file__).resolve().parents[1] / "assets" / "vocab.json"
FALLBACK_REASONS = frozenset(("parse_failed", "augmentation_failed", "tokenization_failed", "vocab_mismatch"))


class EncodedRecord(TypedDict):
    uci: int
    ids: list[int]
    smiles: str
    reason: str
    changed: bool
    used_original: bool
    fallback: bool
    augmentation_seed: int
    detail: str


class OriginalEncodingError(ValueError):
    """The original record cannot be encoded; callers must not silently skip it."""


class VocabularyMismatchError(ValueError):
    """A lexical token has no project vocabulary ID."""


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if result < 0 or result > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} must fit an unsigned 64-bit integer")
    return result


def record_seed(uci: int, epoch: int, seed: int = DEFAULT_SEED, occurrence: int = 0) -> int:
    """Return a stable positive 31-bit RDKit seed (zero never means random)."""
    values = (_integer(seed, "seed"), _integer(uci, "uci"),
              _integer(epoch, "epoch"), _integer(occurrence, "occurrence"))
    digest = hashlib.blake2s(struct.pack("<4Q", *values), digest_size=4,
                             person=b"UCF2SMI1").digest()
    # RDKit converts the unsigned API argument to a C++ int internally.
    return int.from_bytes(digest, "little") % 0x7FFFFFFF + 1


@lru_cache(maxsize=1)
def _vocabulary() -> dict[str, int]:
    payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    mapping = payload["token_to_id"]
    if not isinstance(mapping, dict) or len(mapping) != payload["vocab_size"]:
        raise ValueError("Invalid project vocabulary mapping")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Vocabulary IDs must be contiguous and unique")
    required = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[MASK]": 3}
    if any(mapping.get(token) != token_id for token, token_id in required.items()):
        raise ValueError("Project special-token IDs changed")
    return mapping


@lru_cache(maxsize=1)
def _rdkit():
    from rdkit import Chem, rdBase
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    params.allowCXSMILES = False
    return Chem, rdBase, params


def parse_smiles(smiles: str):
    """Parse without removing explicit H atoms or accepting trailing metadata."""
    chemistry, rd_base, params = _rdkit()
    with rd_base.BlockLogs():
        return chemistry.MolFromSmiles(smiles, params)


def _random_view(molecule, view_seed: int) -> str:
    chemistry, rd_base, _ = _rdkit()
    with rd_base.BlockLogs():
        values = chemistry.MolToRandomSmilesVect(
            molecule, 1, randomSeed=view_seed, isomericSmiles=True,
            kekuleSmiles=False, allBondsExplicit=False, allHsExplicit=False,
        )
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise ValueError("RDKit did not produce exactly one nonempty SMILES view")
    return values[0]


def _encode_text(smiles: str) -> list[int]:
    if not smiles:
        raise ValueError("Empty SMILES cannot form a training record")
    tokens = tokenize(smiles)
    if detokenize(tokens) != smiles:
        raise TokenizationError("Tokenizer did not preserve the full spelling", 0)
    vocabulary = _vocabulary()
    try:
        return [vocabulary["[BOS]"], *(vocabulary[token] for token in tokens), vocabulary["[EOS]"]]
    except KeyError as exc:
        raise VocabularyMismatchError(f"Token {exc.args[0]!r} has no project vocabulary ID") from exc


def encode_record(uci: int, smiles: str, epoch: int, seed: int = DEFAULT_SEED,
                  augment: bool = True, occurrence: int = 0) -> EncodedRecord:
    """Encode one original or one deterministic random view, with BOS/EOS.

    ``reason`` is augmented/same_view/augmentation_disabled, or a member of
    FALLBACK_REASONS. ``used_original`` denotes an original-policy/fallback
    path; a successful random view identical to the source has same_view and
    used_original=False. ``fallback`` identifies errors independently of this.
    ``occurrence`` may be a stable source-row ordinal if duplicate UCIs should
    get distinct views; it must not be a worker-dependent counter.
    """
    if not isinstance(smiles, str):
        raise TypeError("smiles must be a string")
    if not isinstance(augment, bool):
        raise TypeError("augment must be a bool")
    uci = _integer(uci, "uci")
    view_seed = record_seed(uci, epoch, seed, occurrence)
    reason, detail = "augmentation_disabled", ""
    view = smiles
    if augment:
        try:
            molecule = parse_smiles(smiles)
        except ImportError as exc:
            raise RuntimeError("RDKit is required for online SMILES augmentation") from exc
        except Exception as exc:
            molecule = None
            detail = f"{type(exc).__name__}: {exc}"[:240]
        if molecule is None:
            reason = "parse_failed"
        else:
            try:
                view = _random_view(molecule, view_seed)
            except Exception as exc:
                reason = "augmentation_failed"
                detail = f"{type(exc).__name__}: {exc}"[:240]
            else:
                try:
                    ids = _encode_text(view)
                except TokenizationError as exc:
                    reason = "tokenization_failed"
                    detail = str(exc)[:240]
                except VocabularyMismatchError as exc:
                    reason = "vocab_mismatch"
                    detail = str(exc)[:240]
                else:
                    return {"uci": uci, "ids": ids, "smiles": view,
                            "reason": "augmented" if view != smiles else "same_view",
                            "changed": view != smiles, "used_original": False,
                            "fallback": False, "augmentation_seed": view_seed, "detail": ""}
    try:
        ids = _encode_text(smiles)
    except Exception as exc:
        raise OriginalEncodingError(f"UCI={uci}: original SMILES cannot be encoded after {reason}: {exc}") from exc
    return {"uci": uci, "ids": ids, "smiles": smiles, "reason": reason,
            "changed": False, "used_original": True, "fallback": reason in FALLBACK_REASONS,
            "augmentation_seed": view_seed, "detail": detail}
