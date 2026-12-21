"""Frozen train/validation split and packed plans for the two Atlas corpora + PDB."""
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import protein_structure_plan as P


RUN = Path(__file__).resolve().parents[1]
DATA = Path("/srv/chemfacet/data2/datasets/ChemFacet")
OLD = DATA / "structure-coords3-2026-12-07"
NEW = DATA / "structure-coords3-atlas10-20261217"
EVAL = Path("/srv/chemfacet/data2/analysis/structure76m_ep12_atlas10_eval_20261218")
SEED = 20261208
EXPECTED = {13: 104435, 14: 104420}
INPUT_HASHES = {
    "old": "dcc9cb2aea1cc582c143ff68f74db68453e465e1c8b6ffda4bd4200a9b7b4f6a",
    "new": "b53636de8e7147d136a5f0e14f8fa98a7ff524fa254eb88f3846e5707366b91e",
    "exclusions": "465c2102c789a38e361c607f0b475ea69a84005a6c7d6483aee0b4addd6b9ef4",
    "validation": "5c2529497fe25f60bf20c7cf10a8b9fe2705d37ad1910d2439ecb2ab062e232f",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class CombinedIndex(P.StructureIndex):
    """Preserve the original global IDs and append the new Atlas IDs."""

    def __init__(self):
        old = P.StructureIndex(OLD)
        new = P.StructureIndex(NEW)
        validation_path = RUN / "plans" / "validation_ids.npy"
        if not validation_path.exists():
            validation_path = EVAL / "validation_ids.npy"
        prior_path = NEW / "prior_validation_exclusions.json"
        hashes = {
            "old": old.manifest_sha256,
            "new": new.manifest_sha256,
            "exclusions": digest(prior_path),
            "validation": digest(validation_path),
        }
        require(hashes == INPUT_HASHES, f"Input mismatch: {hashes}")
        require(set(new.sources) == {"esmfold2"}, "Expected Atlas additions only")
        require(len(old) + len(new) <= np.iinfo(np.int32).max, "int32 overflow")
        self.root = RUN / "plans"
        self.sources = old.sources + new.sources
        self.paths = old.paths + new.paths
        self.lengths = np.concatenate([old.lengths, new.lengths])
        self.record_starts = np.r_[old.record_starts, new.record_starts[1:] + len(old)]
        self._nonempty = np.r_[old._nonempty, new._nonempty]
        self._id_dtype = np.int32
        self._source_shards = {
            s: np.r_[old._source_shards[s], new._source_shards[s] + len(old.paths)]
            for s in P.SOURCES
        }
        self.new_start = len(old)
        old_val = P._validation_ids(old, SEED)
        new_val = np.load(validation_path, allow_pickle=False)
        require(new_val.shape == (8192,) and new_val.dtype.kind in "iu", "New validation set")
        require(np.array_equal(P._validation_ids(new, SEED)["esmfold2"], new_val[:1024]),
                "New validation order changed")
        denied = json.loads(prior_path.read_bytes())["entries"]
        exclude = np.unique(np.r_[new_val, [ent["global_index"] for ent in denied]])
        require(len(denied) == 9 and len(exclude) == 8201 and exclude.min() >= 0
                and exclude.max() < len(new) and np.all(new.lengths[exclude] > 0), "Bad exclusions")
        self.fixed = {"esmfold2": old_val["esmfold2"], "new": (new_val[:1024] + len(old)).astype("i4"),
                      "pdb": old_val["pdb"]}
        self.exclusions = {"esmfold2": np.r_[old_val["esmfold2"], exclude + len(old)].astype("i4"),
                           "pdb": old_val["pdb"]}
        require(all(len(ids) == 1024 for ids in self.fixed.values()), "Validation size mismatch")
        self.provenance = {
            "schema": "coords3-append-v1", "inputs": hashes, "seed": SEED,
            "old": str(OLD), "new": str(NEW), "new_start": len(old),
            "fixed_sha256": {k: sha256(ids.astype("<i4").tobytes()).hexdigest() for k, ids in self.fixed.items()},
            "exclude_sha256": {k: sha256(ids.astype("<i4").tobytes()).hexdigest() for k, ids in self.exclusions.items()},
        }
        self.manifest = json.dumps(self.provenance, sort_keys=True, indent=2) + "\n"
        self.manifest_sha256 = sha256(self.manifest.encode()).hexdigest()


def load_index():
    return CombinedIndex()


def fixed_validation(index, seed, token_budget):
    require(seed == SEED, "Fixed validation seed mismatch")
    P._check_budget(token_budget)
    groups = {}
    for key, ids in index.fixed.items():
        ends = P._pack(index, ids, token_budget)
        groups[key] = [ids[a:b] for a, b in zip(ends[:-1], ends[1:], strict=True)]
    return groups


def audit(index, path, meta, epoch):
    ids = np.load(path / "records.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(path / "offsets.npy", mmap_mode="r", allow_pickle=False)
    require(meta["steps"] == EXPECTED[epoch] and len(offsets) == 4*EXPECTED[epoch]+1
            and offsets[0] == 0 and offsets[-1] == len(ids)
            and np.all(offsets[1:] > offsets[:-1]), "Incorrect batch count or boundaries")
    require(ids.min() >= 0 and ids.max() < len(index), "Invalid record")
    # Check every ID, including each repeat of a PDB entry.
    counts = np.bincount(ids, minlength=len(index))
    require(not counts[index.lengths == 0].any(), "Plan includes empty structures")
    for blocked in index.exclusions.values():
        require(not counts[blocked].any(), "Validation ID in training set")
    widths = P._coordinates(index, ids) + P.REGISTER_TOKENS
    physical = np.add.reduceat(widths, offsets[:-1], dtype=np.int64)
    require(0 < physical.min() and physical.max() <= 32768 and physical.sum() == meta["physical_tokens"],
            "Invalid packed token counts")
    totals = {"old": 0, "new": 0, "pdb": 0}
    tokens = {"old": 0, "new": 0, "pdb": 0}
    for i, source in enumerate(index.sources):
        a, b = index.record_starts[i:i+2]
        key = "pdb" if source == "pdb" else ("new" if a >= index.new_start else "old")
        if key != "pdb":
            require(counts[a:b].max(initial=0) <= 1, "Duplicate Atlas row")
        totals[key] += int(counts[a:b].sum())
        tokens[key] += int(counts[a:b] @ np.minimum(index.lengths[a:b], P.MAX_COORD_TOKENS))
    require(totals["old"] == 20497970 and totals["new"] == 22863484
            and sum(totals.values()) == meta["records"], "Incomplete Atlas coverage")
    fraction = tokens["pdb"] / sum(tokens.values())
    require(abs(fraction-.1) < 1e-6 and fraction == meta["pdb_coordinate_token_fraction"]
            and sum(tokens.values()) == meta["coordinate_tokens"], "Token accounting")
    return {"epoch": epoch, "steps": meta["steps"], "records": totals, "tokens": tokens,
            "pdb_fraction": fraction, "max_physical": int(physical.max()), "heldout_hits": 0,
            "sha256": {f: digest(path / f) for f in ("records.npy","offsets.npy","metadata.json")}}


def prepare(index, run_dir):
    plans = Path(run_dir) / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    dst = plans / "validation_ids.npy"
    if not dst.exists():
        dst.write_bytes((EVAL / "validation_ids.npy").read_bytes())
    require(digest(dst) == INPUT_HASHES["validation"], "Validation index changed")
    (plans / "manifest.json").write_text(index.manifest)
    checks = {}
    for epoch in EXPECTED:
        out = plans / f"epoch-{epoch:02d}"
        # Offline process only. Use the exact epoch-12 ordering and packing code,
        # substituting the combined, frozen holdout for the single-dataset draw.
        with patch.object(P, "_validation_ids", lambda ix, seed: ix.exclusions):
            meta = P.build_epoch(index, SEED, epoch-1, 32768, 4, out, pdb_fraction=.10)
        checks[epoch] = audit(index, out, meta, epoch)
        print(json.dumps(checks[epoch]), flush=True)
    (plans / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks


if __name__ == "__main__":
    ix = load_index()
    print(ix.manifest_sha256, {k: len(v) for k, v in fixed_validation(ix, SEED, 32768).items()}, flush=True)
    require(np.array_equal(ix.fixed["esmfold2"], np.load(EVAL / "old_fixed/global_ids.npy")),
            "Old validation mismatch")
    require(np.array_equal(ix.fixed["new"] - ix.new_start, np.load(EVAL / "new_fixed/global_ids.npy")),
            "New validation mismatch")
    prepare(ix, RUN)
