"""Local linear readouts for the released Pure Random Top-K seed 20261210."""

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np


_APP = Path(__file__).resolve().parents[1]
_REPO = _APP.parent
_WIDTH = 32768
_TABLE = _REPO / "results" / "seed-20261210.csv.gz"
# Hash of newline-joined task IDs in the original, unsorted app catalog.
_CATALOG = {
    "smiles": ("cm", 6766, "0f4da9e8aaec0d82a4f3dd31bae991534eab3c6ac6c4279b67d68b1589d70616"),
    "protein": ("cp", 2243, "81d5cb57f8dd14cd0b28c2c5ecb4e22d17e5484d777ce02364a8221fa97184c6"),
}


def _catalog(domain):
    prefix, count, expected = _CATALOG[domain]
    with gzip.open(_TABLE, "rt", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["domain"] == domain and r["paired"] == "False"]
    rows.sort(key=lambda r: (r["archive"], r["path"]))
    if domain == "smiles":
        # The fourth archive holds 12 large regressions trained separately.
        # Reinsert CEPDB, PCQM4Mv2 and hERG Central at their catalog offsets.
        gpu = rows[-12:]
        del rows[-12:]
        for start, group in ((3536, gpu[:9]), (5098, gpu[9:10]), (5155, gpu[10:])):
            rows[start:start] = group
    ids = [r["task_id"] for r in rows]
    if len(rows) != count or hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected:
        raise ValueError(f"Tasks in the {domain} score table do not match the release.")

    columns, stats, _ = json.loads((_APP / "src/data" / f"{prefix}-data.json").read_bytes())
    if len(columns[1]) != count or len(stats) != 14 or any(len(v) != count for v in stats):
        raise ValueError(f"Invalid {domain} app catalog.")
    for i, r in enumerate(rows):
        binary = r["metric"] in ("ap", "annotation_ap")
        if domain == "protein":
            matches = columns[1][i] == r["task_id"] and columns[3][i] == r["label_group"]
        else:
            matches = bool(columns[10][i] & 1) == binary
        sizes = [int(r[k]) for k in ("train_n", "calibration_n", "test_n")]
        if not matches or columns[2][i] != r["source"] or [c[i] for c in stats[:3]] != sizes:
            raise ValueError(f"Unexpected {domain} catalog row {i}.")

        if binary:
            # In PU tasks these are counts against the available annotations.
            tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
            if (float(r["threshold_probability"]) != 0.5 or float(r["threshold_score"]) != 0
                    or min(tp, fp, fn, tn) < 0 or tp + fp + fn + tn != sizes[2]
                    or tp + fn != stats[3][i]):
                raise ValueError(f"Invalid test counts or cutoff at {domain} row {i}.")
            stats[12][i], stats[13][i] = tp, fp
        for col, field in enumerate(("f1", "precision", "recall", "ap", "auroc", "r2", "mae", "rmse"), 4):
            value = r["annotation_ap"] if field == "ap" and r["annotation_ap"] else r[field]
            stats[col][i] = float(value) if value else None
    return rows, stats


def _build(path, archives, rows):
    """Transpose head vectors in bounded batches, then publish the complete cache."""
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        matrix = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float64, shape=(_WIDTH + 1, len(rows))
        )
        try:
            for archive, digest in archives:
                with archive.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Checksum mismatch for {archive.name}.")
                with ZipFile(archive) as z:
                    index = {t["path"]: t["task_id"] for t in json.loads(z.read("index.json"))}
                    jobs = [(i, r) for i, r in enumerate(rows) if r["archive"] == archive.name]
                    for offset in range(0, len(jobs), 128):
                        batch = jobs[offset:offset + 128]
                        block = np.empty((len(batch), _WIDTH + 1), dtype=np.float64)
                        for j, (i, row) in enumerate(batch):
                            member = row["path"]
                            if index.get(member) != row["task_id"]:
                                raise ValueError(f"Task mismatch in {archive.name} at {member}.")
                            with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as data:
                                w, b = data["weights"], data["intercept"]
                                if (row["metric"] in ("ap", "annotation_ap")
                                        and float(data["threshold_score"]) != 0):
                                    raise ValueError(f"Unexpected decision threshold in {member}.")
                                if w.shape != (_WIDTH,) or b.shape != ():
                                    raise ValueError(f"Invalid readout shape in {member}.")
                                block[j, :-1], block[j, -1] = w, b
                        if not np.isfinite(block).all():
                            raise ValueError(f"Non-finite coefficients in {archive.name}.")
                        # Consecutive target columns are contiguous per feature.
                        # The last SMILES archive has three disjoint ranges.
                        start = batch[0][0]
                        if batch[-1][0] - start == len(batch) - 1:
                            matrix[:, start:start + len(batch)] = block.T
                        else:
                            matrix[:, [i for i, _ in batch]] = block.T
            matrix.flush()
        finally:
            del matrix
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Another process may have just opened its identical cache on Windows.
            if not path.is_file():
                raise
    finally:
        tmp.unlink(missing_ok=True)


class Heads:
    """Return scores and test metrics in the app's original column order."""

    def __init__(self, domain: str, weight_dir: Path, cache_dir: Path):
        if domain not in _CATALOG:
            raise ValueError("Expected 'smiles' or 'protein'.")
        rows, self.metrics = _catalog(domain)
        checksums = (_REPO / "weights/SHA256SUMS").read_text(encoding="utf-8")
        known = {name: digest for digest, name in (s.split() for s in checksums.splitlines() if s)}
        archives = []
        key = hashlib.sha256(b"ChemFacet readouts v1\n" + _TABLE.read_bytes())
        for name in sorted({r["archive"] for r in rows}):
            if Path(name).name != name or name not in known:
                raise ValueError("Unexpected predictor archive name.")
            archive = Path(weight_dir) / name
            stat = archive.stat()
            key.update(f"{known[name]}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
            archives.append((archive, known[name]))
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{domain}-heads-{key.hexdigest()[:16]}.npy"
        if not path.is_file():
            _build(path, archives, rows)
        self._matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if self._matrix.shape != (_WIDTH + 1, len(rows)) or self._matrix.dtype != np.float64:
            raise ValueError(f"Incompatible {domain} predictor cache.")

    def predict(self, ids, values) -> list[float]:
        """Return logits for all classifiers and native target values for regression.

        The exported slopes and intercepts already include feature normalization
        and the inverse target scaling. The UI applies sigmoid or display units.
        """
        ids = np.asarray(ids)
        values = np.asarray(values, dtype=np.float64)
        if ids.ndim != 1 or ids.shape != values.shape or not np.isfinite(values).all():
            raise ValueError("Expected aligned, finite feature vectors.")
        if ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= _WIDTH
                         or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Expected sorted, unique feature IDs from 0 to 32767.")
        scores = self._matrix[-1].copy()
        for i in range(0, len(ids), 256):
            # Read only the active feature rows, bounding the gather at 14 MiB.
            block = self._matrix[ids[i:i + 256]]
            scores += np.einsum("i,ij->j", values[i:i + 256], block)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Non-finite readout.")
        return scores.tolist()
