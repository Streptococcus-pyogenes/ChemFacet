"""Checks for the released structure head interface, independent of the encoder."""
import io
import unittest
from zipfile import ZipFile

import numpy as np

from scripts.structure_predict import score


class StructureScore(unittest.TestCase):
    def test_classifier_and_regression(self):
        array = io.BytesIO()
        np.savez(array, weights=np.array([1, -2], dtype=np.float32),
                 intercept=np.float64(0.25), threshold_score=np.float64(0))
        row = dict(task_id="test", source="fixture", path="head.npz", width=2,
                   kind="classification", threshold_probability=0.5)
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr(row["path"], array.getvalue())
            for mode in ("explicit_pn", "positive_unlabeled"):
                row.update(mode=mode)
                zero = score(z, row, np.array([1.75, 1]))
                self.assertEqual((zero["prediction"], zero["sigmoid"]), ("O", 0.5))
                self.assertEqual(score(z, row, np.array([-1000, 1]))["prediction"], "X")
                self.assertEqual(score(z, row, np.array([1000, 1]))["prediction"], "O")
            with self.assertRaises(ValueError):
                score(z, row, np.ones(3))
            row.update(mode="regression", kind="regression")
            result = score(z, row, np.array([1, 3]))
            self.assertEqual(result["prediction"], -4.75)
            self.assertIsNone(result["sigmoid"])
