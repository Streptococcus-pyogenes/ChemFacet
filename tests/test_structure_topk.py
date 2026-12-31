"""Run from the repository root with python -m unittest discover -s tests."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts import structure_topk_extract as st
from scripts.molecular_masked_model import _packed_sdpa


class StructureFeatures(unittest.TestCase):
    def test_rigid_transform_and_missing_coordinates(self):
        rng = np.random.default_rng(12)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        xyz = rng.normal(size=(11, 3, 3))
        xyz[2] = np.nan
        xyz[4, 0] = np.nan
        # Six symmetric points also exercise the repeated-eigenvalue branch.
        symmetric = np.stack((np.eye(3), -np.eye(3)))
        for points in (xyz, symmetric):
            aligned, mask = st.align(points)
            moved, _ = st.align(points @ rotation + [3, 5, -9])
            self.assertTrue(np.all(aligned[~mask] == 0))
            self.assertTrue(any(np.allclose(moved, aligned * s, atol=1e-6) for s in st.SIGNS))
            self.assertTrue(np.array_equal(st.align(np.nan_to_num(points), mask)[0], aligned))
        with self.assertRaises(ValueError):
            st.align(xyz, np.zeros((11, 3), dtype=bool))

    def test_attention_respects_boundaries(self):
        q = torch.ones(5, 2, 4)
        k = torch.ones(5, 1, 4)
        v = torch.zeros_like(k)
        v[2:] = 1
        output = _packed_sdpa(q, k, v, torch.tensor([0, 2, 5]))
        torch.testing.assert_close(output, v.expand_as(q))

    def test_full_length_and_pool_mask(self):
        # Use a shape probe instead of allocating a long attention matrix.
        length = 32_769
        xyz = np.zeros((length, 3, 3))
        xyz[:, 0, 0] = np.arange(length)
        xyz[7] = np.nan
        seen = []

        class Probe(nn.Module):
            def forward(self, x, cos, sin, offsets, maximum):
                seen.append((len(x), offsets.tolist(), maximum))
                return x

        model = nn.Module()
        model.input_proj = nn.Identity()
        model.register_tokens = torch.zeros(8, 12)
        model.inv_freq = torch.ones(1)
        model.blocks = nn.ModuleList(Probe() for _ in range(12))

        def fake_pool(hidden, *_):
            self.assertEqual(len(hidden), length - 1)
            return torch.ones(st.WIDTH)

        with patch.object(st, "_directions", return_value=None), patch.object(st, "_pool", fake_pool):
            vector = st.extract(model.eval(), xyz)
        total = length + 8
        self.assertEqual(seen, [(total, [0, total], total)] * (4 * 9))
        self.assertEqual(vector.shape, (65_536,))
        self.assertTrue((vector[:st.WIDTH] == 1).all())
        self.assertTrue((vector[st.WIDTH:] == 0).all())

    @unittest.skipUnless(st.DIRECTIONS.exists() and (st.DIRECTIONS.parent / "structure.safetensors").exists(),
                         "Download the structure encoder and directions for the integration test.")
    def test_released_encoder(self):
        from weights.load_model import load_model

        model = load_model(st.DIRECTIONS.parent / "structure.safetensors")
        rng = np.random.default_rng(133)
        xyz = rng.normal(size=(24, 3, 3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        left, right = st.extract(model, xyz), st.extract(model, xyz @ rotation + 5)
        self.assertTrue(torch.isfinite(left).all())
        self.assertGreater(torch.cosine_similarity(left, right, dim=0).item(), 0.99)
        pair = st.pair_features(left, right)
        self.assertEqual(pair.shape, (131_072,))
        self.assertTrue(torch.equal(pair, st.pair_features(right, left)))


if __name__ == "__main__":
    unittest.main()
