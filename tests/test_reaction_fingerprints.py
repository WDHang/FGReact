import os
import unittest

import numpy as np


@unittest.skipUnless(os.environ.get("FGREACT_MODEL"), "Set FGREACT_MODEL to run real-checkpoint tests")
class ReactionFingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from fgreact import FGReact

        torch.set_num_threads(4)
        cls.model = FGReact(os.environ["FGREACT_MODEL"])
        cls.reactions = ["CCO>>CC=O", "CC(N)C(=O)O>>CC(=O)C(=O)O"]

    def test_batch_consistency(self):
        batch = self.model.encode(self.reactions, batch_size=2)
        single = self.model.encode(self.reactions, batch_size=1)
        self.assertEqual(batch.shape, (2, 512))
        np.testing.assert_allclose(batch, single, atol=2e-5, rtol=2e-5)
        self.assertTrue(np.isfinite(batch).all())

    def test_empty_and_invalid_options(self):
        self.assertEqual(self.model.encode([]).shape, (0, 512))
        with self.assertRaises(TypeError):
            self.model.encode("CCO>>CC=O")
        with self.assertRaises(ValueError):
            self.model.encode(self.reactions, batch_size=0)

    def test_raw_cls_normalization(self):
        vectors = self.model.encode(self.reactions, pooling="cls", cts_average=False, normalize=True)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
