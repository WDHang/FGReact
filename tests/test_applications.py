import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from rdkit import Chem

from fgreact import fragment_reaction


class FragmentationTests(unittest.TestCase):
    def test_boundaries_and_indices(self):
        result = fragment_reaction("CC(N)C(=O)O.O>>CC(=O)C(=O)O.O")
        self.assertEqual(result["tokens"].count(">>"), 1)
        self.assertEqual(result["tokens"].count("."), 2)
        for unit in result["units"]:
            side = "reactants" if unit["side"] == "reactant" else "products"
            molecule = Chem.MolFromSmiles(result[side][unit["molecule_index"]])
            self.assertTrue(unit["atom_indices"])
            self.assertTrue(all(0 <= index < molecule.GetNumAtoms() for index in unit["atom_indices"]))

    def test_invalid_input_is_not_silently_skipped(self):
        for reaction in ("CCO", "CCO>>", ">>O", "invalid>>O", "CCO>O>CC=O", "[CH3:1]O>>CO", "CCO .O>>O"):
            with self.subTest(reaction=reaction), self.assertRaises(ValueError):
                fragment_reaction(reaction)

    def test_stereochemical_annotations(self):
        result = fragment_reaction("N[C@@H](C)C(=O)O>>N[C@H](C)C(=O)O")
        self.assertTrue(any("^s:" in token for token in result["tokens"]))

    def test_fragment_cli_without_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "fragments.json"
            subprocess.run([sys.executable, "-m", "fgreact", "fragment", "--reaction", "CCO>>CC=O",
                            "--output", str(target)], check=True)
            self.assertEqual(json.loads(target.read_text())[0]["reaction_smiles"], "CCO>>CC=O")


@unittest.skipUnless(os.environ.get("FGREACT_MODEL"), "Set FGREACT_MODEL to run real-checkpoint tests")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from fgreact import FGReact
        torch.set_num_threads(4)
        cls.model = FGReact(os.environ["FGREACT_MODEL"])
        cls.reactions = ["CCO>>CC=O", "CC(N)C(=O)O>>CC(=O)C(=O)O"]

    def test_ec3_prediction(self):
        predictions = self.model.predict(self.reactions, top_k=3)
        self.assertEqual(len(predictions), 2)
        for prediction in predictions:
            self.assertEqual(len(prediction), 3)
            self.assertGreaterEqual(prediction[0]["score"], prediction[1]["score"])
            self.assertIn(prediction[0]["ec3"], self.model.labels.values())

    def test_minimal_bundle(self):
        self.assertEqual({path.name for path in self.model.model_dir.iterdir()},
                         {"config.json", "vocab.txt", "label_map.json", "pytorch_model.bin"})
        self.assertEqual(set(self.model.config.fgreact), {"max_length", "sha256"})

    def test_batch_consistency(self):
        batch = self.model.encode(self.reactions, batch_size=2)
        single = self.model.encode(self.reactions, batch_size=1)
        self.assertEqual(batch.shape, (2, 512))
        np.testing.assert_allclose(batch, single, atol=2e-5, rtol=2e-5)
        self.assertTrue(np.isfinite(batch).all())

    def test_empty_and_invalid_options(self):
        self.assertEqual(self.model.encode([]).shape, (0, 512))
        self.assertEqual(self.model.predict([]), [])
        with self.assertRaises(TypeError):
            self.model.encode("CCO>>CC=O")
        with self.assertRaises(ValueError):
            self.model.encode(self.reactions, batch_size=0)
        with self.assertRaises(ValueError):
            self.model.predict(self.reactions, top_k=187)

    def test_raw_cls_normalization(self):
        vectors = self.model.encode(self.reactions, pooling="cls", cts_average=False, normalize=True)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
