import os
import unittest


@unittest.skipUnless(os.environ.get("FGREACT_MODEL"), "Set FGREACT_MODEL to run real-checkpoint tests")
class EC3PredictionTests(unittest.TestCase):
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

    def test_empty_and_invalid_options(self):
        self.assertEqual(self.model.predict([]), [])
        with self.assertRaises(ValueError):
            self.model.predict(self.reactions, top_k=187)


if __name__ == "__main__":
    unittest.main()
