import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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

if __name__ == "__main__":
    unittest.main()
