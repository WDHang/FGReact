# FGReact

FGReact applies functional-group tokenization to biochemical reactions. It
predicts third-level Enzyme Commission (EC3) classes, extracts 512-dimensional
reaction fingerprints, and exposes the underlying functional-group fragmentation.

## Installation

Install [Git LFS](https://git-lfs.com/) before cloning. The Conda environment
uses Python 3.9.

```bash
git lfs install
git clone https://github.com/WDHang/FGReact.git
cd FGReact
conda env create -f environment.yml
conda activate fgreact
```

With a compatible Python 3.8–3.10 environment, run `python -m pip install -e .`
from the repository root.

## Model weights

The seed-3407, epoch-77 checkpoint is in `fgreact/models/`. Run `git lfs pull`
from an existing checkout to download the weights. The model configuration,
vocabulary, and EC3 label map accompany the checkpoint. FGReact verifies the
weights, vocabulary, and label-map checksums before loading.

## Python usage

Run this example from the repository root. The reaction combines acetaldehyde
and 3-hydroxybenzaldehyde to form (2S)-2-hydroxy-1-(3-hydroxyphenyl)propan-1-one.

```python
from fgreact import FGReact, fragment_reaction

reaction = "CC=O.O=Cc1cccc(O)c1>>C[C@H](O)C(=O)c1cccc(O)c1"
model = FGReact("fgreact/models")

ec3 = model.predict([reaction])[0]
fingerprints = model.encode([reaction])
fragments = fragment_reaction(reaction)

print(ec3)
print(fingerprints.shape)
print(fragments["tokens"])
```

- **EC3 prediction.** `predict` returns one EC3 label as a string per reaction.
- **Reaction fingerprints.** `encode` returns an array with one 512-dimensional
  vector per reaction, so this example has shape `(1, 512)`. The default
  averages BERT pooler outputs from the original and CTS-swapped views.
- **Functional-group fragmentation.** `fragment_reaction` returns the AEFG
  tokens and molecule-local atom indices for the canonical SMILES in
  `reactants` and `products`. This function works without model weights.

## Command-line usage

For batch processing, supply a CSV named `reactions.csv` with `reaction_id` and
`reaction_smiles` columns.

```bash
fgreact predict --model fgreact/models --input reactions.csv --output outputs/ec3_predictions.json
fgreact embed --model fgreact/models --input reactions.csv --output outputs/reaction_vectors.npy
fgreact fragment --input reactions.csv --output outputs/fragments.json
```

The EC3 JSON output contains one `ec3` field per reaction. The
fingerprint output includes a companion `.rows.csv` that maps each vector
to its reaction ID. Pass `--device cuda` to prediction or fingerprint extraction
to use a compatible CUDA installation. In Python, set `device="cuda"` when
creating the model. Both interfaces use CPU by default.

## Input format

Use unmapped reaction SMILES in `reactants>>products` form, with `.` between
molecules. For prediction and fingerprint extraction, use reactions that fit
the checkpoint's 512-token limit, including special tokens.

## Data sources

The seed-3407 biochemical split contains 32,269 reactions across 186 EC3 classes.
Datasets are distributed separately. The upstream sources are the
[Lowe USPTO patent reaction dataset](https://figshare.com/articles/dataset/5104873),
[EnzymeMap](https://github.com/hesther/enzymemap), and
[Rhea](https://www.rhea-db.org/help/download).

## License

The [MIT license](LICENSE) applies to the original FGReact software and its
documentation. The [third-party notices](NOTICE) give the applicable terms
for incorporated upstream code. Model files in `fgreact/models/` and
datasets are subject to the terms of their respective rights holders.
