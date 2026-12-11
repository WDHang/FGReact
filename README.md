# FGReact

FGReact applies functional-group tokenization to biochemical reactions. It
predicts third-level Enzyme Commission (EC3) classes, extracts 512-dimensional
reaction fingerprints, and exposes the underlying functional-group fragmentation.

## Installation

Run the commands from the repository root. The environment uses Python 3.9.

```bash
conda env create -f environment.yml
conda activate fgreact
```

With a compatible Python 3.8–3.10 environment, run `python -m pip install -e .`.
CPU is the default. Pass `--device cuda` to run inference with a compatible CUDA
installation.

## Model weights

The seed-3407, epoch-77 checkpoint is in `fgreact/models/`. The weights use
[Git LFS](https://git-lfs.com/). Install Git LFS before cloning.

```bash
git lfs install
git clone https://github.com/WDHang/FGReact.git
cd FGReact
```

From an existing checkout, run `git lfs pull` to download the weights. The
model configuration, vocabulary, and EC3 label map accompany the checkpoint.
FGReact verifies the weights, vocabulary, and label-map checksums before loading.
Use a trusted checkpoint.

## Example reaction

All three commands below use the reaction shown in Fig. 2a of the FGReact
manuscript. Acetaldehyde and 3-hydroxybenzaldehyde form
(2S)-2-hydroxy-1-(3-hydroxyphenyl)propan-1-one.

```text
CC=O.O=Cc1cccc(O)c1>>C[C@H](O)C(=O)c1cccc(O)c1
```

## Predict EC3 classes

```bash
fgreact predict --model fgreact/models --input examples/reactions.csv \
  --top-k 3 --output outputs/ec3_predictions.json
```

Predictions rank the model's 186 EC3 classes and include softmax scores.

## Extract reaction fingerprints

```bash
fgreact embed --model fgreact/models --input examples/reactions.csv \
  --output outputs/reaction_vectors.npy
```

The default fingerprint averages BERT pooler outputs from the original and
CTS-swapped views. The companion `.rows.csv` maps each output row to its input
reaction ID. Use matching pooling and view settings when comparing vectors.

## Inspect functional-group fragmentation

This command runs without model weights.

```bash
fgreact fragment --input examples/reactions.csv --output outputs/fragments.json
```

The `tokens` field in the output contains the AEFG tokens and separators.

```json
[
  "C:0|d:0",
  "C=O:2,1|d:2,1^b:1,2,2,4",
  ".",
  "C=O:1,0|d:1,0^b:0,1,2,4",
  "c1ccccc1:2,3,4,5,6,8|d:2,3,4,5,4,3",
  "cO:7,6|d:5,4",
  ">>",
  "C:0|d:0",
  "CO:2,1|d:2,1^s:1,3",
  "C=O:4,3|d:3,2^b:3,4,2,4",
  "c1ccccc1:5,6,7,8,9,11|d:3,4,5,6,5,4",
  "cO:10,9|d:6,5"
]
```

Each unit's atom indices refer to the canonical SMILES in the returned
`reactants` and `products` lists.

## Input and tests

Use unmapped reaction SMILES in `reactants>>products` form, with `.` between
molecules. CSV inputs require `reaction_id` and `reaction_smiles` columns. For
prediction and fingerprint extraction, use reactions that fit the checkpoint's
512-token limit, including special tokens.

```bash
python -m unittest discover -s tests -v
FGREACT_MODEL=fgreact/models python -m unittest discover -s tests -v
```

The second command also checks inference with the real checkpoint.

## Data sources

The seed-3407 biochemical split contains 32,269 reactions across 186 EC3 classes.
Datasets are distributed separately. The upstream sources are the
[Lowe USPTO patent reaction dataset](https://figshare.com/articles/dataset/5104873),
[EnzymeMap](https://github.com/hesther/enzymemap), and
[Rhea](https://www.rhea-db.org/help/download).
