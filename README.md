# FGReact

### Functional groups as learning units for biochemical reaction representation

![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13.0-EE4C2C)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

[Installation](#installation) · [Model weights](#model-weights) · [Usage](#usage) · [Command-line usage](#command-line-usage) · [Datasets](#datasets) · [Training](#training)

## Overview

**FGReact** is a reaction representation learning framework that uses functional groups as the fundamental learning units for biochemical reactions. Pretrained on chemical reactions and fine-tuned on biochemical reactions, FGReact supports functional group fragmentation, reaction fingerprint extraction, third-level EC classification (EC3), and attention visualization. The learned reaction fingerprints can serve as input features for downstream tasks such as reaction similarity search and joint enzyme–reaction modeling.

| Component | Description |
| --- | --- |
| AEFG | Functional group fragmentation with atom indices, topological distances, chirality and bond information |
| CTS | Compound token swapping to reduce sensitivity to molecular input order |
| Reaction fingerprints | 512-dimensional learned reaction representations |
| EC classification | Prediction of third-level EC numbers from reaction SMILES |
| Attention visualization | Visualization of attention scores associated with functional group tokens |

## Installation

Install [Git LFS](https://git-lfs.com/) before cloning the repository. The recommended Conda environment uses Python 3.9.

```bash
git lfs install
git clone https://github.com/WDHang/FGReact.git
cd FGReact
git lfs pull
conda env create -f environment.yml
conda activate fgreact
```

Alternatively, install FGReact in an existing compatible Python 3.8–3.10 environment:

```bash
python -m pip install -e .
```

Optional dependencies are available for visualization and training:

```bash
python -m pip install -e '.[visualization]'
python -m pip install -e '.[training]'
```

## Model weights

Two model checkpoints are provided:

| Checkpoint | Location | Purpose |
| --- | --- | --- |
| Pretrained FGReact (MLM) | [fgreact/models/pretrained/](fgreact/models/pretrained/) | Masked language modeling and subsequent fine-tuning |
| Fine-tuned FGReact (EC3) | [fgreact/models/](fgreact/models/) | Reaction fingerprint extraction, EC3 prediction and attention visualization |

Run `git lfs pull` from the repository root if the model weights have not been downloaded. Model assets are verified against their recorded checksums when loaded.

To access the pretrained model and its tokenizer:

```python
from fgreact import load_pretrained_model

pretrained_model, tokenizer = load_pretrained_model("fgreact/models/pretrained")
```

## Usage

Run the following examples from the repository root. FGReact accepts unmapped reaction SMILES in `reactants>>products` format, with molecules separated by `.`.

The model input limit includes special tokens. Overlength inputs are truncated with a warning for fingerprint extraction and EC prediction; attention visualization rejects overlength inputs. Avoid truncation when complete reaction information is required.

### 1. Functional group fragmentation

The AEFG module (atom-environment-based functional group fragmentation) converts
reaction SMILES into functional group tokens.

![Reaction structures of acetaldehyde and 3-hydroxybenzaldehyde forming the (2S) product](assets/example-reaction.png)

```python
from fgreact import fragment_reaction

reaction = "CC=O.O=Cc1cccc(O)c1>>C[C@H](O)C(=O)c1cccc(O)c1"
fragments = fragment_reaction(reaction)
print(fragments["tokens"])
```

| Side | Molecule | Functional group tokens |
| --- | --- | --- |
| Reactant | Acetaldehyde | `C`, `C=O` |
| Reactant | 3-Hydroxybenzaldehyde | `C=O`, `c1ccccc1`, `cO` |
| Product | (2S)-2-Hydroxy-1-(3-hydroxyphenyl)propan-1-one | `C`, `CO`, `C=O`, `c1ccccc1`, `cO` |

The annotated output includes atom indices, topological distances, chirality,
and bond information. Atom indices refer to the canonical SMILES in the
returned `reactants` and `products` lists. Fragmentation runs without model weights.

<details>
<summary>Annotated token sequence</summary>

| Token | Atom indices | Topological distances | Chirality | Bond information |
| --- | --- | --- | --- | --- |
| `C` | 0 | 0 |  |  |
| `C=O` | 2, 1 | 2, 1 |  | 1–2, double |
| `.` |  |  |  |  |
| `C=O` | 1, 0 | 1, 0 |  | 0–1, double |
| `c1ccccc1` | 2, 3, 4, 5, 6, 8 | 2, 3, 4, 5, 4, 3 |  |  |
| `cO` | 7, 6 | 5, 4 |  |  |
| `>>` |  |  |  |  |
| `C` | 0 | 0 |  |  |
| `CO` | 2, 1 | 2, 1 | 1 (S) |  |
| `C=O` | 4, 3 | 3, 2 |  | 3–4, double |
| `c1ccccc1` | 5, 6, 7, 8, 9, 11 | 3, 4, 5, 6, 5, 4 |  |  |
| `cO` | 10, 9 | 6, 5 |  |  |

Distances count bonds from atom `0` of each canonical molecule and follow the
order in the atom-index column. Chirality entries give the atom index and its
configuration. Bond entries give the atom pair and bond type, with stereochemistry when annotated.
The `.` rows separate molecules, and `>>` separates the two reaction sides.

</details>

### 2. Reaction fingerprint extraction

Load the fine-tuned model and extract a reaction fingerprint:

```python
from fgreact import FGReact

model = FGReact("fgreact/models", device="cpu")
fingerprints = model.encode([reaction])
print(fingerprints.shape)  # (1, 512)
```

Use `device="cuda"` when a compatible CUDA device is available.

By default, `encode` averages pooler representations from the original and molecule-reordered reaction views. Optional arguments include `batch_size`, `pooling` (`pooler`, `cls`, or `mean`), `cts_average`, and `normalize`.

### 3. EC classification

```python
ec3 = model.predict([reaction])[0]
print(ec3)  # 4.1.1
```

The model returns one third-level EC label per input reaction. Prediction uses the original reaction view by default; set `cts_average=True` to average logits over the original and reordered views.

### 4. Reaction similarity search

Reaction fingerprints can be compared using cosine similarity. The following example ranks a small reference set against the query reaction defined above.

```python
import numpy as np

reference = [
    reaction,
    "CCO>>CC=O",
    "CC=O>>CC(=O)O",
]

query_fp = model.encode([reaction], normalize=True)[0]
reference_fp = model.encode(reference, normalize=True)

scores = reference_fp @ query_fp
for i in np.argsort(-scores):
    print(reference[i], float(scores[i]))
```

This example illustrates fingerprint-based retrieval; it is not a benchmark or an independent evaluation.

### 5. Attention visualization

Install the plotting extra from the repository root.

```bash
python -m pip install -e '.[visualization]'
```

```python
model.plot_attention(reaction, "outputs/attention.png")
```

![FGReact attention for the example reaction, with highlighted molecular structures and token-level bars](assets/example-attention.png)

Each bar shows attention from `[CLS]` to a functional group token in the original
reaction sequence, averaged across encoder layers and attention heads. The
groups follow the input molecule order. `model.attention(reaction)` returns
the token scores and molecule-local atom indices as records.

## Command-line usage

FGReact also provides a command-line interface for individual reactions and batch processing.

| Command | Output |
| --- | --- |
| `fgreact fragment` | Annotated functional group tokens (JSON) |
| `fgreact predict` | EC3 labels (JSON) |
| `fgreact embed` | Reaction fingerprints (NumPy array) |
| `fgreact attention` | Attention figure |

For batch processing, prepare a CSV file named `reactions.csv` with unique reaction identifiers:

```csv
reaction_id,reaction_smiles
R001,CCO>>CC=O
R002,CC=O>>CC(=O)O
```

Extract fingerprints:

```bash
fgreact embed --input reactions.csv --model fgreact/models --output outputs/fingerprints.npy
```

The embedding command also saves a row identifier CSV and a metadata JSON file. Use `fgreact --help` or `fgreact embed --help` for available options.

## Datasets

| Dataset | Role | Files | Source and license |
| --- | --- | --- | --- |
| USPTO | Chemical pretraining | [Training](data/uspto_train.txt.gz) · [Validation](data/uspto_validation.txt.gz) | [Lowe, Figshare](https://figshare.com/articles/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| EnzymeMap | Biochemical fine-tuning and evaluation | [CSV](data/fgreact_enzymemap.csv) | [EnzymeMap](https://doi.org/10.5281/zenodo.7841781) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Rhea | External EC3 evaluation | [CSV](data/rhea_external_ec3.csv) | [Rhea](https://www.rhea-db.org/help/download) · [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer) |

## Training

### Pretraining

Extract the USPTO splits and start pretraining on CUDA.

```bash
gzip -dk data/uspto_train.txt.gz data/uspto_validation.txt.gz
python -m fgreact.train pretrain --fp16
```

### Fine-tuning

Fine-tune on EnzymeMap from the bundled pretrained weights.

```bash
python -m fgreact.train finetune
```

To use your own pretrained weights, add `--model-path outputs/pretraining/best_model`.
For CPU training, add `--device cpu` and omit `--fp16` from the pretraining command.

For available training options, run:

```bash
python -m fgreact.train pretrain --help
python -m fgreact.train finetune --help
```

## License

FGReact's original code is licensed under the [MIT License](LICENSE). Third-party notices are provided in [licenses/third-party.txt](licenses/third-party.txt). Dataset licenses are listed separately above.
