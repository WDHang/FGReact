# FGReact – Functional group representations for biochemical reactions

**FGReact** is a reaction representation learning framework that uses functional groups as the fundamental learning units for biochemical reactions. Pretrained on chemical reactions and fine-tuned on biochemical reactions, FGReact provides tools for functional group fragmentation, reaction fingerprint extraction, EC classification at the third level (EC3), and attention visualization. The learned reaction fingerprints can be used for downstream tasks, including reaction similarity search and joint enzyme–reaction modeling.

[Installation](#installation) · [Model weights](#model-weights) · [Usage](#usage) · [Data](#data) · [Training](#training)

## Installation

Download and extract the [complete release package](https://github.com/WDHang/FGReact/releases/download/v0.1.0/FGReact-v0.1.0-full.zip), or clone the repository with [Git LFS](https://git-lfs.com/).

```bash
git lfs install
git clone https://github.com/WDHang/FGReact.git
cd FGReact
git lfs pull
```

From the FGReact directory, create and activate the Python 3.9 environment.

```bash
conda env create -f environment.yml
conda activate fgreact
```

In an existing Python 3.8–3.10 environment, run `python -m pip install -e .`.

- For attention visualization, run `python -m pip install -e '.[visualization]'`.
- For training, run `python -m pip install -e '.[training]'`.

## Model weights

- **Pretrained model (MLM)** for fine-tuning. [fgreact/models/pretrained/](fgreact/models/pretrained/)
- **Fine-tuned model (EC3)** for EC prediction, reaction fingerprints, and attention visualization. [fgreact/models/](fgreact/models/)

```python
from fgreact import load_pretrained_model

pretrained_model, tokenizer = load_pretrained_model("fgreact/models/pretrained")
```

## Usage

Run the Python examples in order from the FGReact directory. They share one
unmapped reaction SMILES in `reactants>>products` form, with `.` between molecules.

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

### 2. EC prediction

```python
from fgreact import FGReact

model = FGReact("fgreact/models")
ec3 = model.predict([reaction])[0]
print(ec3)  # 4.1.1
```

`predict` returns one EC3 label per reaction.

### 3. Reaction fingerprint

```python
fingerprints = model.encode([reaction])
print(fingerprints.shape)  # (1, 512)
```

`encode` returns a 512-dimensional fingerprint per reaction.

### 4. Attention visualization

```python
model.plot_attention(reaction, "outputs/attention.png")
```

![FGReact attention for the example reaction, with highlighted molecular structures and token-level bars](assets/example-attention.png)

Each bar shows attention from `[CLS]` to a functional group token in the original
reaction sequence, averaged across encoder layers and attention heads. The
groups follow the input molecule order. `model.attention(reaction)` returns
the token scores and molecule-local atom indices as records.

## Data

- **USPTO** for chemical pretraining. [Training split](data/uspto_train.txt.gz), [validation split](data/uspto_validation.txt.gz). [Lowe, Figshare](https://figshare.com/articles/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873), [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- **EnzymeMap** for biochemical fine-tuning and evaluation. [Download CSV](data/fgreact_enzymemap.csv). [Original EnzymeMap](https://doi.org/10.5281/zenodo.7841781), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Rhea** for external EC3 evaluation. [Download CSV](data/rhea_external_ec3.csv). [Rhea source](https://www.rhea-db.org/help/download), [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer).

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

## License

FGReact’s original code is licensed under the [MIT License](LICENSE).
