# FGReact – Functional group representations for biochemical reactions

**FGReact** is a reaction representation learning framework that uses functional groups as the fundamental learning units for biochemical reactions. Pretrained on chemical reactions and fine-tuned on biochemical reactions, FGReact provides tools for functional group fragmentation, reaction fingerprint extraction, EC classification at the third level (EC3), and attention visualization. The learned reaction fingerprints can be used for downstream tasks, including reaction similarity search and joint enzyme–reaction modeling.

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

Run `git lfs pull` from the repository root to download the model weights.

- **Pretrained model (MLM)** in `fgreact/models/pretrained/`.
- **Fine-tuned model (EC3)** in `fgreact/models/`. Load it with
  `FGReact("fgreact/models")` for the examples below.

```python
from fgreact import load_pretrained_model

pretrained_model, tokenizer = load_pretrained_model("fgreact/models/pretrained")
```

## Usage

Run the Python examples in order from the repository root. They all use the same
reaction. Pass an unmapped reaction SMILES in `reactants>>products` form, with
`.` between molecules. Model inputs must fit within 512 tokens, including special
tokens.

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

### 2. EC3 prediction

```python
from fgreact import FGReact

model = FGReact("fgreact/models")
ec3 = model.predict([reaction])[0]
print(ec3)  # 4.1.1
```

`predict` returns one EC3 label per reaction.

### 3. Reaction fingerprint extraction

```python
fingerprints = model.encode([reaction])
print(fingerprints.shape)  # (1, 512)
```

`encode` returns a 512-dimensional vector per reaction. By default it averages
BERT pooler outputs from the original and molecule-reordered views.

### 4. Attention visualization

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

## Data

- **USPTO** for chemical pretraining. [Training split](data/uspto_train.txt.gz), [validation split](data/uspto_validation.txt.gz). [Lowe, Figshare](https://figshare.com/articles/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873), [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- **EnzymeMap** for biochemical fine-tuning and evaluation. [Download CSV](data/fgreact_enzymemap.csv). [Original EnzymeMap](https://doi.org/10.5281/zenodo.7841781), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Rhea** for external EC3 evaluation. [Download CSV](data/rhea_external_ec3.csv). [Rhea source](https://www.rhea-db.org/help/download), [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer).

## Training

Run from the repository root after installation and `git lfs pull`.

```bash
python -m fgreact.train pretrain --device cuda --fp16
python -m fgreact.train finetune --device cuda --pretrained-model outputs/pretraining/best_model
```

Pretraining initializes a model from the bundled configuration and vocabulary
and learns from the USPTO splits using masked functional group tokens.
Fine-tuning uses the EnzymeMap training and validation splits for EC3
classification with compound token swapping. Omit `--pretrained-model` to
fine-tune from the bundled pretrained weights. For CPU runs, use `--device cpu`
and leave off `--fp16`.

Use `--train-data` and `--validation-data` for custom pretraining inputs, or
`--data` for a fine-tuning CSV with `reaction_smiles`, `ec3`, `label_id`, and
`split` columns. Inputs over `--max-length` are counted and skipped. Each run
writes checkpoints and validation metrics to a new directory selected with
`--output`. The `best_model/` bundle is selected by validation loss for
pretraining and validation accuracy for fine-tuning.
Run either subcommand with `--help` to see its arguments.

## License

FGReact’s original code is licensed under the [MIT License](LICENSE).
