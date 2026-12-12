# FGReact

The granularity at which chemical information is organized is a fundamental design consideration in reaction representation learning. Although existing approaches predominantly operate at the atomic level, recurring patterns of chemical transformation can often be described in terms of functional groups. Here we introduce FGReact, a framework for biochemical reaction representation learning that uses functional groups as basic learning units. Through pretraining on large-scale chemical reaction data and subsequent adaptation to biochemical reactions, FGReact learns representations that better capture chemical relationships within biochemical reaction space, outperforming the evaluated atom-level baselines in reaction classification and similar reaction retrieval. Furthermore, treating functional groups as basic learning units enables the model to learn reaction information at a structural granularity relevant to chemical transformations, with attention analyses revealing greater attention to functional groups involved in these transformations. These results highlight the importance of aligning the granularity of learning units with the chemical structures that characterize reactions.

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

The model checkpoint is in `fgreact/models/`. Run `git lfs pull`
from an existing checkout to download the weights. The model configuration,
vocabulary, and EC3 label map accompany the checkpoint. FGReact verifies the
weights, vocabulary, and label-map checksums before loading.

## Usage

Run the examples in order from the repository root. They all use the same reaction.

### 1. Functional-group fragmentation

![Reaction structures of acetaldehyde and 3-hydroxybenzaldehyde forming the (2S) product](assets/example-reaction.png)

```python
from fgreact import fragment_reaction

reaction = "CC=O.O=Cc1cccc(O)c1>>C[C@H](O)C(=O)c1cccc(O)c1"
fragments = fragment_reaction(reaction)
print(fragments["tokens"])
```

| Side | Molecule | Functional-group tokens |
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

*FGReact panel from the manuscript for the same reaction.*

Each bar shows attention from `[CLS]` to a functional-group token in the original
reaction sequence, averaged across encoder layers and attention heads. The
groups follow the input molecule order. `model.attention(reaction)` returns
the token scores and molecule-local atom indices as records.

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

Run `fgreact attention --help` for the single-reaction plotting command.

## Input format

Use unmapped reaction SMILES in `reactants>>products` form, with `.` between
molecules. For prediction and fingerprint extraction, use reactions that fit
the checkpoint's 512-token limit, including special tokens.

## Data

| Dataset | File | Role |
| --- | --- | --- |
| USPTO | [uspto_train.txt.gz](data/uspto_train.txt.gz) | Chemical pretraining, train |
| USPTO | [uspto_validation.txt.gz](data/uspto_validation.txt.gz) | Chemical pretraining, validation |
| FGReact-curated EnzymeMap | [fgreact_enzymemap.csv](data/fgreact_enzymemap.csv) | Biochemical fine-tuning and evaluation |
| Rhea | [rhea_external_ec3.csv](data/rhea_external_ec3.csv) | External EC3 evaluation |

### USPTO

Each decompressed line contains a reaction SMILES. The chemical pretraining
splits used deduplicated patent grant and application records with
RDKit-parseable reactions. The gzip archives preserve the original split
contents and order. Use `git lfs pull` to retrieve the archives if the clone
contains LFS pointers.

Original USPTO dataset. [Lowe, D. *Chemical reactions from US patents (1976–Sep2016)* (Figshare, 2017)](https://figshare.com/articles/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873). Upstream license. [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

### FGReact-curated EnzymeMap

The FGReact-curated dataset provides training, validation, and test splits. The CSV
columns are `reaction_id`, `reaction_smiles`, `ec3`, `label_id`, and `split`.

Source and upstream terms. [Original EnzymeMap dataset (Heid et al.)](https://doi.org/10.5281/zenodo.7841781), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Rhea

The CSV for the filtered external evaluation set includes
the project `reaction_id`, `reaction_smiles`, `ec3`, the original `rhea_id`,
and the source `ec` annotation. The export standardizes the column names and
preserves the selected rows, reaction SMILES, identifiers, and EC labels.

Source and upstream terms. [Rhea, SIB Swiss Institute of Bioinformatics](https://www.rhea-db.org/help/download), [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer).

## License

The [MIT license](LICENSE) applies to the original FGReact software and its
documentation. The [third-party notices](NOTICE) give the applicable terms
for incorporated upstream code. Model files in `fgreact/models/` and
datasets are subject to the terms of their respective rights holders.
