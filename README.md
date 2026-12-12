# FGReact

## Abstract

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
  averages BERT pooler outputs from the original and molecule-reordered views.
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
