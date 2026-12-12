# FGReact reaction datasets

| Dataset | File | Role |
| --- | --- | --- |
| USPTO | [uspto_train.txt.gz](uspto_train.txt.gz) | Chemical pretraining, train |
| USPTO | [uspto_validation.txt.gz](uspto_validation.txt.gz) | Chemical pretraining, validation |
| FGReact-curated EnzymeMap | [fgreact_enzymemap.csv](fgreact_enzymemap.csv) | Biochemical fine-tuning and evaluation |
| Rhea | [rhea_external_ec3.csv](rhea_external_ec3.csv) | External EC3 evaluation |

## USPTO

Each decompressed line contains a reaction SMILES. The chemical pretraining
splits used deduplicated patent grant and application records with
RDKit-parseable reactions. The gzip archives preserve the original split
contents and order. Use
`git lfs pull` to retrieve the archives if the clone contains LFS pointers.

Original USPTO dataset. [Lowe, D. *Chemical reactions from US patents (1976–Sep2016)* (Figshare, 2017)](https://doi.org/10.6084/m9.figshare.5104873). Upstream license. [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## FGReact-curated EnzymeMap

The FGReact-curated dataset provides training, validation, and test splits. The CSV
columns are `reaction_id`, `reaction_smiles`, `ec3`, `label_id`, and `split`.

Source and upstream terms. [Original EnzymeMap dataset (Heid et al.)](https://doi.org/10.5281/zenodo.7841781), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Rhea

The CSV for the filtered external evaluation set includes
the project `reaction_id`, `reaction_smiles`, `ec3`, the original `rhea_id`,
and the source `ec` annotation. The export standardizes the column names and
preserves the selected rows, reaction SMILES, identifiers, and EC labels.

Source and upstream terms. [Rhea, SIB Swiss Institute of Bioinformatics](https://www.rhea-db.org/help/download), [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer).
