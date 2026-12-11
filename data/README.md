# FGReact reaction datasets

| Dataset | File | Reactions | Role |
| --- | --- | ---: | --- |
| USPTO | [uspto_train.txt.gz](uspto_train.txt.gz) | 2,071,945 | Chemical pretraining, train |
| USPTO | [uspto_validation.txt.gz](uspto_validation.txt.gz) | 108,981 | Chemical pretraining, validation |
| EnzymeMap | [enzymemap_seed_3407.csv](enzymemap_seed_3407.csv) | 32,269 | Biochemical fine-tuning and evaluation |
| Rhea | [rhea_external_ec3.csv](rhea_external_ec3.csv) | 5,344 | External EC3 evaluation |

## USPTO

The two files are the chemical pretraining splits. Each decompressed line
contains one reaction SMILES. The split used deduplicated patent grant and
application records and excluded reactions that RDKit could not parse. The
gzip archives preserve the original split contents and order. Use
`git lfs pull` to retrieve the archives if the clone contains LFS pointers.

Source and upstream terms. [Daniel Lowe, Chemical reactions from US patents (1976–Sep 2016)](https://doi.org/10.6084/m9.figshare.5104873), [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## EnzymeMap

The curated seed-3407 split spans 186 EC3 classes and contains 25,781 training,
3,241 validation, and 3,247 test reactions. The CSV columns are `reaction_id`,
`reaction_smiles`, `ec3`, `label_id`, and `split`.

Source and upstream terms. [Heid et al., EnzymeMap](https://doi.org/10.5281/zenodo.7841781), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Rhea

The filtered external evaluation set spans 158 EC3 classes. The CSV includes
the project `reaction_id`, `reaction_smiles`, `ec3`, the original `rhea_id`,
and the source `ec` annotation. The export standardizes the column names and
preserves the selected rows, reaction SMILES, identifiers, and EC labels.

Source and upstream terms. [Rhea, SIB Swiss Institute of Bioinformatics](https://www.rhea-db.org/help/download), [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer).
