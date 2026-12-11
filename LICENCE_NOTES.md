# Licence notes

No licence is claimed for third-party data, and no code reuse licence is granted. The data conditions below apply to the third-party data and derived databases.

## Open Food Facts

Database: Open Database License (ODbL) 1.0; individual contents: Database Contents License (DbCL) 1.0. Attribution: Open Food Facts contributors. The analytic-sample identifiers, family assignments and split files in `splits/` are an Open Food Facts-derived database and are provided subject to ODbL 1.0 attribution and share-alike conditions.

## FNDDS and Menichetti et al.

Nutrient data and NOVA labels derive from Menichetti et al. (2023) and Zenodo record 7736993, DOI 10.5281/zenodo.7736993. The training file is not redistributed; obtain and cite it from Zenodo.

## Braesco et al.

Per-item expert assignment counts are publisher supplementary materials of Braesco et al. (2022), DOI 10.1038/s41430-022-01099-1, and are not redistributed. Packaged results include aggregate metrics and, in `braesco_lofo_influence.csv`, per-food names with derived majority share, vote entropy, uncertainty and leave-one-food-out metrics; they do not include the source supplementary count table.

## Third-party model

Any MiniLM use in the scripts is `sentence-transformers/all-MiniLM-L6-v2`; follow its repository terms and cite Reimers and Gurevych (2019) and Wang et al. (2020).
