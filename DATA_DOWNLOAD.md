# Data download and licences

Nothing in this package redistributes third-party data. Obtain each
source from its publisher and follow its licence.

| Source | How to obtain | Licence / terms | Used for |
|---|---|---|---|
| Open Food Facts bulk export, snapshot downloaded 2026-12-09, 4,954,788 products, SHA-256 `9e3834866cca24a8af0be7d537fc09a2eda030d5f5ba4f6eccf185727c1e49e4` | `https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz` or `python pipeline/download_data.py --download data/` | ODbL 1.0 database, DbCL 1.0 contents; share-alike and attribution for derived databases | Analytic sample of 120,058, family construction, training |
| FNDDS 2009-2010 training file and Menichetti source data | Zenodo record 7736993, DOI 10.5281/zenodo.7736993 | Other-open, no named licence recorded; cite, do not assume redistribution rights | 2,971-food external set; exact 2,484 subset codes |
| Braesco et al. (2022) supplementary tables | Article page, DOI 10.1038/s41430-022-01099-1, supplementary materials | Publisher terms; do not redistribute | 120 marketed foods x 159 evaluators, 111 generic x 177, per-item vote counts |
| MiniLM encoder `sentence-transformers/all-MiniLM-L6-v2` | Model repository | Repository terms; cite Reimers and Gurevych (2019), Wang et al. (2020) | Sentence-embedding robustness check |

Warnings:

- The live Open Food Facts export changes daily. A later download will
  not match the snapshot checksum, product counts or exact splits. The
  packaged split identifiers in `splits/` refer to the analysed snapshot
  and are derived data under ODbL share-alike; they carry the ODbL attribution/share-alike notice in `LICENCE_NOTES.md`.
- FNDDS sodium inverts from log scale to grams per 100 g. Do not divide
  by 1,000. Salt is 2.5 times sodium. See manuscript Section 3.5.
- Braesco vote counts are aggregate assignment counts, not individual
  rater records. No new human-subject data were collected.
