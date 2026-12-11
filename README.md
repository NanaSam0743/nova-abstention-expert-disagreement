# When Should a NOVA Classifier Abstain? Benchmarking Model Uncertainty Against Expert Disagreement

Code and packaged result tables for the 17-page paper by Saqib Hussain Bangash, Tanzeel Abbas, and Muhammad Atif Saeed.

![Figure 1: model uncertainty against expert vote entropy for 120 Braesco marketed foods](figures/figure_1_braesco_uncertainty.png)

*Figure 1. Model uncertainty against expert vote entropy for 120 Braesco marketed foods (159 evaluators each); orange circles are disputed foods (majority share below 60%, n = 17). Spearman rho = 0.8502, 95% bootstrap interval [0.794, 0.886].*

## What is included

- `scripts/01`-`18`: data preparation, modelling, calibration, external validation, replication, robustness and main-figure scripts.
- `scripts/21`-`22`: Appendix D-G analyses (Braesco subgroups/thresholds, AURC paired-bootstrap intervals, seed-42 calibration and family audit).
- `scripts/23`: Appendix C expert-reliability sensitivity, majority/random baselines and the evaluated coverage grid, from packaged CSVs.
- `scripts/24`: Figures A1-A2 from packaged CSVs.
- `results_map/`: stored result CSVs behind Tables 1-5, Figure 1 and Appendices A-G. See `REPRODUCTION_MAP.md`.
- `configs/`, frozen panels/configurations/calibrators; `splits/parts/`, eight ordered Open Food Facts-derived split-identifier parts.
- `figures/`: Figure 1 and Appendix Figures A1-A2 as in the paper.
- `pipeline/`: checksum, synthetic smoke and stored-result correspondence checks.

Third-party raw data, Braesco supplementary vote-count tables, the FNDDS training file, fitted model pickles and large probability arrays are not redistributed.

## Checks needing no external data

    python pipeline/verify_checksums.py
    python pipeline/smoke_test.py
    python pipeline/reproduce_tables.py
    python scripts/23_expert_reliability_baselines.py
    python scripts/24_make_appendix_figures.py

`reproduce_tables.py` checks the packaged CSVs against the paper values, and the smoke test exercises the pipeline logic on synthetic data.

## Reproducing the analyses

Set `NOVA_PROJECT_ROOT` to the working directory (the current directory is used by default), obtain the source data as described in `DATA_DOWNLOAD.md`, and run the scripts in the dependency order given in `REPRODUCTION_MAP.md`. The scripts read and write the project directories named there (`stage1/`, `stage2/`, `stage3/`, `accuracy/`, `robustness/`, `multiseed/`, `replication/`, `appendix_analyses/`, `data_inspection/`), so intermediate outputs need to be in place before the scripts that use them. In particular, replication outputs from scripts 12-14 are used by later sections of script 10, script 09 is run with one of `t2`, `t3`, `t4a`, `t4b`, and `data_inspection/braesco_marketed_parsed.csv` is parsed from the publisher supplement. Because the live Open Food Facts export changes, exact numerical agreement requires the analysed 2026-12-09 snapshot.

Headline seeds are 42, 1 and 2. Nothing was tuned on Braesco, FNDDS or the Open Food Facts test partition; calibrators and thresholds were frozen before testing.

## Licences

See `LICENCE_NOTES.md`. Open Food Facts-derived split identifiers carry ODbL attribution/share-alike conditions. No code reuse licence is granted.
