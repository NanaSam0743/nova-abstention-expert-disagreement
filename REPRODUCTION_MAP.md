# Reproduction map: 17-page paper

Stored CSVs are in `results_map/` unless stated. Data placement and the project root are described in `README.md` and `DATA_DOWNLOAD.md`.

| Paper item | Generating/checking code | Packaged output |
|---|---|---|
| Table 1 summary | scripts 10, 11, 13, 23; `pipeline/reproduce_tables.py` | multiseed, workflow, replication and baseline CSVs below |
| Table 2 Braesco | 11, 15, 23 | `multiseed_summary.csv`, `multiseed_per_seed.csv`, `braesco_bootstrap_cis_seedavg.csv`, `braesco_soft_label_calibration.csv`, `braesco_majority_random_baselines.csv` |
| Figure 1 Braesco scatter | 17 (needs frozen project probabilities and parsed Braesco input) | `figures/figure_1_braesco_uncertainty.png`; summary/interval CSVs above; per-food LOFO derived metrics in `braesco_lofo_influence.csv` |
| Workflow Section 4.2 | 10, 23 | `expert_workflow_frozen_thresholds_off_braesco.csv` |
| Table 3 branded | 04, 05, 11 | `multiseed_summary.csv`, `multiseed_per_seed.csv`, `headtohead_off.csv`, `hybrid_family_results.csv` |
| Table 4 FNDDS | 11 | `multiseed_summary.csv`, `fndds_corrected_overall_seed42.csv`, `fndds_selective_frozen_seed42.csv`, `fndds_bootstrap_cis.csv` |
| Table 5 replication | 12-14; paired p recomputed in `pipeline/reproduce_tables.py` | `replication_summary.csv`, `replication_primary_fold_results.csv` |
| Appendix A, Table A1 | 13-14 | `replication_table_a1_summary.csv`, `replication_holm_comparisons.csv`, `replication_svm_auc_check.csv` |
| Figure A1 | 24 from packaged counts; counts from 14 | `figure_a1_confusion_counts.csv`, `figures/figure_a1_confusion_matrix.png` |
| Appendix B, Table A2 | 11 | `fndds_corrected_perclass_seed42.csv`, `fndds_confusion_long_seed42.csv`, `fndds_selective_frozen_seed42.csv` |
| Appendix C, Table A3 | 10 then 23 | `expert_reliability_sensitivity_table_a3.csv`, `expert90_coverage_breakeven_grid.csv`, `braesco_majority_random_baselines.csv` |
| Appendix D robustness | 15, 21 | `braesco_bootstrap_cis_seedavg.csv`, `braesco_lofo_summary.csv`, `braesco_lofo_influence.csv`, `braesco_robustness.csv`, soft-label CSVs |
| Appendix E, Table A4 AURC | 21-22 | `selective_aurc_off_seed42.csv`, `selective_aurc_bootstrap_ci_seed42.csv` |
| Appendix F calibration | 11, 21 | `calibration_off_seed42.csv`, `calibration_classwise_off_seed42.csv`, `calibration_reliability_bins_seed42.csv` |
| Figure A2 | 21 originally; 24 from packaged bins | `calibration_reliability_bins_seed42.csv`, `figures/figure_a2_reliability_diagrams.png` |
| Appendix G family audit | 01, 08, 09, 16, 21-22 | cross-partition, proxy-audit and family-sensitivity CSVs; `splits/parts/` |

## Dependency notes

- Obtain data as in `DATA_DOWNLOAD.md`. Parse Braesco publisher supplements into `data_inspection/braesco_marketed_parsed.csv` with the fields read by scripts 03/10/15/21; source counts are not redistributed. Any CIQUAL/input file referenced by a script must likewise be obtained from its source and placed at the path named in that script.
- Scripts that reuse helpers from another script load it from `scripts/` (for example scripts 05 and 10 read script 04, script 07 loads script 08, and script 16 reads script 09).
- Script 09 is run separately with `t2`, `t3`, `t4a` or `t4b`.
- Later sections of script 10 read replication fold results, so produce the scripts 12-14 replication outputs first or run script 10 sections in dependency order. Scripts 21-22 use the frozen probability arrays, configurations and parsed inputs under `NOVA_PROJECT_ROOT`.
- Split parts reconstruct with `cat splits/parts/split_identifiers_part_*.csv > splits/split_identifiers.csv`. Seed 42 sizes: 84,037 train, 18,009 calibration, 18,012 test.
