#!/usr/bin/env python3
"""Reproduce manuscript headline tables from results_map CSVs.
This checks that the packaged result tables contain the manuscript
headline numbers. Full re-estimation uses scripts/ in run order."""
import os, sys
import pandas as pd
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RM = os.path.join(HERE, "..", "results_map")

def main():
    ms = pd.read_csv(os.path.join(RM, "multiseed_summary.csv"))
    def get(model, dataset, method, col):
        r = ms[(ms.model == model) & (ms.dataset == dataset) &
               (ms.method == method)]
        assert len(r) == 1, (model, dataset, method)
        return float(r[col].iloc[0])
    checks = [
        ("OFF nutrient macro-F1 Dirichlet 0.8086",
         get("nutrient_lgbm_expanded19", "OFF_test", "dirichlet",
             "macro_f1_mean"), 0.8086),
        ("OFF ingredient macro-F1 Dirichlet 0.9065",
         get("ingredient_word_char_C10", "OFF_test", "dirichlet",
             "macro_f1_mean"), 0.9065),
        ("Braesco rho temperature 0.8502",
         get("ingredient_word_char_C10", "Braesco_marketed_120",
             "temperature", "rho_unc_entropy_mean"), 0.8502),
        ("Braesco AUC temperature 0.9044",
         get("ingredient_word_char_C10", "Braesco_marketed_120",
             "temperature", "auc_disputed_mean"), 0.9044),
        ("Braesco agreement vector 0.9222",
         get("ingredient_word_char_C10", "Braesco_marketed_120",
             "vector", "majority_agreement_mean"), 0.9222),
        ("FNDDS macro-F1 vector 0.6896",
         get("nutrient_lgbm_panel9", "FNDDS_external_corrected", "vector",
             "macro_f1_mean"), 0.6896),
    ]
    # Expanded 17-page-paper checks from packaged stored results. These
    # verify table correspondence; they are not full re-estimation.
    def csv(name): return pd.read_csv(os.path.join(RM, name))
    h=csv("headtohead_off.csv"); h=h[(h.method=="base_hgb_methodology")&(h.split=="family")&(h.panel=="expanded19")]
    hy=csv("hybrid_family_results.csv"); hy=hy[hy.model=="hybrid_convex"].iloc[0]
    f=csv("fndds_corrected_overall_seed42.csv"); et=f[(f.model=="nutrient_et_panel9")&(f.method=="temperature")].iloc[0]
    r=csv("replication_primary_fold_results.csv")
    piv=r.pivot_table(index=["seed","fold"],columns="model",values="macro_f1")
    d=piv.LGBM_OURS_FULL-piv.HGB
    tt=d.mean()/np.sqrt((1/len(d)+0.25)*d.var(ddof=1)); pval=2*stats.t.sf(abs(tt),14)
    cal=r[r.model=="LGBM_OURS_CAL"]
    a3=csv("expert_reliability_sensitivity_table_a3.csv")
    fix=csv("braesco_robustness.csv")
    nova3=fix[(fix.analysis=="rho within NOVA3 majority")&(fix.method=="temperature")].iloc[0]
    cross=csv("family_cross_partition_check.csv")
    checks += [
        ("Table 3 fixed HGB macro-F1 0.7605 (paper 0.761)", h.macro_f1.mean(), 0.7605),
        ("Table 3 hybrid macro-F1 0.9173", hy.macro_f1, 0.9173),
        ("Table 4 ExtraTrees macro-F1 0.6994", et.macro_f1, 0.6994),
        ("Table 5 LightGBM macro-F1 0.8174", piv.LGBM_OURS_FULL.mean(), 0.8174),
        ("Table 5 replicated HGB macro-F1 0.8169", piv.HGB.mean(), 0.8169),
        ("Table 5 corrected paired p 0.9733", pval, 0.9733),
        ("Table 5 selective macro-F1 0.9180", cal.sel_macro_80.mean(), 0.9180),
        ("Table 5 selective coverage 0.7880", cal.coverage_80.mean(), 0.7880),
        ("Appendix D NOVA 3 rho 0.2604", nova3.rho_mean, 0.2604),
        ("Appendix G crossing families 0", float(cross.families_crossing_partitions.sum()), 0.0),
    ]
    assert [round(x,1) for x in a3.off_errors_per_1000]==[72.5,52.4,32.2,22.1]
    assert [round(x,1) for x in a3.braesco_errors_per_1000]==[81.7,60.0,38.3,27.5]
    print("PASS Table A3 exact rounded errors")
    ok = True
    for name, val, target in checks:
        good = abs(val - target) < 0.00005
        ok &= good
        print(("PASS" if good else "FAIL"), name, "packaged", round(val, 4))
    soft = pd.read_csv(os.path.join(RM, "braesco_soft_label_calibration.csv"))
    print("\nSoft-label calibration vs expert vote distribution:")
    print(soft.round(4).to_string(index=False))
    cis = pd.read_csv(os.path.join(RM, "braesco_bootstrap_cis_seedavg.csv"))
    print("\nBraesco seed-averaged bootstrap CIs:")
    print(cis[["metric", "point", "ci95_lo", "ci95_hi"]].round(4)
          .to_string(index=False))
    fam = os.path.join(RM, "family_grouping_sensitivity_reruns.csv")
    if os.path.exists(fam):
        print("\nFamily grouping sensitivity reruns (seed 42):")
        print(pd.read_csv(fam)[["grouping", "model", "accuracy",
                                "macro_f1"]].round(4).to_string(index=False))
    print("\nALL HEADLINE CHECKS PASS" if ok else "\nHEADLINE CHECK FAILED")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
