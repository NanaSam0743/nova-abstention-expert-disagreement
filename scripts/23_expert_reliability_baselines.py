#!/usr/bin/env python3
"""Appendix C expert-reliability sensitivity and simple Braesco baselines.

Reads only the packaged frozen-threshold workflow CSV. Expected errors are
accepted-item errors plus assumed expert error rate times items reviewed.
The coverage grid also documents the paper's breakeven statement: at 90%
assumed expert reliability, errors avoided for the Open Food Facts
ingredient model are largest at the evaluated 80% target and decline when
coverage is reduced further (more items are reviewed). This is a grid-based
marginal breakeven, not a continuously optimised threshold.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_map"
w = pd.read_csv(R / "expert_workflow_frozen_thresholds_off_braesco.csv")

def one(model, dataset, target):
    d = w[(w.model == model) & (w.dataset == dataset) &
          (w.coverage_target == target)]
    assert len(d) == 1, (model, dataset, target, len(d))
    return d.iloc[0]

off = one("ingredient_word_char_C10", "OFF_test_rule_labels", 0.80)
bra = one("ingredient_word_char_C10", "Braesco_majority_disputed", 0.80)
off0 = one("ingredient_word_char_C10", "OFF_test_rule_labels", 1.00)
bra0 = one("ingredient_word_char_C10", "Braesco_majority_disputed", 1.00)
rows = []
for rel in [0.70, 0.80, 0.90, 0.95]:
    oe = off.residual_errors_per_1000 + (1-rel)*off.reviews_per_1000
    be = bra.residual_errors_per_1000 + (1-rel)*bra.reviews_per_1000
    rows.append(dict(
        assumed_expert_reliability=rel,
        off_reviews_per_1000=off.reviews_per_1000,
        off_errors_per_1000=oe,
        off_change_vs_no_review=oe-off0.residual_errors_per_1000,
        braesco_reviews_per_1000=bra.reviews_per_1000,
        braesco_errors_per_1000=be,
        braesco_change_vs_no_review=be-bra0.residual_errors_per_1000))
rel = pd.DataFrame(rows)
rel.to_csv(R / "expert_reliability_sensitivity_table_a3.csv", index=False)

grid = w[(w.model == "ingredient_word_char_C10") &
         (w.dataset == "OFF_test_rule_labels")].copy()
grid["expected_errors_per_1000_expert90"] = (
    grid.residual_errors_per_1000 + 0.10*grid.reviews_per_1000)
grid["errors_avoided_per_1000_expert90_recomputed"] = (
    off0.residual_errors_per_1000 - grid.expected_errors_per_1000_expert90)
grid = grid[["coverage_target", "auto_coverage", "reviews_per_1000",
             "residual_errors_per_1000",
             "expected_errors_per_1000_expert90",
             "errors_avoided_per_1000_expert90_recomputed"]]
grid.to_csv(R / "expert90_coverage_breakeven_grid.csv", index=False)

# Paper counts: 102 of 120 Braesco foods have a NOVA 4 majority; the
# seed-42 80%-target workflow reviews 26 foods and catches 12 of 17 disputed.
reviewed = round(float(bra.reviews_per_1000) * 120 / 1000)
base = pd.DataFrame([
    dict(quantity="always_NOVA4_majority_agreement", value=102/120,
         numerator=102, denominator=120),
    dict(quantity="random_ranking_expected_disputed_AUC", value=0.5,
         numerator="", denominator=""),
    dict(quantity="random_review_expected_disputed_capture",
         value=reviewed/120, numerator=reviewed, denominator=120),
    dict(quantity="uncertainty_review_disputed_capture_seed42",
         value=float(bra.disputed_capture_rate), numerator=12, denominator=17),
])
base.to_csv(R / "braesco_majority_random_baselines.csv", index=False)
print(rel.round(1).to_string(index=False))
print(grid.round(4).to_string(index=False))
print(base.to_string(index=False))
