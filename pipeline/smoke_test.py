#!/usr/bin/env python3
"""Clean-folder smoke rerun of the main pipeline logic on synthetic data.
Exercises preprocessing, family-grouped splitting, training, calibration
(temperature/vector/Dirichlet), abstention, soft-label disagreement
statistics and bootstrap intervals end to end. No external data needed.
This validates code paths and interfaces; it does not reproduce paper
numbers, which need the frozen datasets (see download_data.py)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import (group_split, nut_matrix, PANEL9, fit_temperature,
                    apply_temperature, fit_affine, apply_affine,
                    hard_metrics, disagreement_metrics, bootstrap_ci)

def main():
    rng = np.random.default_rng(42)
    n_fam, per = 600, 5
    n = n_fam * per
    fam = np.repeat(np.arange(n_fam), per)
    y_fam = rng.integers(0, 4, n_fam)
    y = np.repeat(y_fam, per)
    flip = rng.random(n) < 0.05
    y = np.where(flip, rng.integers(0, 4, n), y)
    frame = pd.DataFrame({c: np.exp(rng.normal(y * 0.4, 1.0, n))
                          for c in PANEL9})
    X = nut_matrix(frame, PANEL9)
    tr, ca, te = group_split(fam, 42)
    assert not (set(fam[tr]) & set(fam[te]))
    assert not (set(fam[tr]) & set(fam[ca]))
    print("split sizes train/cal/test:", len(tr), len(ca), len(te))
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X[tr], y[tr])
    p_cal = model.predict_proba(X[ca]); p_te = model.predict_proba(X[te])
    T = fit_temperature(p_cal, y[ca])
    Wv, bv = fit_affine(p_cal, y[ca], lam=1e-3, kind="vector")
    Wd, bd = fit_affine(p_cal, y[ca], lam=1e-3, kind="dirichlet")
    for name, p in [("raw", p_te),
                    ("temperature", apply_temperature(p_te, T)),
                    ("vector", apply_affine(p_te, Wv, bv)),
                    ("dirichlet", apply_affine(p_te, Wd, bd))]:
        m = hard_metrics(y[te], p)
        print(name, {k: round(v, 4) for k, v in m.items()})
        assert np.allclose(p.sum(1), 1, atol=1e-6)
    # abstention at 80% coverage, threshold frozen from calibration
    p_cal_t = apply_temperature(p_cal, T); p_te_t = apply_temperature(p_te, T)
    thr = np.quantile(1 - p_cal_t.max(1), 0.80)
    keep = (1 - p_te_t.max(1)) <= thr
    print("abstention retained share:", round(float(keep.mean()), 3),
          "selective accuracy:",
          round(float(np.mean(p_te_t[keep].argmax(1) == y[te][keep])), 4))
    # soft-label expert disagreement statistics on synthetic votes
    votes = np.zeros((len(te), 4))
    for i, yi in enumerate(y[te]):
        # mix concentrated and split vote distributions so some foods
        # are disputed (majority share below 60%)
        if rng.random() < 0.3:
            probs = np.full(4, 0.15); probs[yi] = 0.55
        else:
            probs = np.full(4, 0.05); probs[yi] = 0.85
        votes[i] = rng.multinomial(159, probs / probs.sum())
    q = votes / votes.sum(1, keepdims=True)
    dm = disagreement_metrics(p_te_t, q)
    print("disagreement metrics:", {k: round(v, 4) for k, v in dm.items()})
    lo, hi = bootstrap_ci(
        lambda idx: disagreement_metrics(p_te_t[idx], q[idx])
        ["spearman_rho"] if len(np.unique(q[idx].max(1) < 0.6)) > 1 else None,
        len(te), B=200)
    print("rho bootstrap CI (smoke B=200):", round(lo, 3), round(hi, 3))
    print("SMOKE TEST PASS")

if __name__ == "__main__":
    main()
