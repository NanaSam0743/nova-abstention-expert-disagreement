#!/usr/bin/env python3
"""Regenerate split identifiers from the analytic sample parquet.
Usage: python make_splits.py ANALYTIC_PARQUET [V2_ASSIGNMENT_NPZ] OUT_CSV
Output columns: code, strict_family_id, v2_family_id (if given),
split_seed42, split_seed1, split_seed2 (train/calibration/test).
Derived from Open Food Facts: ODbL share-alike applies to redistribution.
"""
import sys
import numpy as np
import pandas as pd
from common import group_split, SEEDS

def main():
    analytic = sys.argv[1]
    v2_path = sys.argv[2] if len(sys.argv) > 3 else None
    out = sys.argv[-1]
    df = pd.read_parquet(analytic).reset_index(drop=True)
    res = pd.DataFrame({"code": df.code.values,
                        "strict_family_id": df.family_id.values})
    if v2_path:
        z = np.load(v2_path, allow_pickle=True)
        assert (z["code"] == df.code.values).all()
        res["v2_family_id"] = z["v2_family_id"]
    for seed in SEEDS:
        tr, ca, te = group_split(df.family_id.values, seed)
        lab = np.full(len(df), "train", dtype=object)
        lab[ca] = "calibration"; lab[te] = "test"
        res[f"split_seed{seed}"] = lab
        print(seed, len(tr), len(ca), len(te))
    res.to_csv(out, index=False)
    print("wrote", out, len(res))

if __name__ == "__main__":
    main()
