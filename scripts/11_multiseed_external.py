#!/usr/bin/env python3
"""Multi-seed and external-validation experiments. CPU only.
External validation: sodium-corrected pure-external FNDDS, frozen OFF panel-9 models
(refit seed 42 with the accuracy-stage configs read from
accuracy/best_nutrient_configs.json; saved .pkl models are NOT loaded).
Multi-seed: (42/1/2) calibrated headlines, refit per seed.
Calibrators (temperature/vector/Dirichlet) fitted on each seed's grouped
OFF calibration partition only; lambda by 5-fold grouped CV inside cal.
No tuning on FNDDS/Braesco/test."""
import os, json, time, warnings, gc
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, logsumexp
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
    ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
import lightgbm as lgb

BASE = os.environ.get("NOVA_PROJECT_ROOT", ".")
OUT = f"{BASE}/multiseed"; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

# ---------------- data ----------------
df = pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y = df.nova_group.astype(int).values - 1
PANEL9 = json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
ALLNUT = [c for c in df.columns if c.endswith("_100g")]
CFG = json.load(open(f"{BASE}/accuracy/best_nutrient_configs.json"))
log("OFF", df.shape, "panel9", PANEL9, "expanded", len(ALLNUT), "cfg", CFG)

def group_split(groups, seed, frac_test=.15, frac_cal=.15):
    """Family-grouped 70/15/15: shuffle unique groups (seed), fill test
    to 15%, then cal to 15%, rest train. Verified: seed42 sizes
    84037/18009/18012 and cal/test index sets match stored seed42 probas."""
    rng = np.random.default_rng(seed); ug = np.unique(groups); rng.shuffle(ug)
    sizes = pd.Series(groups).value_counts(); n = len(groups)
    test, cal, ct, cc = set(), set(), 0, 0
    for g in ug:
        if ct < n * frac_test: test.add(g); ct += sizes[g]
        elif cc < n * frac_cal: cal.add(g); cc += sizes[g]
        else: break
    te = np.isin(groups, list(test)); ca = np.isin(groups, list(cal)); tr = ~(te | ca)
    return np.where(tr)[0], np.where(ca)[0], np.where(te)[0]

def nut_matrix(frame, panel):
    """log1p nutrients + log ratio features + log Atwater residual."""
    X = frame[panel].astype(float).values.copy()
    X = np.where(np.isfinite(X), X, np.nan)
    feats = [np.log1p(np.clip(X, 0, None))]
    d = {c: frame[c].astype(float).values for c in panel}
    pairs = [("sugars_100g","carbohydrates_100g"), ("saturated-fat_100g","fat_100g"),
             ("fiber_100g","carbohydrates_100g"), ("proteins_100g","energy-kcal_100g"),
             ("fat_100g","energy-kcal_100g"), ("sugars_100g","energy-kcal_100g"),
             ("salt_100g","energy-kcal_100g")]
    extra = []
    for a, b in pairs:
        if a in d and b in d:
            extra.append(np.log1p(np.clip(d[a],0,None) / (np.clip(d[b],0,None) + 1.0)))
    if "energy-kcal_100g" in d:
        macro = (4*np.clip(d.get("proteins_100g",0),0,None)
                 + 4*np.clip(d.get("carbohydrates_100g",0),0,None)
                 + 9*np.clip(d.get("fat_100g",0),0,None))
        extra.append(np.log1p(np.abs(d["energy-kcal_100g"] - macro)))
    if extra: feats.append(np.column_stack(extra))
    return np.hstack(feats)

X9 = nut_matrix(df, PANEL9); Xexp = nut_matrix(df, ALLNUT)
log("X9", X9.shape, "Xexp", Xexp.shape)

# FNDDS: 99 log-nutrients; invert exp(), floor -20 -> 0. Values are g/100g
# (see unit audit). Corrected: sodium as-is (g), salt = 2.5*sodium.
# Old (stale) pipeline divided sodium by 1000. Energy = Atwater 4/4/9/2.
f = pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv", low_memory=False)
lab = f[f.novaclass.isin([1,2,3,4])].copy().reset_index(drop=True)
fy = lab.novaclass.astype(int).values - 1
def inv(col):
    v = lab[col].astype(float).values
    return np.where(v <= -19.9, 0.0, np.exp(v))
def fndds_frame(corrected=True):
    prot, carb, fat = inv("Protein"), inv("Carbohydrate"), inv("Total Fat")
    sug, fib, sat = inv("Sugars, total"), inv("Fiber, total dietary"), inv("Fatty acids, total saturated")
    sod_g = inv("Sodium")
    sod = sod_g if corrected else sod_g / 1000.0
    energy = 4*prot + 4*carb + 9*fat + 2*fib
    return pd.DataFrame({"energy-kcal_100g":energy, "proteins_100g":prot,
        "carbohydrates_100g":carb, "sugars_100g":sug, "fat_100g":fat,
        "saturated-fat_100g":sat, "fiber_100g":fib,
        "salt_100g":sod*2.5, "sodium_100g":sod})
FND = fndds_frame(True); FND_CHECK = fndds_frame(False)
FX9 = nut_matrix(FND, PANEL9); FX9_CHECK = nut_matrix(FND_CHECK, PANEL9)
nut99 = list(f.columns[:99])
fndds_groups = pd.factorize(pd.Series(list(map(tuple, np.round(lab[nut99].astype(float).values, 6)))))[0]
log("FNDDS", len(lab), np.bincount(fy), "profile clusters", len(np.unique(fndds_groups)))

# Braesco marketed
mk = pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
votes = mk[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
vp = votes / votes.sum(1, keepdims=True); maj = vp.argmax(1)
ent = -(vp * np.log(np.clip(vp, 1e-12, 1))).sum(1)
disputed = (vp.max(1) < 0.6).astype(int)
assert len(mk) == 120 and (mk.most_common.values - 1 == maj).all()
log("Braesco", len(mk), "maj counts", np.bincount(maj, minlength=4), "disputed", disputed.sum())

# ---------------- metrics / calibration ----------------
def ece_max(yy, p, bins=10):
    conf = p.max(1); corr = (p.argmax(1) == yy).astype(float); e = 0.0
    for b in range(bins):
        m = (conf >= b/bins) & (conf < (b+1)/bins if b < bins-1 else conf <= 1)
        if m.sum(): e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(e)
def ece_ovr(yy, p, k, bins=10):
    x = p[:, k]; t = (yy == k).astype(float); e = 0.0
    for b in range(bins):
        m = (x >= b/bins) & (x < (b+1)/bins if b < bins-1 else x <= 1)
        if m.sum(): e += m.mean() * abs(x[m].mean() - t[m].mean())
    return float(e)
def metrics(yy, p):
    pred = p.argmax(1)
    return dict(n=len(yy), accuracy=float((pred == yy).mean()),
        macro_f1=float(f1_score(yy, pred, average="macro", zero_division=0)),
        ece_maxprob=ece_max(yy, p),
        brier_multiclass=float(np.mean(np.sum((p - np.eye(4)[yy])**2, 1))),
        logloss=float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)))))
def perclass(yy, p):
    pred = p.argmax(1); cm = confusion_matrix(yy, pred, labels=[0,1,2,3]).astype(float)
    rows = []
    for k in range(4):
        tp = cm[k,k]; prec = tp/cm[:,k].sum() if cm[:,k].sum() else 0.0
        rec = tp/cm[k].sum() if cm[k].sum() else 0.0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
        rows.append(dict(class_nova=k+1, support=int(cm[k].sum()), prevalence=float(cm[k].sum()/len(yy)),
            mean_pred_prob=float(p[:,k].mean()), precision=float(prec), recall=float(rec), f1=float(f1),
            ece_ovr=ece_ovr(yy,p,k) if cm[k].sum() else np.nan,
            brier_ovr=float(np.mean((p[:,k]-(yy==k))**2)),
            support_flag="ok" if cm[k].sum()>=100 else ("low" if cm[k].sum()>0 else "none_no_claim")))
    return rows

def apply_temp(p, T): return softmax(np.log(np.clip(p,1e-12,1))/T, axis=1)
def fit_temp(p, yy):
    lg = np.log(np.clip(p,1e-12,1))
    def nll(lt):
        z = lg/np.exp(lt); return float(np.mean(logsumexp(z,axis=1) - z[np.arange(len(yy)),yy]))
    return float(np.exp(minimize_scalar(nll, bounds=(-2,2), method="bounded").x))
def fit_affine(p, yy, lam, kind):
    X = np.log(np.clip(p,1e-12,1)); n = len(yy)
    if kind == "vector":
        unpack = lambda th: (np.diag(th[:4]), th[4:])
        th0 = np.concatenate([np.ones(4), np.zeros(4)])
    else:
        unpack = lambda th: (th[:16].reshape(4,4), th[16:])
        th0 = np.concatenate([np.eye(4).ravel(), np.zeros(4)])
    def fg(th):
        W, b = unpack(th); Z = X @ W.T + b
        nll = np.mean(logsumexp(Z,axis=1) - Z[np.arange(n),yy])
        pen = lam*(np.sum((W-np.eye(4))**2) + np.sum(b**2))
        P = softmax(Z,axis=1); P[np.arange(n),yy] -= 1; P /= n
        gW = P.T @ X + 2*lam*(W-np.eye(4)); gb = P.sum(0) + 2*lam*b
        g = np.concatenate([np.diag(gW), gb]) if kind=="vector" else np.concatenate([gW.ravel(), gb])
        return nll+pen, g
    r = minimize(fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    W, b = unpack(r.x); return W, b
def apply_affine(p, W, b): return softmax(np.log(np.clip(p,1e-12,1)) @ W.T + b, axis=1)

LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
def make_calibrators(pcal, ycal, cal_groups):
    """Returns dict method->fn, params dict. Lambda by 5-fold grouped CV in cal only."""
    T = fit_temp(pcal, ycal)
    cands = {"raw": (lambda p: p), "temperature": (lambda p, T=T: apply_temp(p, T))}
    params = {"temperature": {"T": T}}
    gkf = list(GroupKFold(5).split(np.zeros(len(ycal)), ycal, cal_groups))
    for kind in ["vector", "dirichlet"]:
        scores = {}
        for lam in LAMS:
            ll = []
            for itr, iva in gkf:
                W, b = fit_affine(pcal[itr], ycal[itr], lam, kind)
                pv = apply_affine(pcal[iva], W, b)
                ll.append(-np.mean(np.log(np.clip(pv[np.arange(len(iva)),ycal[iva]],1e-12,1))))
            scores[lam] = float(np.mean(ll))
        lam_best = min(scores, key=scores.get)
        W, b = fit_affine(pcal, ycal, lam_best, kind)
        cands[kind] = (lambda p, W=W, b=b: apply_affine(p, W, b))
        params[kind] = {"lam": lam_best, "inner_cv_logloss": {str(k): v for k,v in scores.items()},
                        "W": W.tolist(), "b": b.tolist()}
    return cands, params

# ---------------- unit audit ----------------
PLAUSIBLE = {"energy-kcal_100g":(0,900), "proteins_100g":(0,100), "carbohydrates_100g":(0,100),
  "sugars_100g":(0,100), "fat_100g":(0,100), "saturated-fat_100g":(0,100), "fiber_100g":(0,100),
  "salt_100g":(0,100), "sodium_100g":(0,39.4)}
audit_rows = []
for c in PANEL9:
    off = df[c].astype(float).values; off = off[np.isfinite(off)]
    for label, frame in [("FNDDS_corrected_g", FND), ("FNDDS_sodium_div1000_check", FND_CHECK)]:
        v = frame[c].astype(float).values
        lo, hi = PLAUSIBLE[c]
        audit_rows.append(dict(nutrient=c, fndds_variant=label,
            off_n=len(off), off_median=float(np.median(off)), off_q05=float(np.quantile(off,.05)),
            off_q25=float(np.quantile(off,.25)), off_q75=float(np.quantile(off,.75)),
            off_q95=float(np.quantile(off,.95)), off_p99=float(np.quantile(off,.99)), off_max=float(off.max()),
            fndds_median=float(np.median(v)), fndds_q05=float(np.quantile(v,.05)),
            fndds_q25=float(np.quantile(v,.25)), fndds_q75=float(np.quantile(v,.75)),
            fndds_q95=float(np.quantile(v,.95)), fndds_p99=float(np.quantile(v,.99)), fndds_max=float(v.max()),
            median_ratio_fndds_over_off=float(np.median(v)/np.median(off)) if np.median(off) else np.nan,
            log10_median_ratio=float(np.log10(np.median(v)/np.median(off))) if np.median(off)>0 and np.median(v)>0 else np.nan,
            plausible_lo=lo, plausible_hi=hi,
            off_frac_outside_plausible=float(np.mean((off<lo)|(off>hi))),
            fndds_frac_outside_plausible=float(np.mean((v<lo)|(v>hi))),
            off_frac_zero=float(np.mean(off==0)), fndds_frac_zero=float(np.mean(v==0))))
pd.DataFrame(audit_rows).to_csv(f"{OUT}/unit_audit_panel9.csv", index=False)
# internal consistency checks
checks = {}
checks["off_salt_over_2p5sodium_median"] = float(np.median(
    df["salt_100g"].values[np.isfinite(df["salt_100g"].values) & (df["sodium_100g"].values>0)]
    / (2.5*df["sodium_100g"].values[np.isfinite(df["salt_100g"].values) & (df["sodium_100g"].values>0)])))
for nm, fr in [("OFF", df), ("FNDDS_corrected", FND)]:
    checks[f"{nm}_frac_sugars_le_carbs_plus0.5"] = float(np.mean(fr["sugars_100g"].values <= fr["carbohydrates_100g"].values + 0.5))
    checks[f"{nm}_frac_satfat_le_fat_plus0.5"] = float(np.mean(fr["saturated-fat_100g"].values <= fr["fat_100g"].values + 0.5))
    macro = fr["proteins_100g"].values + fr["carbohydrates_100g"].values + fr["fat_100g"].values + fr["fiber_100g"].values
    checks[f"{nm}_frac_macro_plus_fiber_le_105"] = float(np.mean(macro <= 105))
    checks[f"{nm}_energy_median"] = float(np.nanmedian(fr["energy-kcal_100g"].values))
for col in ["Sodium","Potassium","Calcium","Iron","Magnesium","Zinc","Cholesterol","Water"]:
    checks[f"FNDDS_inv_{col}_median_g_per100g"] = float(np.median(inv(col)))
    checks[f"FNDDS_inv_{col}_q95"] = float(np.quantile(inv(col), .95))
json.dump(checks, open(f"{OUT}/unit_audit_checks.json","w"), indent=1)
log("unit audit checks", checks)

# ---------------- model factories (configs from accuracy stage) ----------------
def make_nut(family, seed):
    cfg = CFG[family]; cw = cfg.get("class_weight", "balanced")
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=seed, class_weight=cw,
            max_iter=cfg["max_iter"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
            min_samples_leaf=cfg.get("msl",20), l2_regularization=cfg.get("l2",0.0))
    if family == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=cfg["n"], max_depth=cfg.get("depth"),
                min_samples_leaf=cfg["msl"], max_features=cfg.get("mf","sqrt"),
                class_weight="balanced_subsample" if cw=="balanced" else None,
                n_jobs=4, random_state=seed))
    if family == "et":
        return make_pipeline(SimpleImputer(strategy="median"),
            ExtraTreesClassifier(n_estimators=cfg["n"], max_depth=cfg.get("depth"),
                min_samples_leaf=cfg["msl"], max_features=cfg.get("mf","sqrt"),
                class_weight=cw, n_jobs=4, random_state=seed))
    if family == "lgbm":
        return lgb.LGBMClassifier(n_estimators=cfg["n"], learning_rate=cfg["lr"],
            num_leaves=cfg["leaves"], min_child_samples=cfg.get("msl",20),
            subsample=cfg.get("sub",0.9), colsample_bytree=cfg.get("col",0.9),
            class_weight=cw, n_jobs=4, random_state=seed, verbose=-1)
    raise ValueError(family)
def proba_of(m, X):
    p = m.predict_proba(X)
    cls = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
    if list(cls) == [0,1,2,3]: return p
    full = np.zeros((len(X),4)); full[:, cls] = p; return full
def make_ing():
    vec = FeatureUnion([
        ("w", TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=5, max_features=50000, sublinear_tf=True)),
        ("c", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3,5), min_df=5, max_features=50000, sublinear_tf=True))])
    return make_pipeline(vec, LogisticRegression(max_iter=1000, C=10.0, class_weight="balanced"))

texts = df.ingredients_text.fillna("").values
bra_texts = mk.ingredients.fillna("").values

# ---------------- selective / RAPS helpers ----------------
def selective_rows(model, dataset, yy, p, cal_p):
    rows = []; pred = p.argmax(1)
    for cov_t in [1.0, 0.95, 0.90, 0.80, 0.70]:
        thr = 0.0 if cov_t == 1.0 else float(np.quantile(cal_p.max(1), 1-cov_t))
        keep = p.max(1) >= thr
        rows.append(dict(model=model, dataset=dataset, coverage_target=cov_t, threshold_maxprob=thr,
            n=int(len(yy)), retained_n=int(keep.sum()), retained_coverage=float(keep.mean()),
            selective_accuracy=float((pred[keep]==yy[keep]).mean()) if keep.sum() else np.nan,
            selective_macro_f1=float(f1_score(yy[keep], pred[keep], average="macro", zero_division=0)) if keep.sum() else np.nan,
            residual_error_rate=float((pred[keep]!=yy[keep]).mean()) if keep.sum() else np.nan,
            error_capture_rate=float(((pred!=yy)&~keep).sum()/max((pred!=yy).sum(),1))))
    return rows

def raps_scores(p, yy, u, lam=0.01):
    order = np.argsort(-p, axis=1); sp = np.take_along_axis(p, order, axis=1)
    pos = np.argsort(order, axis=1)[np.arange(len(yy)), yy]
    cum_before = np.cumsum(sp, axis=1) - sp
    return cum_before[np.arange(len(yy)),pos] + u*sp[np.arange(len(yy)),pos] + lam*np.maximum(pos,0)
def raps_sets(p, qhat, u, lam=0.01):
    order = np.argsort(-p, axis=1); sp = np.take_along_axis(p, order, axis=1)
    cum_before = np.cumsum(sp, axis=1) - sp
    score_ranked = cum_before + u[:,None]*sp + lam*np.arange(4)[None,:]
    incl = score_ranked <= qhat if np.isscalar(qhat) else score_ranked <= np.asarray(qhat)[order]
    sets = np.zeros_like(incl); np.put_along_axis(sets, order, incl, axis=1); return sets
def qhat_of(s, alpha):
    n = len(s); return float(np.quantile(s, min(1.0, np.ceil((n+1)*(1-alpha))/n), method="higher"))
def raps_rows(model, method, dataset, yy, p, pcal, ycal):
    rows = []
    for alpha in [0.10, 0.05]:
        for mondrian in [False, True]:
            agg = []; agg_class = {k: [] for k in range(4)}
            for rep in range(20):
                r = np.random.default_rng(1000+rep)
                s = raps_scores(pcal, ycal, r.random(len(ycal)))
                q = np.array([qhat_of(s[ycal==k], alpha) for k in range(4)]) if mondrian else qhat_of(s, alpha)
                sets = raps_sets(p, q, r.random(len(yy)))
                sizes = sets.sum(1); cov = sets[np.arange(len(yy)), yy]
                agg.append((cov.mean(), sizes.mean(), (sizes==1).mean(), (sizes==0).mean(),
                            float(np.mean(sets[:,2]&sets[:,3]&(sizes==2)))))
                for k in range(4):
                    m = yy == k
                    if m.sum(): agg_class[k].append((cov[m].mean(), sizes[m].mean()))
            a = np.mean(agg, axis=0)
            base = dict(model=model, method=method, dataset=dataset,
                conformal="Mondrian_RAPS" if mondrian else "marginal_RAPS", lam=0.01, alpha=alpha,
                reps=20, scope="overall", class_nova="all", support=len(yy),
                coverage=float(a[0]), mean_set_size=float(a[1]), singleton_rate=float(a[2]),
                empty_rate=float(a[3]), exact_34_set_rate=float(a[4]))
            rows.append(base)
            for k in range(4):
                if agg_class[k]:
                    ca = np.mean(agg_class[k], axis=0)
                    rows.append(dict(model=model, method=method, dataset=dataset, conformal=base["conformal"],
                        lam=0.01, alpha=alpha, reps=20, scope="per_class", class_nova=k+1,
                        support=int((yy==k).sum()), coverage=float(ca[0]), mean_set_size=float(ca[1]),
                        singleton_rate=np.nan, empty_rate=np.nan, exact_34_set_rate=np.nan))
    return rows

# ---------------- bootstrap (exact-profile cluster) ----------------
def macro_f1s_from_cm(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0)-tp; fn = cm.sum(1)-tp
    f1 = np.where(2*tp+fp+fn > 0, 2*tp/np.maximum(2*tp+fp+fn,1e-12), 0)
    return float(f1.mean()), f1
def cluster_boot(yy, p, groups, B=2000, seed=13):
    ug, invg = np.unique(groups, return_inverse=True)
    members = [np.where(invg==i)[0] for i in range(len(ug))]
    pred = p.argmax(1); conf = p.max(1); corr = (pred==yy).astype(float)
    brier_row = np.sum((p-np.eye(4)[yy])**2, 1)
    bin_id = np.minimum((conf*10).astype(int), 9)
    r = np.random.default_rng(seed)
    out = {k: [] for k in ["macro_f1","accuracy","ece_maxprob","brier_multiclass",
                           "f1_nova1","f1_nova2","f1_nova3","f1_nova4"]}
    for _ in range(B):
        sel = r.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in sel])
        cm = np.bincount(yy[idx]*4+pred[idx], minlength=16).reshape(4,4)
        mf, f1s = macro_f1s_from_cm(cm)
        out["macro_f1"].append(mf); out["accuracy"].append(float(corr[idx].mean()))
        out["brier_multiclass"].append(float(brier_row[idx].mean()))
        for k in range(4): out[f"f1_nova{k+1}"].append(float(f1s[k]))
        cnt = np.bincount(bin_id[idx], minlength=10).astype(float)
        csum = np.bincount(bin_id[idx], weights=conf[idx], minlength=10)
        asum = np.bincount(bin_id[idx], weights=corr[idx], minlength=10)
        nz = cnt > 0
        out["ece_maxprob"].append(float(np.sum(cnt[nz]/len(idx) * np.abs(csum[nz]/cnt[nz] - asum[nz]/cnt[nz]))))
    return out

# ================================================================
# TASK 1 + TASK 2 combined fits. Store raw probas per (model,seed).
# ================================================================
all_params = {}
fndds_overall, fndds_perclass, fndds_sel, fndds_raps, fndds_boot = [], [], [], [], []
err_rows, conf_rows, cat_rows, ex_rows = [], [], [], []
ms_rows = []          # multi-seed per-seed rows
anchors = []

# stored seed42 anchors (temperature-scaled probas, data only)
store = np.load(f"{BASE}/accuracy/seed42_probas.npz")
anchors.append(dict(anchor="stored_seed42_nutrient_lgbm_exp19_OFF_test_macro_temp",
    value=metrics(store["y_test"], store["nut_best_test"])["macro_f1"], expected=0.8070))
anchors.append(dict(anchor="stored_seed42_ingredient_OFF_test_macro_temp",
    value=metrics(store["y_test"], store["ing_best_test"])["macro_f1"], expected=0.8998))
z9 = np.load(f"{BASE}/accuracy/proba_nut_lgbm_panel9_42.npz")
anchors.append(dict(anchor="stored_seed42_lgbm_panel9_OFF_test_macro_temp",
    value=metrics(store["y_test"], z9["pte"])["macro_f1"], expected=0.7805))
bra_store = np.load(f"{BASE}/accuracy/braesco_probas.npz")
anchors.append(dict(anchor="stored_braesco_ingredient_rho_temp",
    value=float(spearmanr(1-bra_store["p_ing"].max(1), ent).statistic), expected=0.8509))

def evaluate_and_record(model_name, seed, pcal_raw, pte_raw, ycal, yte, cal_groups,
                        extra_sets, record_multiseed=True):
    """extra_sets: list of (dataset_label, yy, p_raw, kind) kind in
    {'fndds','braesco','off'}; OFF test always recorded."""
    cands, params = make_calibrators(pcal_raw, ycal, cal_groups)
    all_params[f"{model_name}:seed{seed}"] = params
    log(model_name, seed, "T", round(params["temperature"]["T"],4),
        "lam vec/dir", params["vector"]["lam"], params["dirichlet"]["lam"])
    sets = [("OFF_test", yte, pte_raw, "off")] + extra_sets
    out = {}
    for ds, yy, praw, kind in sets:
        for meth, fn in cands.items():
            p = fn(praw); m = metrics(yy, p)
            row = dict(model=model_name, seed=seed, dataset=ds, method=meth, **m)
            if kind == "braesco":
                u = 1 - p.max(1)
                row.update(rho_unc_entropy=float(spearmanr(u, ent).statistic),
                    auc_disputed=float(roc_auc_score(disputed, u)),
                    majority_agreement=float((p.argmax(1)==maj).mean()),
                    brier_vs_votes=float(np.mean(np.sum((p-vp)**2,1))))
            if record_multiseed: ms_rows.append(row)
            out[(ds, meth)] = p
    return cands, out

# ---- Panel-9 families, seed 42 (LightGBM also feeds the multi-seed analysis) ----
tr42, ca42, te42 = group_split(df.family_id.values, 42)
assert (len(tr42), len(ca42), len(te42)) == (84037, 18009, 18012)
for fam in ["lgbm", "hgb", "rf", "et"]:
    mname = f"nutrient_{fam}_panel9"
    mdl = make_nut(fam, 42); mdl.fit(X9[tr42], y[tr42])
    pcal = proba_of(mdl, X9[ca42]); pte = proba_of(mdl, X9[te42])
    pfnd = proba_of(mdl, FX9); pfnd_old = proba_of(mdl, FX9_CHECK)
    del mdl; gc.collect()
    np.savez(f"{OUT}/probas_{mname}_seed42.npz", pcal_raw=pcal, ptest_raw=pte,
             pfndds_raw=pfnd, pfndds_old_raw=pfnd_old)
    cands, out = evaluate_and_record(mname, 42, pcal, pte, y[ca42], y[te42],
        df.family_id.values[ca42],
        [("FNDDS_external_corrected", fy, pfnd, "fndds")],
        record_multiseed=(fam == "lgbm"))
    # old-scaling anchor (temperature)
    mold = metrics(fy, cands["temperature"](pfnd_old))
    anchors.append(dict(anchor=f"refit_{fam}_panel9_FNDDS_OLD_scaling_acc_temp",
        value=mold["accuracy"], expected={"lgbm":0.7304,"hgb":0.7661,"rf":0.7129,"et":0.7368}[fam]))
    anchors.append(dict(anchor=f"refit_{fam}_panel9_FNDDS_OLD_scaling_macro_temp",
        value=mold["macro_f1"], expected={"lgbm":0.6082,"hgb":0.6030,"rf":0.5714,"et":0.5893}[fam]))
    mnew = metrics(fy, cands["temperature"](pfnd))
    anchors.append(dict(anchor=f"refit_{fam}_panel9_FNDDS_CORRECTED_macro_temp_vs_t3c",
        value=mnew["macro_f1"], expected={"lgbm":0.6739,"hgb":0.6884,"rf":0.6920,"et":0.6994}[fam]))
    # Task-1 tables
    for meth, fn in cands.items():
        p = fn(pfnd)
        fndds_overall.append(dict(model=mname, method=meth, **metrics(fy, p)))
        for r in perclass(fy, p):
            fndds_perclass.append(dict(model=mname, method=meth, **r))
        fndds_sel += [dict(method=meth, **r) for r in
                      selective_rows(mname, "FNDDS_external_corrected", fy, p, fn(pcal))]
    for meth in ["temperature", "vector"]:
        p = cands[meth](pfnd); pcal_m = cands[meth](pcal)
        fndds_raps += raps_rows(mname, meth, "FNDDS_external_corrected", fy, p, pcal_m, y[ca42])
        if fam == "lgbm":
            fndds_raps += raps_rows(mname, meth, "OFF_test_indistribution", y[te42],
                                    cands[meth](pte), pcal_m, y[ca42])
        boot = cluster_boot(fy, p, fndds_groups, B=2000, seed=13)
        pt = metrics(fy, p); _, f1s = macro_f1s_from_cm(
            np.bincount(fy*4+p.argmax(1), minlength=16).reshape(4,4))
        points = dict(macro_f1=pt["macro_f1"], accuracy=pt["accuracy"],
                      ece_maxprob=pt["ece_maxprob"], brier_multiclass=pt["brier_multiclass"],
                      **{f"f1_nova{k+1}": float(f1s[k]) for k in range(4)})
        for metric, vals in boot.items():
            v = np.array(vals)
            fndds_boot.append(dict(model=mname, method=meth, metric=metric, point=points[metric],
                ci95_lo=float(np.quantile(v,.025)), ci95_hi=float(np.quantile(v,.975)),
                boot_sd=float(v.std(ddof=1)), B=len(v),
                bootstrap="exact-profile cluster (99-nutrient profile), FNDDS-conditional"))
    # error analysis (vector primary; temperature for LGBM too)
    for meth in (["vector", "temperature"] if fam == "lgbm" else ["vector"]):
        p = cands[meth](pfnd); pred = p.argmax(1)
        cm = confusion_matrix(fy, pred, labels=[0,1,2,3])
        total_err = int((pred != fy).sum())
        for i in range(4):
            for j in range(4):
                conf_rows.append(dict(model=mname, method=meth, true_nova=i+1, pred_nova=j+1,
                    n=int(cm[i,j]), row_share=float(cm[i,j]/cm[i].sum()) if cm[i].sum() else np.nan,
                    share_of_all_errors=float(cm[i,j]/total_err) if i!=j and total_err else 0.0))
        e34 = int(cm[2,3]+cm[3,2]); e2 = int(cm[1].sum()-cm[1,1]+cm[:,1].sum()-cm[1,1])
        err_rows.append(dict(model=mname, method=meth, n=len(fy), errors=total_err,
            error_rate=total_err/len(fy), nova34_cross_errors=e34,
            nova34_share_of_errors=e34/total_err, true3_pred4=int(cm[2,3]), true4_pred3=int(cm[3,2]),
            nova2_support=int(cm[1].sum()),
            nova2_recall=float(cm[1,1]/cm[1].sum()), nova2_precision=float(cm[1,1]/cm[:,1].sum()),
            nova2_involved_errors=e2, nova2_share_of_errors=e2/total_err))
        if fam == "lgbm":
            d = pd.DataFrame(dict(cat=lab.catname.fillna("missing").values, yy=fy, pred=pred, conf=p.max(1)))
            g = d.groupby("cat").apply(lambda x: pd.Series(dict(n=len(x),
                error_rate=(x.yy!=x.pred).mean(), mean_conf=x.conf.mean(),
                nova4_share=(x.yy==3).mean())), include_groups=False).reset_index()
            g = g[g.n>=50].sort_values("error_rate", ascending=False)
            g.insert(0, "model", mname); g.insert(1, "method", meth); cat_rows.append(g)
            conf = p.max(1)
            for i, j in [(2,3),(3,2),(0,3),(3,0),(0,2),(2,0),(1,3),(3,1)]:
                idx = np.where((fy==i)&(pred==j))[0]
                for t in idx[np.argsort(-conf[idx])[:5]]:
                    ex_rows.append(dict(model=mname, method=meth, true_nova=i+1, pred_nova=j+1,
                        confidence=float(conf[t]), p_true=float(p[t,i]),
                        food=str(lab.Main_food_description.values[t])[:160],
                        category=str(lab.catname.values[t])[:120]))
    log("task1 done", fam, "corrected temp acc/macro",
        round(mnew["accuracy"],4), round(mnew["macro_f1"],4))

pd.DataFrame(fndds_overall).to_csv(f"{OUT}/fndds_corrected_overall.csv", index=False)
pd.DataFrame(fndds_perclass).to_csv(f"{OUT}/fndds_corrected_perclass.csv", index=False)
pd.DataFrame(fndds_sel).to_csv(f"{OUT}/fndds_selective_frozen.csv", index=False)
pd.DataFrame(fndds_raps).to_csv(f"{OUT}/fndds_raps_mondrian.csv", index=False)
pd.DataFrame(fndds_boot).to_csv(f"{OUT}/fndds_bootstrap_cis.csv", index=False)
pd.DataFrame(err_rows).to_csv(f"{OUT}/fndds_error_summary.csv", index=False)
pd.DataFrame(conf_rows).to_csv(f"{OUT}/fndds_confusion_long.csv", index=False)
pd.concat(cat_rows).to_csv(f"{OUT}/fndds_error_by_category.csv", index=False)
pd.DataFrame(ex_rows).to_csv(f"{OUT}/fndds_error_examples_highest_confidence.csv", index=False)

# ---- Multi-seed: finalists ----
for seed in [42, 1, 2]:
    tr, ca, te = group_split(df.family_id.values, seed)
    log("seed", seed, "split", len(tr), len(ca), len(te))
    # LGBM expanded19
    mdl = make_nut("lgbm", seed); mdl.fit(Xexp[tr], y[tr])
    pcal, pte = proba_of(mdl, Xexp[ca]), proba_of(mdl, Xexp[te]); del mdl; gc.collect()
    np.savez(f"{OUT}/probas_nutrient_lgbm_expanded19_seed{seed}.npz", pcal_raw=pcal, ptest_raw=pte)
    evaluate_and_record("nutrient_lgbm_expanded19", seed, pcal, pte, y[ca], y[te],
                        df.family_id.values[ca], [])
    # LGBM panel9 (seed42 already recorded above)
    if seed != 42:
        mdl = make_nut("lgbm", seed); mdl.fit(X9[tr], y[tr])
        pcal, pte = proba_of(mdl, X9[ca]), proba_of(mdl, X9[te])
        pfnd = proba_of(mdl, FX9); del mdl; gc.collect()
        np.savez(f"{OUT}/probas_nutrient_lgbm_panel9_seed{seed}.npz",
                 pcal_raw=pcal, ptest_raw=pte, pfndds_raw=pfnd)
        evaluate_and_record("nutrient_lgbm_panel9", seed, pcal, pte, y[ca], y[te],
                            df.family_id.values[ca],
                            [("FNDDS_external_corrected", fy, pfnd, "fndds")])
    # ingredient word+char TF-IDF LR C10
    pipe = make_ing(); pipe.fit(texts[tr], y[tr])
    pcal = pipe.predict_proba(texts[ca]); pte = pipe.predict_proba(texts[te])
    pbra = pipe.predict_proba(bra_texts); del pipe; gc.collect()
    np.savez(f"{OUT}/probas_ingredient_word_char_C10_seed{seed}.npz",
             pcal_raw=pcal, ptest_raw=pte, pbraesco_raw=pbra)
    evaluate_and_record("ingredient_word_char_C10", seed, pcal, pte, y[ca], y[te],
                        df.family_id.values[ca],
                        [("Braesco_marketed_120", maj, pbra, "braesco")])
    log("seed done", seed)

ms = pd.DataFrame(ms_rows)
ms.to_csv(f"{OUT}/multiseed_per_seed.csv", index=False)
# mean +- SD (sample SD, ddof=1) across seeds 42/1/2
metric_cols = ["accuracy","macro_f1","ece_maxprob","brier_multiclass","logloss",
               "rho_unc_entropy","auc_disputed","majority_agreement","brier_vs_votes"]
summ = []
for (model, ds, meth), g in ms.groupby(["model","dataset","method"]):
    r = dict(model=model, dataset=ds, method=meth, n_seeds=len(g),
             seeds=",".join(map(str, sorted(g.seed))))
    for c in metric_cols:
        if c in g and g[c].notna().any():
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1)) if len(g) > 1 else np.nan
            r[f"{c}_values"] = ";".join(f"{int(s)}:{v:.4f}" for s, v in zip(g.seed, g[c]))
    summ.append(r)
pd.DataFrame(summ).to_csv(f"{OUT}/multiseed_summary.csv", index=False)

# anchors: refit seed42 uncalibrated/temp vs stored
for model, ds, expected_macro in [
        ("nutrient_lgbm_expanded19","OFF_test",0.8070),
        ("ingredient_word_char_C10","OFF_test",0.8998),
        ("nutrient_lgbm_panel9","OFF_test",0.7805)]:
    r = ms[(ms.model==model)&(ms.dataset==ds)&(ms.seed==42)&(ms.method=="temperature")].iloc[0]
    anchors.append(dict(anchor=f"refit_seed42_{model}_OFF_macro_temp", value=float(r.macro_f1),
                        expected=expected_macro))
    r2 = ms[(ms.model==model)&(ms.dataset==ds)&(ms.seed==42)&(ms.method=="raw")].iloc[0]
    anchors.append(dict(anchor=f"refit_seed42_{model}_OFF_macro_raw", value=float(r2.macro_f1),
                        expected=expected_macro))
r = ms[(ms.model=="ingredient_word_char_C10")&(ms.dataset=="Braesco_marketed_120")
       &(ms.seed==42)&(ms.method=="temperature")].iloc[0]
anchors.append(dict(anchor="refit_seed42_ingredient_Braesco_rho_temp", value=float(r.rho_unc_entropy),
                    expected=0.8509))
anc = pd.DataFrame(anchors); anc["abs_diff"] = (anc.value - anc.expected).abs()
anc.to_csv(f"{OUT}/verification_anchors.csv", index=False)
json.dump(all_params, open(f"{OUT}/calibration_params_final.json","w"), indent=1)
log("ALL DONE\n", anc.to_string())
print(ms.to_string())
