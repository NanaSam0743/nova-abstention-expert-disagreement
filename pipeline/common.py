"""Shared utilities: grouped splits, calibration, metrics, soft-label stats.
No tuning on test, FNDDS or Braesco data anywhere in this package."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import f1_score, roc_auc_score

SEEDS = [42, 1, 2]
PANEL9 = ["energy-kcal_100g", "proteins_100g", "carbohydrates_100g",
          "sugars_100g", "fat_100g", "saturated-fat_100g", "fiber_100g",
          "salt_100g", "sodium_100g"]

def group_split(groups, seed, frac_test=0.15, frac_cal=0.15):
    """Family-grouped 70/15/15 split. Unique groups are shuffled with the
    seed; test groups fill to 15% of rows, calibration groups to the next
    15%, remainder is training. Seed 42 on the analytic sample gives
    84,037 train / 18,009 calibration / 18,012 test."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); rng.shuffle(ug)
    sizes = pd.Series(groups).value_counts(); n = len(groups)
    test, cal, ct, cc = set(), set(), 0, 0
    for g in ug:
        if ct < n * frac_test:
            test.add(g); ct += sizes[g]
        elif cc < n * frac_cal:
            cal.add(g); cc += sizes[g]
        else:
            break
    te = np.isin(groups, list(test)); ca = np.isin(groups, list(cal))
    tr = ~(te | ca)
    return np.where(tr)[0], np.where(ca)[0], np.where(te)[0]

def nut_matrix(frame, panel):
    """log1p nutrients plus log ratio features and log Atwater residual."""
    X = frame[panel].astype(float).values.copy()
    X = np.where(np.isfinite(X), X, np.nan)
    feats = [np.log1p(np.clip(X, 0, None))]
    d = {c: frame[c].astype(float).values for c in panel}
    pairs = [("sugars_100g", "carbohydrates_100g"),
             ("saturated-fat_100g", "fat_100g"),
             ("fiber_100g", "carbohydrates_100g"),
             ("proteins_100g", "energy-kcal_100g"),
             ("fat_100g", "energy-kcal_100g"),
             ("sugars_100g", "energy-kcal_100g"),
             ("salt_100g", "energy-kcal_100g")]
    extra = []
    for a, b in pairs:
        if a in d and b in d:
            extra.append(np.log1p(np.clip(d[a], 0, None) /
                                   (np.clip(d[b], 0, None) + 1.0)))
    if "energy-kcal_100g" in d:
        macro = (4 * np.clip(d.get("proteins_100g", 0), 0, None) +
                 4 * np.clip(d.get("carbohydrates_100g", 0), 0, None) +
                 9 * np.clip(d.get("fat_100g", 0), 0, None))
        extra.append(np.log1p(np.abs(d["energy-kcal_100g"] - macro)))
    if extra:
        feats.append(np.column_stack(extra))
    return np.hstack(feats)

# ---- calibration: fit on calibration partition only, then freeze ----
def apply_temperature(p, T):
    return softmax(np.log(np.clip(p, 1e-12, 1)) / T, axis=1)

def fit_temperature(p, y):
    logp = np.log(np.clip(p, 1e-12, 1))
    def nll(lt):
        q = softmax(logp / np.exp(lt), axis=1)
        return -np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)))
    res = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
    return float(np.exp(res.x))

def apply_affine(p, W, b):
    return softmax(np.log(np.clip(p, 1e-12, 1)) @ np.asarray(W).T +
                   np.asarray(b), axis=1)

def fit_affine(p, y, lam, kind):
    """Vector scaling (diagonal W) or Dirichlet calibration (full W),
    L2 regularisation toward identity. Lambda is chosen by grouped CV
    inside the calibration partition in the headline runs."""
    logp = np.log(np.clip(p, 1e-12, 1)); K = p.shape[1]
    Y = np.eye(K)[y]
    def unpack(th):
        if kind == "vector":
            W = np.diag(th[:K]); b = th[K:]
        else:
            W = th[:K * K].reshape(K, K); b = th[K * K:]
        return W, b
    def fg(th):
        W, b = unpack(th)
        q = softmax(logp @ W.T + b, axis=1)
        nll = -np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)))
        reg = lam * np.sum((W - np.eye(K)) ** 2) + lam * np.sum(b ** 2)
        G = (q - Y).T @ logp / len(y) + 2 * lam * (W - np.eye(K))
        gb = (q - Y).mean(0) + 2 * lam * b
        grad = np.concatenate([np.diag(G), gb]) if kind == "vector" \
            else np.concatenate([G.ravel(), gb])
        return nll + reg, grad
    th0 = np.concatenate([np.ones(K), np.zeros(K)]) if kind == "vector" \
        else np.concatenate([np.eye(K).ravel(), np.zeros(K)])
    res = minimize(fg, th0, jac=True, method="L-BFGS-B")
    W, b = unpack(res.x)
    return W, b

# ---- metrics ----
def ece_max(y, p, bins=10):
    conf = p.max(1); corr = (p.argmax(1) == y).astype(float); e = 0.0
    for b in range(bins):
        m = (conf >= b / bins) & (conf < (b + 1) / bins if b < bins - 1
                                  else conf <= 1)
        if m.sum():
            e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(e)

def hard_metrics(y, p):
    pred = p.argmax(1)
    return {"accuracy": float(np.mean(pred == y)),
            "macro_f1": float(f1_score(y, pred, average="macro",
                                       zero_division=0)),
            "ece_maxprob": ece_max(y, p),
            "brier_multiclass": float(np.mean(
                np.sum((p - np.eye(p.shape[1])[y]) ** 2, 1))),
            "logloss": float(-np.mean(np.log(np.clip(
                p[np.arange(len(y)), y], 1e-12, 1))))}

def vote_entropy(q):
    return -np.sum(np.where(q > 0, q * np.log(np.clip(q, 1e-12, 1)), 0), 1)

def soft_metrics(p, q):
    """Calibration against an expert vote distribution q (soft labels).
    Distinct from hard-label calibration against database labels."""
    return {"brier_soft": float(np.mean(np.sum((p - q) ** 2, 1))),
            "soft_logloss": float(-np.mean(np.sum(
                q * np.log(np.clip(p, 1e-12, 1)), 1)))}

def disagreement_metrics(p, q):
    unc = 1 - p.max(1); ent = vote_entropy(q)
    disputed = (q.max(1) < 0.60).astype(int)
    return {"spearman_rho": float(spearmanr(unc, ent).statistic),
            "disputed_auc": float(roc_auc_score(disputed, unc)) if len(np.unique(disputed)) > 1 else float("nan"),
            "majority_agreement": float(np.mean(p.argmax(1) == q.argmax(1))),
            **soft_metrics(p, q)}

def bootstrap_ci(values_fn, n, B=10000, seed=20261210):
    """Percentile bootstrap over observational units (foods/products)."""
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = values_fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
