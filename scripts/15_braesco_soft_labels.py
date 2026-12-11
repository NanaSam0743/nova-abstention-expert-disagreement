#!/usr/bin/env python3
"""Braesco soft-label analyses. No retuning on Braesco/FNDDS.
Uses frozen probabilities + frozen calibrator params from multiseed.
Family analyses reuse headline configs at seed 42 under alternative groupings.
"""
import os, json, re, time, collections, unicodedata, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

BASE=os.environ.get("NOVA_PROJECT_ROOT", ".")
OUT=f"{BASE}/appendix_analyses"; os.makedirs(OUT,exist_ok=True)
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)

# ---------- Braesco frozen probabilities ----------
bra=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
votes=bra[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
assert (votes.sum(1)==159).all()
q=votes/159.0
entropy=-np.sum(np.where(q>0,q*np.log(q),0),axis=1)
majority=q.argmax(1); maj_share=q.max(1); disputed=(maj_share<0.60).astype(int)
params=json.load(open(f"{BASE}/multiseed/calibration_params_final.json"))
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def apply_cal(p,seed,method):
    if method=="raw": return p.copy()
    pr=params[f"ingredient_word_char_C10:seed{seed}"][method]
    if method=="temperature":
        return softmax(np.log(np.clip(p,1e-12,1))/pr["T"])
    return softmax(np.log(np.clip(p,1e-12,1))@np.array(pr["W"]).T+np.array(pr["b"]))
seeds=[42,1,2]; methods=["raw","temperature","vector","dirichlet"]
P={}  # (seed,method)->probs
for s in seeds:
    raw=np.load(f"{BASE}/multiseed/probas_ingredient_word_char_C10_seed{s}.npz")["pbraesco_raw"]
    for m in methods: P[(s,m)]=apply_cal(raw,s,m)

def rho_auc(p,idx=None):
    if idx is None: idx=np.arange(len(q))
    u=1-p[idx].max(1)
    r=spearmanr(u,entropy[idx]).statistic
    a=roc_auc_score(disputed[idx],u) if len(np.unique(disputed[idx]))>1 else np.nan
    return r,a
def enrich(p,idx):
    # abstain top 20% uncertain within idx; ratio disputed rate abstained/accepted
    u=1-p[idx].max(1); k=int(round(0.2*len(idx)))
    order=np.argsort(-u); ab=idx[order[:k]]; ac=idx[order[k:]]
    ra=disputed[ab].mean(); rc=disputed[ac].mean()
    return ra/rc if rc>0 else np.nan
def soft_metrics(p,idx=None):
    if idx is None: idx=np.arange(len(q))
    pp=p[idx]; qq=q[idx]
    brier=np.mean(np.sum((pp-qq)**2,1))
    sll=-np.mean(np.sum(qq*np.log(np.clip(pp,1e-12,1)),1))
    return brier,sll

# verify anchors vs multiseed summary
for m in methods:
    rs=[rho_auc(P[(s,m)])[0] for s in seeds]; au=[rho_auc(P[(s,m)])[1] for s in seeds]
    ag=[np.mean(P[(s,m)].argmax(1)==majority) for s in seeds]
    br=[soft_metrics(P[(s,m)])[0] for s in seeds]
    log("anchor",m,"rho",round(np.mean(rs),4),"auc",round(np.mean(au),4),"agree",round(np.mean(ag),4),"brierVotes",round(np.mean(br),4))

# ---------- 1. Leave-one-food-out influence (temperature primary; vector too) ----------
rows=[]
for m in ["temperature","vector"]:
    full_r=np.mean([rho_auc(P[(s,m)])[0] for s in seeds])
    full_a=np.mean([rho_auc(P[(s,m)])[1] for s in seeds])
    for i in range(len(q)):
        idx=np.array([j for j in range(len(q)) if j!=i])
        r=np.mean([rho_auc(P[(s,m)],idx)[0] for s in seeds])
        a=np.mean([rho_auc(P[(s,m)],idx)[1] for s in seeds])
        rows.append(dict(method=m,food_index=i,food=bra.food.iat[i],majority_nova=int(majority[i]+1),
            majority_share=maj_share[i],vote_entropy=entropy[i],disputed=int(disputed[i]),
            mean_uncertainty=float(np.mean([1-P[(s,m)][i].max() for s in seeds])),
            rho_lofo=r,delta_rho=r-full_r,auc_lofo=a,delta_auc=a-full_a,
            full_rho=full_r,full_auc=full_a))
lofo=pd.DataFrame(rows); lofo.to_csv(f"{OUT}/braesco_lofo_influence.csv",index=False)
summ=[]
for m in ["temperature","vector"]:
    d=lofo[lofo.method==m]
    summ.append(dict(method=m,full_rho=d.full_rho.iloc[0],lofo_rho_min=d.rho_lofo.min(),lofo_rho_max=d.rho_lofo.max(),
        max_abs_delta_rho=d.delta_rho.abs().max(),full_auc=d.full_auc.iloc[0],
        lofo_auc_min=d.auc_lofo.min(),lofo_auc_max=d.auc_lofo.max(),max_abs_delta_auc=d.delta_auc.abs().max()))
    top=d.reindex(d.delta_rho.abs().sort_values(ascending=False).index).head(10)
    log(m,"LOFO rho range",round(d.rho_lofo.min(),4),round(d.rho_lofo.max(),4),
        "auc range",round(d.auc_lofo.min(),4),round(d.auc_lofo.max(),4))
    print(top[["food","majority_nova","majority_share","vote_entropy","mean_uncertainty","rho_lofo","delta_rho","auc_lofo","delta_auc"]].to_string(index=False))
pd.DataFrame(summ).to_csv(f"{OUT}/braesco_lofo_summary.csv",index=False)

# ---------- 2. Soft-label calibration vs expert vote distribution ----------
def classwise(p):
    out=[]
    for k in range(4):
        pk=p[:,k]; qk=q[:,k]
        # soft ECE: 10 equal-width bins on predicted prob, compare mean p vs mean vote share
        ece=0.0
        for lo in np.linspace(0,0.9,10):
            m=(pk>=lo)&(pk<lo+0.1 if lo<0.9 else pk<=1)
            if m.sum(): ece+=m.mean()*abs(pk[m].mean()-qk[m].mean())
        out.append(dict(nova=k+1,mean_pred=float(pk.mean()),mean_vote=float(qk.mean()),
            calib_in_large=float(pk.mean()-qk.mean()),
            brier_component=float(np.mean((pk-qk)**2)),soft_ece=float(ece),
            rho_pred_vs_voteshare=float(spearmanr(pk,qk).statistic)))
    return out
soft_rows=[]; cw_rows=[]
for m in methods:
    bs=[]; ls=[]
    for s in seeds:
        b,l=soft_metrics(P[(s,m)]); bs.append(b); ls.append(l)
        for r in classwise(P[(s,m)]): cw_rows.append(dict(method=m,seed=s,**r))
    soft_rows.append(dict(method=m,brier_soft_mean=np.mean(bs),brier_soft_sd=np.std(bs,ddof=1),
        soft_logloss_mean=np.mean(ls),soft_logloss_sd=np.std(ls,ddof=1),
        rho_mean=np.mean([rho_auc(P[(s,m)])[0] for s in seeds]),
        auc_mean=np.mean([rho_auc(P[(s,m)])[1] for s in seeds]),
        agreement_mean=np.mean([np.mean(P[(s,m)].argmax(1)==majority) for s in seeds])))
# baselines (no model): global empirical vote distribution; uniform; majority-class prior one-hot NOVA4;
# empirical majority-class distribution (share of foods by majority class, as constant prediction)
emp=np.tile(q.mean(0),(len(q),1))
majdist=np.zeros(4)
for k in range(4): majdist[k]=np.mean(majority==k)
base_defs={
 "baseline_global_empirical_votes":emp,
 "baseline_uniform":np.full_like(q,0.25),
 "baseline_majority_class_distribution":np.tile(majdist,(len(q),1)),
 "baseline_always_nova4_onehot":np.tile(np.array([0,0,0,1.0]),(len(q),1)),
 # oracle reference only: predicting the observed vote distribution itself (floor from sampling noise is 0 by construction)
}
for name,p in base_defs.items():
    b,l=soft_metrics(np.clip(p,1e-12,1))
    soft_rows.append(dict(method=name,brier_soft_mean=b,brier_soft_sd=0.0,soft_logloss_mean=l,soft_logloss_sd=0.0,
        rho_mean=np.nan,auc_mean=np.nan,agreement_mean=float(np.mean(p.argmax(1)==majority))))
    for r in classwise(p): cw_rows.append(dict(method=name,seed="baseline",**r))
soft=pd.DataFrame(soft_rows); soft.to_csv(f"{OUT}/braesco_soft_label_calibration.csv",index=False)
cw=pd.DataFrame(cw_rows); cw.to_csv(f"{OUT}/braesco_soft_label_classwise.csv",index=False)
print(soft.to_string(index=False))
print(cw.groupby(["method","nova"]).mean(numeric_only=True).round(4).to_string())

# ---------- Bootstrap CIs, all major disagreement metrics (food resample, seed-averaged) ----------
from scipy.stats import rankdata
rng=np.random.default_rng(20261210); B=10000; n=len(q)
def fast_rho_auc(u,idx):
    ru=rankdata(u[idx]); re=rankdata(entropy[idx])
    r=np.corrcoef(ru,re)[0,1]
    d=disputed[idx]; n1=d.sum(); n0=n-n1
    a=(ru[d==1].sum()-n1*(n1+1)/2)/(n1*n0)
    return r,a
U={(s,m):1-P[(s,m)].max(1) for s in seeds for m in methods}
boot={k:[] for k in ["rho_temperature","auc_temperature","agreement_temperature","enrichment_temperature",
    "rho_vector","auc_vector","agreement_vector","brier_soft_temperature","softll_temperature",
    "brier_soft_vector","softll_vector","brier_soft_dirichlet","softll_dirichlet",
    "selective_accuracy_abstain20_temperature","disputed_capture_abstain20_temperature"]}
for b in range(B):
    idx=rng.integers(0,n,n)
    if len(np.unique(disputed[idx]))<2: continue
    for m in ["temperature","vector"]:
        ras=[fast_rho_auc(U[(s,m)],idx) for s in seeds]
        boot[f"rho_{m}"].append(np.mean([x[0] for x in ras]))
        boot[f"auc_{m}"].append(np.mean([x[1] for x in ras]))
        boot[f"agreement_{m}"].append(np.mean([np.mean(P[(s,m)][idx].argmax(1)==majority[idx]) for s in seeds]))
    boot["enrichment_temperature"].append(np.nanmean([enrich(P[(s,"temperature")],idx) for s in seeds]))
    for m in ["temperature","vector","dirichlet"]:
        vals=[soft_metrics(P[(s,m)],idx) for s in seeds]
        boot[f"brier_soft_{m}"].append(np.mean([v[0] for v in vals]))
        boot[f"softll_{m}"].append(np.mean([v[1] for v in vals]))
    sa=[]; cap=[]
    for s in seeds:
        p=P[(s,"temperature")]; u=1-p[idx].max(1); k=int(round(0.2*n))
        order=np.argsort(-u); ac=idx[order[k:]]; ab=idx[order[:k]]
        sa.append(np.mean(p[ac].argmax(1)==majority[ac]))
        cap.append(disputed[ab].sum()/max(1,disputed[idx].sum()))
    boot["selective_accuracy_abstain20_temperature"].append(np.mean(sa))
    boot["disputed_capture_abstain20_temperature"].append(np.mean(cap))
point={
 "rho_temperature":np.mean([rho_auc(P[(s,"temperature")])[0] for s in seeds]),
 "auc_temperature":np.mean([rho_auc(P[(s,"temperature")])[1] for s in seeds]),
 "agreement_temperature":np.mean([np.mean(P[(s,"temperature")].argmax(1)==majority) for s in seeds]),
 "enrichment_temperature":np.mean([enrich(P[(s,"temperature")],np.arange(n)) for s in seeds]),
 "rho_vector":np.mean([rho_auc(P[(s,"vector")])[0] for s in seeds]),
 "auc_vector":np.mean([rho_auc(P[(s,"vector")])[1] for s in seeds]),
 "agreement_vector":np.mean([np.mean(P[(s,"vector")].argmax(1)==majority) for s in seeds]),
 "selective_accuracy_abstain20_temperature":np.mean([
    (lambda p: np.mean(p[np.argsort(-(1-p.max(1)))[24:]].argmax(1)==majority[np.argsort(-(1-p.max(1)))[24:]]))(P[(s,"temperature")]) for s in seeds]),
 "disputed_capture_abstain20_temperature":np.mean([
    disputed[np.argsort(-(1-P[(s,"temperature")].max(1)))[:24]].sum()/disputed.sum() for s in seeds]),
}
for m in ["temperature","vector","dirichlet"]:
    vals=[soft_metrics(P[(s,m)]) for s in seeds]
    point[f"brier_soft_{m}"]=np.mean([v[0] for v in vals]); point[f"softll_{m}"]=np.mean([v[1] for v in vals])
ci_rows=[]
for k,vals in boot.items():
    v=np.array([x for x in vals if np.isfinite(x)])
    ci_rows.append(dict(metric=k,point=point[k],ci95_lo=np.quantile(v,0.025),ci95_hi=np.quantile(v,0.975),
        boot_sd=v.std(ddof=1),B=len(v),method="food bootstrap over 120 marketed foods, metrics averaged over seeds 42/1/2"))
cis=pd.DataFrame(ci_rows); cis.to_csv(f"{OUT}/braesco_bootstrap_cis_seedavg.csv",index=False)
print(cis.round(4).to_string(index=False))
log("Braesco part done")
