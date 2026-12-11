#!/usr/bin/env python3
"""Appendix robustness analyses. Frozen probabilities only; no retuning.
Outputs CSVs + reliability figure in appendix_analyses/."""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score, f1_score
BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); OUT=f"{BASE}/appendix_analyses"
params=json.load(open(f"{BASE}/multiseed/calibration_params_final.json"))
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def apply_cal(p,key,method):
    if method=="raw": return p.copy()
    pr=params[key][method]
    if method=="temperature": return softmax(np.log(np.clip(p,1e-12,1))/pr["T"])
    return softmax(np.log(np.clip(p,1e-12,1))@np.array(pr["W"]).T+np.array(pr["b"]))

# ---------- Braesco ----------
bra=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
votes=bra[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values; q=votes/159.0
entropy=-np.sum(np.where(q>0,q*np.log(q),0),axis=1)
majority=q.argmax(1); maj_share=q.max(1)
seeds=[42,1,2]
P={(s,m):apply_cal(np.load(f"{BASE}/multiseed/probas_ingredient_word_char_C10_seed{s}.npz")["pbraesco_raw"],
                   f"ingredient_word_char_C10:seed{s}",m) for s in seeds for m in ["temperature","vector"]}
rows=[]
for label,idx in [("all",np.arange(120)),("NOVA3 majority",np.where(majority==2)[0]),
                  ("NOVA4 majority",np.where(majority==3)[0])]:
    for m in ["temperature","vector"]:
        rs=[spearmanr(1-P[(s,m)][idx].max(1),entropy[idx]).statistic for s in seeds]
        rows.append(dict(analysis=f"rho within {label}",method=m,n=len(idx),
                         rho_mean=np.mean(rs),rho_sd=np.std(rs,ddof=1)))
# threshold sensitivity
for thr in [0.5,0.6,0.7]:
    d=(maj_share<thr).astype(int)
    for m in ["temperature","vector"]:
        aucs=[]; caps=[]
        for s in seeds:
            u=1-P[(s,m)].max(1); aucs.append(roc_auc_score(d,u))
            top=np.argsort(-u)[:24]; caps.append(d[top].sum()/d.sum())
        rows.append(dict(analysis=f"disputed threshold majority<{thr}",method=m,n=int(d.sum()),
                         rho_mean=np.mean(aucs),rho_sd=np.std(aucs,ddof=1),
                         auc_or_capture=np.mean(caps)))
# partial Spearman controlling majority class (dummy) and majority share, seed-mean uncertainty
u_mean=np.mean([1-P[(s,"temperature")].max(1) for s in seeds],axis=0)
def partial(x,y,covs):
    rx,ry=rankdata(x),rankdata(y)
    X=np.column_stack([np.ones(len(x))]+[rankdata(c) for c in covs])
    ex=rx-X@np.linalg.lstsq(X,rx,rcond=None)[0]
    ey=ry-X@np.linalg.lstsq(X,ry,rcond=None)[0]
    return np.corrcoef(ex,ey)[0,1]
rows.append(dict(analysis="partial rho controlling majority class (NOVA4 dummy), seed-mean uncertainty",
                 method="temperature",n=120,rho_mean=partial(u_mean,entropy,[(majority==3).astype(float)]),rho_sd=np.nan))
rows.append(dict(analysis="partial rho controlling majority share, seed-mean uncertainty",
                 method="temperature",n=120,rho_mean=partial(u_mean,entropy,[maj_share]),rho_sd=np.nan))
rows.append(dict(analysis="partial rho controlling majority class and share, seed-mean uncertainty",
                 method="temperature",n=120,rho_mean=partial(u_mean,entropy,[(majority==3).astype(float),maj_share]),rho_sd=np.nan))
bra_out=pd.DataFrame(rows); bra_out.to_csv(f"{OUT}/braesco_robustness.csv",index=False)
print(bra_out.round(4).to_string(index=False))

# ---------- Selective prediction / AURC on OFF seed42 test ----------
z=np.load(f"{BASE}/accuracy/seed42_probas.npz"); y=z["y_test"]
def aurc(p,y,score=None):
    conf=p.max(1) if score is None else score
    order=np.argsort(-conf); err=(p.argmax(1)!=y).astype(float)[order]
    cov=np.arange(1,len(y)+1)/len(y); risk=np.cumsum(err)/np.arange(1,len(y)+1)
    full=np.trapezoid(risk,cov)
    m=cov>=0.5; half=np.trapezoid(risk[m],cov[m])/0.5
    return full,half,risk,cov
sel=[]
rng=np.random.default_rng(42)
for name,rawfile,calkey in [("ingredient","probas_ingredient_word_char_C10_seed42.npz","ingredient_word_char_C10:seed42"),
                           ("nutrient","probas_nutrient_lgbm_expanded19_seed42.npz","nutrient_lgbm_expanded19:seed42")]:
    raw=np.load(f"{BASE}/multiseed/{rawfile}")["ptest_raw"]; cal=apply_cal(raw,calkey,"dirichlet")
    for label,p,score in [("calibrated uncertainty",cal,None),("raw confidence baseline",raw,None),
                          ("random abstention (expected)",cal,rng.random(len(y)))]:
        full,half,_,_=aurc(p,y,score)
        rec=dict(model=name,score=label,aurc_full=full,aurc_cov50_100=half)
        conf=p.max(1) if score is None else score; order=np.argsort(-conf)
        for covt in [0.7,0.8,0.9,1.0]:
            k=int(round(covt*len(y))); idx=order[:k]
            rec[f"risk_cov{int(covt*100)}"]=float(np.mean(p[idx].argmax(1)!=y[idx]))
            rec[f"macrof1_cov{int(covt*100)}"]=float(f1_score(y[idx],p[idx].argmax(1),average="macro"))
        sel.append(rec)
sel=pd.DataFrame(sel); sel.to_csv(f"{OUT}/selective_aurc_off_seed42.csv",index=False)
print(sel.round(4).to_string(index=False))

# ---------- Calibration OFF seed42 + reliability bins/figure ----------
def ece_top(p,y,bins=10):
    conf=p.max(1); correct=(p.argmax(1)==y).astype(float); e=0; out=[]
    edges=np.linspace(0,1,bins+1)
    for i in range(bins):
        m=(conf>=edges[i])&(conf<edges[i+1] if i<bins-1 else conf<=1)
        if m.sum():
            e+=m.mean()*abs(conf[m].mean()-correct[m].mean())
            out.append(dict(bin_lo=edges[i],bin_hi=edges[i+1],n=int(m.sum()),
                            mean_conf=float(conf[m].mean()),accuracy=float(correct[m].mean())))
    return e,out
def ece_class(p,y):
    out=[]
    for k in range(4):
        pk=p[:,k]; yk=(y==k).astype(float); e=0
        for lo in np.linspace(0,0.9,10):
            m=(pk>=lo)&(pk<lo+0.1 if lo<0.9 else pk<=1)
            if m.sum(): e+=m.mean()*abs(pk[m].mean()-yk[m].mean())
        out.append(dict(nova=k+1,prevalence=float(yk.mean()),mean_pred=float(pk.mean()),ece_ovr=float(e)))
    return out
cal_rows=[]; bin_rows=[]; class_rows=[]
for name,rawfile,calkey in [("ingredient","probas_ingredient_word_char_C10_seed42.npz","ingredient_word_char_C10:seed42"),
                           ("nutrient","probas_nutrient_lgbm_expanded19_seed42.npz","nutrient_lgbm_expanded19:seed42")]:
    raw=np.load(f"{BASE}/multiseed/{rawfile}")["ptest_raw"]
    for method in ["raw","temperature","vector","dirichlet"]:
        p=apply_cal(raw,calkey,method); e,bins=ece_top(p,y)
        brier=np.mean(np.sum((p-np.eye(4)[y])**2,1))
        cal_rows.append(dict(model=name,method=method,ece_top10=e,brier=brier,
                             accuracy=float(np.mean(p.argmax(1)==y))))
        if method in ["raw","dirichlet"]:
            for b in bins: bin_rows.append(dict(model=name,method=method,**b))
            for c in ece_class(p,y): class_rows.append(dict(model=name,method=method,**c))
pd.DataFrame(cal_rows).to_csv(f"{OUT}/calibration_off_seed42.csv",index=False)
bins_df=pd.DataFrame(bin_rows); bins_df.to_csv(f"{OUT}/calibration_reliability_bins_seed42.csv",index=False)
pd.DataFrame(class_rows).to_csv(f"{OUT}/calibration_classwise_off_seed42.csv",index=False)
print(pd.DataFrame(cal_rows).round(4).to_string(index=False))
print(pd.DataFrame(class_rows).round(4).to_string(index=False))
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
for ax,name in zip(axes,["nutrient","ingredient"]):
    ax.plot([0,1],[0,1],"k--",lw=1,label="perfect")
    for method,mark in [("raw","o"),("dirichlet","s")]:
        d=bins_df[(bins_df.model==name)&(bins_df.method==method)]
        ax.plot(d.mean_conf,d.accuracy,mark+"-",label=method)
    ax.set_title(f"{name} model, OFF test seed 42"); ax.set_xlabel("mean confidence"); ax.legend()
axes[0].set_ylabel("accuracy"); fig.tight_layout()
fig.savefig(f"{OUT}/fig_reliability_off_seed42.png",dpi=200); plt.close(fig)

# ---------- Family cross-partition check ----------
split=pd.read_csv(f"{BASE}/submission_package/code_package/splits/split_identifiers.csv")
fam_rows=[]
for seed in [42,1,2]:
    col=f"split_seed{seed}"
    g=split.groupby("strict_family_id")[col].nunique()
    fam_rows.append(dict(seed=seed,products=len(split),families=split.strict_family_id.nunique(),
                         families_crossing_partitions=int((g>1).sum())))
print(fam_rows)
pd.DataFrame(fam_rows).to_csv(f"{OUT}/family_cross_partition_check.csv",index=False)
audit=pd.read_csv(f"{BASE}/stage1/family_audit_sample_100.csv")
print(audit[["family_size","brand","nova_groups","product_names"]].head(8).to_string(index=False))
print("audit families",len(audit),"same-nova share",
      float(np.mean([len(set(str(x).split(";")))==1 for x in audit.nova_groups])))
