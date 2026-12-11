#!/usr/bin/env python3
"""AURC and family-audit analyses: paired AURC bootstrap CIs + deterministic family proxy audit.
Frozen probabilities only; no retuning. Outputs CSVs in appendix_analyses/."""
import os, json, re, unicodedata, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); OUT=f"{BASE}/appendix_analyses"
params=json.load(open(f"{BASE}/multiseed/calibration_params_final.json"))
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def apply_cal(p,key,method):
    if method=="raw": return p.copy()
    pr=params[key][method]
    if method=="temperature": return softmax(np.log(np.clip(p,1e-12,1))/pr["T"])
    return softmax(np.log(np.clip(p,1e-12,1))@np.array(pr["W"]).T+np.array(pr["b"]))

# ---------- Paired bootstrap AURC differences, OFF seed42 test ----------
z=np.load(f"{BASE}/accuracy/seed42_probas.npz"); y=z["y_test"]; n=len(y)
def aurc_weighted(err_sorted, w_sorted):
    """AURC over coverage 50-100% for items pre-sorted by descending confidence,
    with bootstrap multiplicities w. Matches script 21 definition."""
    cum=np.cumsum(w_sorted); errcum=np.cumsum(w_sorted*err_sorted)
    cov=cum/cum[-1]; risk=errcum/np.maximum(cum,1)
    m=cov>=0.5
    return np.trapz(risk[m],cov[m])/0.5
rng=np.random.default_rng(20261210)
rng_rank=np.random.default_rng(42)  # same seeded random rankings as Appendix E
B=2000
rows=[]
for name,rawfile,calkey in [("ingredient","probas_ingredient_word_char_C10_seed42.npz","ingredient_word_char_C10:seed42"),
                           ("nutrient","probas_nutrient_lgbm_expanded19_seed42.npz","nutrient_lgbm_expanded19:seed42")]:
    raw=np.load(f"{BASE}/multiseed/{rawfile}")["ptest_raw"]; cal=apply_cal(raw,calkey,"dirichlet")
    rand=rng_rank.random(n)  # one seeded random ranking, as in Appendix E definition
    series={}
    for label,p,score in [("calibrated",cal,cal.max(1)),("raw",raw,raw.max(1)),("random",cal,rand)]:
        order=np.argsort(-score)
        series[label]=(order,(p.argmax(1)!=y).astype(float)[order])
    point={k:aurc_weighted(e,np.ones(n)) for k,(o,e) in series.items()}
    diffs={"calibrated_minus_raw":[],"calibrated_minus_random":[]}
    for b in range(B):
        idx=rng.integers(0,n,n)
        w=np.bincount(idx,minlength=n).astype(float)
        vals={k:aurc_weighted(e,w[o]) for k,(o,e) in series.items()}
        diffs["calibrated_minus_raw"].append(vals["calibrated"]-vals["raw"])
        diffs["calibrated_minus_random"].append(vals["calibrated"]-vals["random"])
    for comp,d in diffs.items():
        d=np.array(d); lo,hi=np.percentile(d,[2.5,97.5])
        rows.append(dict(model=name,comparison=comp,aurc_calibrated=point["calibrated"],
                         aurc_baseline=point["raw" if comp.endswith("raw") else "random"],
                         diff=point["calibrated"]-point["raw" if comp.endswith("raw") else "random"],
                         ci_lo=lo,ci_hi=hi,frac_boot_diff_below_0=float(np.mean(d<0)),B=B,n=n))
    print(name,point)
aurc=pd.DataFrame(rows); aurc.to_csv(f"{OUT}/selective_aurc_bootstrap_ci_seed42.csv",index=False)
print(aurc.round(5).to_string(index=False))

# ---------- Deterministic product-family proxy audit ----------
def norm_tokens(s):
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]+",s))
def jac(a,b):
    return len(a&b)/len(a|b) if a|b else 0.0
audit=pd.read_csv(f"{BASE}/stage1/family_audit_sample_100.csv")
same=[]
for _,r in audit.iterrows():
    names=[x.strip() for x in str(r.product_names).split(";;") if x.strip()]
    if len(names)>=2:
        same.append(dict(family_id=r.family_id,brand=r.brand,name_a=names[0],name_b=names[1],
                         name_jaccard=jac(norm_tokens(names[0]),norm_tokens(names[1])),
                         same_nova=len(set(str(r.nova_groups).split(";")))==1))
same=pd.DataFrame(same)
# proxy relatedness: token Jaccard >= 0.34 (variant/flavour tokens may differ) or containment
def related(a,b):
    ta,tb=norm_tokens(a),norm_tokens(b)
    return jac(ta,tb)>=0.34 or ta<=tb or tb<=ta
same["proxy_related"]=[related(a,b) for a,b in zip(same.name_a,same.name_b)]
same.to_csv(f"{OUT}/family_proxy_audit_same_family.csv",index=False)
# different-family missed-variant candidates: cross pairs in audit sample, same first brand token
first=audit.copy(); first["name0"]=[str(x).split(";;")[0].strip() for x in first.product_names]
first["brand0"]=[norm_tokens(str(x).split(",")[0]) for x in first.brand]
missed=[]; checked=0
for i in range(len(first)):
    for j in range(i+1,len(first)):
        if first.brand0.iloc[i] & first.brand0.iloc[j]:
            checked+=1
            jj=jac(norm_tokens(first.name0.iloc[i]),norm_tokens(first.name0.iloc[j]))
            if jj>=0.6:
                missed.append(dict(family_a=first.family_id.iloc[i],family_b=first.family_id.iloc[j],
                                   brand=first.brand.iloc[i],name_a=first.name0.iloc[i],
                                   name_b=first.name0.iloc[j],name_jaccard=jj))
missed=pd.DataFrame(missed); missed.to_csv(f"{OUT}/family_proxy_audit_missed_candidates.csv",index=False)
# all cross-family pairs in audit sample screened for high name similarity
allcand=[]; tot=0
for i in range(len(first)):
    for j in range(i+1,len(first)):
        tot+=1
        jj=jac(norm_tokens(first.name0.iloc[i]),norm_tokens(first.name0.iloc[j]))
        if jj>=0.6:
            allcand.append(dict(name_a=first.name0.iloc[i],name_b=first.name0.iloc[j],
                                brand_a=first.brand.iloc[i],brand_b=first.brand.iloc[j],name_jaccard=jj,
                                same_brand=bool(first.brand0.iloc[i] & first.brand0.iloc[j])))
allcand=pd.DataFrame(allcand); allcand.to_csv(f"{OUT}/family_proxy_audit_cross_candidates.csv",index=False)
print("cross pairs screened",tot,"high-similarity",len(allcand),"same-brand",int(allcand.same_brand.sum()))
summary=pd.DataFrame([
 dict(check="same-family proxy related (Jaccard>=0.34 or containment)",pairs=len(same),
      flagged=int((~same.proxy_related).sum()),rate=float((~same.proxy_related).mean())),
 dict(check="same-family single NOVA group",pairs=len(same),
      flagged=int((~same.same_nova).sum()),rate=float((~same.same_nova).mean())),
 dict(check="different-family same-brand pairs checked",pairs=checked,flagged=len(missed),
      rate=(len(missed)/checked if checked else np.nan)),
 dict(check="all cross-family pairs screened, name Jaccard>=0.6",pairs=tot,flagged=len(allcand),
      rate=len(allcand)/tot),
])
summary.to_csv(f"{OUT}/family_proxy_audit_summary.csv",index=False)
print(summary.to_string(index=False))
print("same-family jaccard quantiles",same.name_jaccard.quantile([0,.1,.25,.5,.75,1]).round(3).to_dict())
print(missed.to_string(index=False) if len(missed) else "no missed candidates")
print(same[~same.proxy_related][["brand","name_a","name_b","name_jaccard"]].to_string(index=False))
