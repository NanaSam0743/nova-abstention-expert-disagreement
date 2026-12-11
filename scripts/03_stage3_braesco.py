#!/usr/bin/env python3
import os, json, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score
from scipy.stats import spearmanr
from scipy.optimize import minimize_scalar

BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); S1=f"{BASE}/stage1"; S3=f"{BASE}/stage3"
df=pd.read_parquet(f"{S1}/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1
# family grouped split seed42 same algorithm as stage2
def group_split(groups,seed=42):
    rng=np.random.default_rng(seed); ug=np.unique(groups); rng.shuffle(ug)
    sizes=pd.Series(groups).value_counts(); n=len(groups); test=set(); cal=set(); ct=cc=0
    for g in ug:
        if ct<n*.15: test.add(g); ct+=sizes[g]
        elif cc<n*.15: cal.add(g); cc+=sizes[g]
        else: break
    te=np.isin(groups,list(test)); ca=np.isin(groups,list(cal)); tr=~(te|ca)
    return np.where(tr)[0],np.where(ca)[0],np.where(te)[0]
tr,ca,te=group_split(df.family_id.values)

def temp_scale(proba,ytrue):
    logits=np.log(np.clip(proba,1e-9,1))
    def nll(logT):
        z=logits/np.exp(logT); z=z-z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
        return -np.log(np.clip(p[np.arange(len(ytrue)),ytrue],1e-9,1)).mean()
    return float(np.exp(minimize_scalar(nll,bounds=(-2,2),method="bounded").x))
def apply_temp(proba,T):
    z=np.log(np.clip(proba,1e-9,1))/T; z=z-z.max(1,keepdims=True); p=np.exp(z); return p/p.sum(1,keepdims=True)

def disagreement_stats(proba, votes, label):
    # votes n x4 counts
    vp=votes/votes.sum(1,keepdims=True); maj=vp.max(1)
    ent=-(vp*np.log(np.clip(vp,1e-12,1))).sum(1)
    unc=1-proba.max(1); ment=-(proba*np.log(np.clip(proba,1e-12,1))).sum(1)
    disputed=(maj<0.6).astype(int)
    rho,pv=spearmanr(unc,ent); rho2,pv2=spearmanr(ment,ent)
    auc=roc_auc_score(disputed,unc) if disputed.sum() and disputed.sum()<len(disputed) else np.nan
    # abstain 20% most uncertain
    k=int(round(0.2*len(unc))); abst=np.argsort(-unc)[:k]; keep=np.setdiff1d(np.arange(len(unc)),abst)
    enrich=(disputed[abst].mean()/disputed[keep].mean()) if disputed[keep].mean()>0 else np.nan
    brier=np.mean(np.sum((proba-vp)**2,axis=1))
    kl=np.mean(np.sum(vp*np.log(np.clip(vp,1e-12,1)/np.clip(proba,1e-12,1)),axis=1))
    # bootstrap CI
    rng=np.random.default_rng(11); rhos=[];aucs=[];enrs=[]
    for _ in range(2000):
        idx=rng.integers(0,len(unc),len(unc))
        if len(np.unique(disputed[idx]))<2: continue
        rhos.append(spearmanr(unc[idx],ent[idx]).statistic)
        aucs.append(roc_auc_score(disputed[idx],unc[idx]))
        kk=int(round(0.2*len(idx))); a=idx[np.argsort(-unc[idx])[:kk]]; keepb=np.setdiff1d(idx,a)
        if disputed[keepb].mean()>0: enrs.append(disputed[a].mean()/disputed[keepb].mean())
    ci=lambda a:[float(np.quantile(a,.025)),float(np.quantile(a,.975))]
    return {"dataset":label,"n":len(unc),"disputed_n":int(disputed.sum()),
      "spearman_unc_entropy":float(rho),"spearman_p":float(pv),"spearman_ci95":ci(rhos),
      "spearman_modelent_entropy":float(rho2),
      "auc_disputed":float(auc),"auc_ci95":ci(aucs),
      "abstention_enrichment_80cov":float(enrich),"enrichment_ci95":ci(enrs),
      "disputed_rate_abstained":float(disputed[abst].mean()),"disputed_rate_accepted":float(disputed[keep].mean()),
      "brier_vs_vote_dist":float(brier),"kl_vote_to_model":float(kl),
      "majority_agreement":float((proba.argmax(1)==vp.argmax(1)).mean()),
      "mean_maxprob":float(proba.max(1).mean()),"mean_majority_share":float(maj.mean())}, vp, ent, unc

# Braesco marketed
mk=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
mk_votes=mk[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
# generic
gen=pd.read_excel(f"{BASE}/data_inspection/dl_41430_2022_1099_MOESM4_ESM.xlsx",header=4).dropna(subset=["Foods"])
gen=gen[pd.to_numeric(gen.NOVA1,errors="coerce").notna()]
gen_votes=gen[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
print("braesco marketed",mk.shape,"generic",gen.shape,flush=True)

results=[]
# Ingredient TFIDF
pipe=make_pipeline(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True),
                   LogisticRegression(max_iter=1000,C=4.0,class_weight="balanced"))
pipe.fit(df.ingredients_text.fillna("").values[tr],y[tr])
cal_p=pipe.predict_proba(df.ingredients_text.fillna("").values[ca]); T=temp_scale(cal_p,y[ca])
test_p=apply_temp(pipe.predict_proba(df.ingredients_text.fillna("").values[te]),T)
internal={"model":"ingredient_tfidf_lr","temperature":T,"off_family_test_macro_f1":float(f1_score(y[te],test_p.argmax(1),average="macro")),
 "n_train":len(tr),"n_cal":len(ca),"n_test":len(te)}
print(internal,flush=True)
mk_p=apply_temp(pipe.predict_proba(mk.ingredients.fillna("").values),T)
stats,vp,ent,unc=disagreement_stats(mk_p,mk_votes,"braesco_marketed_ingredient_tfidf")
stats.update(internal); results.append(stats); print(stats,flush=True)
out=mk[["food"]].copy()
for k in range(4): out[f"model_p{k+1}"]=mk_p[:,k]; out[f"vote_p{k+1}"]=vp[:,k]
out["vote_entropy"]=ent; out["uncertainty"]=unc; out["majority_share"]=vp.max(1)
out.to_csv(f"{S3}/braesco_marketed_predictions.csv",index=False)

# Marker comparator
MARKERS=["flavour","flavor","aroma","emulsifier","stabilizer","stabiliser","thickener","sweetener",
"glucose syrup","maltodextrin","hydrogenated","isolate","hydrolysed","hydrolyzed","modified starch",
"colour","color","dye","preservative","antioxidant","acidifier","gelling","carrageenan","lecithin",
"mono- and diglycerides","e4","e3","e2","e1","aspartame","sucralose","acesulfame","sorbitol","xanthan","pectin"]
def marker_feats(texts):
    rows=[]
    for t in texts:
        s=str(t).lower(); rows.append([s.count(m) for m in MARKERS]+[len(s.split()),s.count(",")+1])
    return np.array(rows,dtype=float)
from sklearn.preprocessing import StandardScaler
mpipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
mpipe.fit(marker_feats(df.ingredients_text.fillna("").values[tr]),y[tr])
mcal=mpipe.predict_proba(marker_feats(df.ingredients_text.fillna("").values[ca])); Tm=temp_scale(mcal,y[ca])
mk_mp=apply_temp(mpipe.predict_proba(marker_feats(mk.ingredients.fillna("").values)),Tm)
stats2,_,_,_=disagreement_stats(mk_mp,mk_votes,"braesco_marketed_marker_lr")
stats2.update({"model":"marker_lr","temperature":Tm}); results.append(stats2); print(stats2,flush=True)

# Generic name-only
npipe=make_pipeline(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=3,max_features=40000,sublinear_tf=True),
                    LogisticRegression(max_iter=1000,C=4.0,class_weight="balanced"))
npipe.fit(df.product_name.fillna("").values[tr],y[tr])
ncal=npipe.predict_proba(df.product_name.fillna("").values[ca]); Tn=temp_scale(ncal,y[ca])
gen_p=apply_temp(npipe.predict_proba(gen.Foods.astype(str).values),Tn)
stats3,vp3,ent3,unc3=disagreement_stats(gen_p,gen_votes,"braesco_generic_name_tfidf")
stats3.update({"model":"name_tfidf_lr","temperature":Tn}); results.append(stats3); print(stats3,flush=True)
out3=pd.DataFrame({"food":gen.Foods.values})
for k in range(4): out3[f"model_p{k+1}"]=gen_p[:,k]; out3[f"vote_p{k+1}"]=vp3[:,k]
out3["vote_entropy"]=ent3; out3["uncertainty"]=unc3; out3["majority_share"]=vp3.max(1)
out3.to_csv(f"{S3}/braesco_generic_predictions.csv",index=False)

# Holm correction across 3 spearman p-values (need p for all; recompute stored only primary - approximate from rho)
from scipy.stats import t as tdist
for r in results:
    if "spearman_p" not in r or r.get("spearman_p") is None:
        rho=r["spearman_unc_entropy"]; n=r["n"]; tt=rho*np.sqrt((n-2)/max(1e-9,1-rho**2))
        r["spearman_p"]=float(2*tdist.sf(abs(tt),n-2))
order=np.argsort([r["spearman_p"] for r in results]); m=len(results); holm={}
for rank,idx in enumerate(order):
    holm[idx]=min(1.0,(m-rank)*results[idx]["spearman_p"])
# enforce monotonicity
prev=0
for idx in order:
    holm[idx]=max(prev,holm[idx]); prev=holm[idx]
for i,r in enumerate(results): r["spearman_p_holm"]=float(holm[i])

json.dump(results,open(f"{S3}/braesco_results.json","w"),indent=1)
pd.DataFrame([{k:(str(v) if isinstance(v,list) else v) for k,v in r.items()} for r in results]).to_csv(f"{S3}/braesco_results.csv",index=False)
print("STAGE3 DONE")
