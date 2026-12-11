#!/usr/bin/env python3
"""Braesco disagreement, NOVA1/2 scope, model-family
robustness, nutrient matching. CPU only: all models are linear/tree models on
TF-IDF or 9 nutrients (<=120k rows).
Recomputes stage3 models uniformly (same family split seed42, temp scaling)
and verifies rho against stage3 headline values."""
import os, json, re, unicodedata, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, f1_score

BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); OUT=f"{BASE}/robustness/model_families"
os.makedirs(OUT,exist_ok=True)
rng_global=np.random.default_rng(11)
PANEL=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]

df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1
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

mk=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
mk_votes=mk[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
gen=pd.read_excel(f"{BASE}/data_inspection/dl_41430_2022_1099_MOESM4_ESM.xlsx",header=4).dropna(subset=["Foods"])
gen=gen[pd.to_numeric(gen.NOVA1,errors="coerce").notna()].reset_index(drop=True)
gen_votes=gen[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
assert len(mk)==120 and len(gen)==111

def vote_props(votes): return votes/votes.sum(1,keepdims=True)
def entropy(vp): return -(vp*np.log(np.clip(vp,1e-12,1))).sum(1)
def enrich(unc,disputed,coverage=0.80):
    k=int(round((1-coverage)*len(unc))); 
    if k==0 or k>=len(unc): return np.nan
    abst=np.argsort(-unc)[:k]; keep=np.setdiff1d(np.arange(len(unc)),abst)
    return disputed[abst].mean()/disputed[keep].mean() if disputed[keep].mean()>0 else (np.inf if disputed[abst].mean()>0 else np.nan)  # inf = all disputed captured in abstained set

def metrics(proba,votes,label,unc_override=None,boot=2000):
    vp=vote_props(votes); maj=vp.max(1); ent=entropy(vp)
    unc=1-proba.max(1) if unc_override is None else np.asarray(unc_override,float)
    disputed=(maj<0.6).astype(int)
    rho,pv=spearmanr(unc,ent)
    auc=roc_auc_score(disputed,unc) if 0<disputed.sum()<len(disputed) else np.nan
    rng=np.random.default_rng(11); rhos=[];aucs=[]
    for _ in range(boot):
        idx=rng.integers(0,len(unc),len(unc))
        rhos.append(spearmanr(unc[idx],ent[idx]).statistic)
        if len(np.unique(disputed[idx]))>1: aucs.append(roc_auc_score(disputed[idx],unc[idx]))
    q=lambda a,p: float(np.quantile(a,p)) if len(a) else np.nan
    return {"label":label,"n":len(unc),"disputed_n_maj_lt60":int(disputed.sum()),
      "rho":float(rho),"rho_p":float(pv),"rho_ci_lo":q(rhos,.025),"rho_ci_hi":q(rhos,.975),
      "auc_disputed60":float(auc) if auc==auc else np.nan,"auc_ci_lo":q(aucs,.025),"auc_ci_hi":q(aucs,.975),
      "enrichment80":float(enrich(unc,disputed,0.80)),
      "majority_agreement":float((proba.argmax(1)==vp.argmax(1)).mean()),
      "brier_vs_votes":float(np.mean(np.sum((proba-vp)**2,axis=1))),
      "mean_uncertainty":float(unc.mean()),"mean_vote_entropy":float(ent.mean())}

def holm(pvals):
    p=np.asarray(pvals,float); order=np.argsort(p); m=len(p); adj=np.empty(m); prev=0
    for rank,idx in enumerate(order):
        adj[idx]=max(prev,min(1.0,(m-rank)*p[idx])); prev=adj[idx]
    return adj

CACHE=f"{OUT}/cache"; os.makedirs(CACHE,exist_ok=True)
def fit_text(vec,texts_tr,y_tr,texts_cal,y_cal,*predict_texts,cache_key=None):
    if cache_key and os.path.exists(f"{CACHE}/{cache_key}.npz"):
        z=np.load(f"{CACHE}/{cache_key}.npz"); print("cache hit",cache_key,flush=True)
        return None,float(z["T"]),[z[f"p{i}"] for i in range(len(predict_texts))]
    print("fitting",cache_key,flush=True)
    pipe=make_pipeline(vec,LogisticRegression(max_iter=1000,C=4.0,class_weight="balanced"))
    pipe.fit(texts_tr,y_tr)
    T=temp_scale(pipe.predict_proba(texts_cal),y_cal)
    preds=[apply_temp(pipe.predict_proba(t),T) for t in predict_texts]
    if cache_key: np.savez(f"{CACHE}/{cache_key}.npz",T=T,**{f"p{i}":p for i,p in enumerate(preds)})
    print("fitted",cache_key,flush=True)
    return pipe,T,preds

ing_tr=df.ingredients_text.fillna("").values[tr]; ing_ca=df.ingredients_text.fillna("").values[ca]
mk_ing=mk.ingredients.fillna("").values

# ---------- Nutrient matching first, so nutrient models feed the family comparison ----------
def norm_text(s):
    s=unicodedata.normalize("NFKD",str(s)); s="".join(c for c in s if not unicodedata.combining(c))
    s=s.lower(); s=re.sub(r"[^a-z0-9 ]"," ",s); s=re.sub(r"\s+"," ",s).strip()
    # drop trailing variant letters handled by tokenisation; keep as-is
    return s
queries_mk=[norm_text(f) for f in mk.food]; queries_gen=[norm_text(f) for f in gen.Foods]
queries=queries_mk+queries_gen
lists=["marketed"]*120+["generic"]*111; foods=list(mk.food)+list(gen.Foods)

def match_corpus(corpus_texts):
    vec=TfidfVectorizer(lowercase=False,ngram_range=(1,2),min_df=2,max_features=300000,sublinear_tf=True,norm="l2")
    X=vec.fit_transform([norm_text(t) for t in corpus_texts]); Q=vec.transform(queries)
    tops=[]; scores=[]
    for i in range(0,Q.shape[0],32):
        sims=(Q[i:i+32]@X.T).toarray().astype(np.float32)
        t=np.argsort(-sims,axis=1)[:,:3]; tops.append(t); scores.append(np.take_along_axis(sims,t,axis=1)); del sims
    return np.vstack(tops),np.vstack(scores)

if os.path.exists(f"{OUT}/nutrient_matches_all.csv") and os.path.exists(f"{OUT}/ciqual_matched_profiles.npy"):
    print("loading cached nutrient matches (chunked matching code below retained for reproducibility)",flush=True)
    matches=pd.read_csv(f"{OUT}/nutrient_matches_all.csv"); ciq_profiles=np.load(f"{OUT}/ciqual_matched_profiles.npy")
    ciq_map={"energy-kcal_100g":"Energy, Regulation EU No 1169 2011 (kcal 100g)","proteins_100g":"Protein (g 100g)","carbohydrates_100g":"Carbohydrate (g 100g)","sugars_100g":"Sugars (g 100g)","fat_100g":"Fat (g 100g)","saturated-fat_100g":"FA saturated (g 100g)","fiber_100g":"Fibres (g 100g)","salt_100g":"Salt (g 100g)","sodium_100g":"Sodium (mg 100g)"}
else:
    print("matching OFF eligible...",flush=True)
    el=pd.read_parquet(f"{BASE}/stage1/off_eligible.parquet")
    off_text=(el.product_name.fillna("")+" "+el.generic_name.fillna("")).values
    top_off,sc_off=match_corpus(off_text)
    print("matching FNDDS...",flush=True)
    fnd=pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv")
    top_fnd,sc_fnd=match_corpus(fnd.Main_food_description.fillna("").values)
    print("matching CIQUAL...",flush=True)
    ciq=pd.read_excel(f"{OUT}/ciqual_2025_eng.xlsx",sheet_name="food composition")
    ciq.columns=[re.sub(r"\s+"," ",str(c)).strip() for c in ciq.columns]
    print("CIQUAL cols:",list(ciq.columns),flush=True)
    top_ciq,sc_ciq=match_corpus(ciq.alim_nom_eng.fillna("").values)

    def stratum(s): return "high" if s>=0.70 else ("medium" if s>=0.45 else "low")
    match_rows=[]
    for i in range(231):
        oi=top_off[i,0]; fi=top_fnd[i,0]; ci=top_ciq[i,0]
        row={"list":lists[i],"food":foods[i],
          "off_matched_name":el.product_name.values[oi],"off_generic_name":el.generic_name.values[oi],
          "off_brands":el.brands.values[oi],"off_categories":el.categories_tags.values[oi],
          "off_nova_group":el.nova_group.values[oi],"off_score":sc_off[i,0],
          "off_score2":sc_off[i,1],"off_name2":el.product_name.values[top_off[i,1]],
          "off_score3":sc_off[i,2],"off_name3":el.product_name.values[top_off[i,2]],
          "match_stratum_off":stratum(sc_off[i,0]),
          "fndds_matched":fnd.Main_food_description.values[fi],"fndds_score":sc_fnd[i,0],
          "ciqual_matched":ciq.alim_nom_eng.values[ci],"ciqual_score":sc_ciq[i,0],
          "ciqual_group":ciq.alim_grp_nom_eng.values[ci] if "alim_grp_nom_eng" in ciq else np.nan}
        for c in PANEL: row[f"off_{c}"]=el[c].values[oi]
        match_rows.append(row)
    matches=pd.DataFrame(match_rows)
    matches.to_csv(f"{OUT}/nutrient_matches_all.csv",index=False)
    # match-rate summary
    mr=[]
    for src,col in [("OFF eligible 592,984","off_score"),("FNDDS 7,254","fndds_score"),("CIQUAL 2025","ciqual_score")]:
        for lst in ["marketed","generic","all"]:
            sub=matches if lst=="all" else matches[matches.list==lst]
            s=sub[col]
            mr.append({"source":src,"list":lst,"n":len(sub),"mean_score":s.mean(),"median_score":s.median(),
              "high_ge0.70":int((s>=0.70).sum()),"medium_0.45_0.70":int(((s>=0.45)&(s<0.70)).sum()),
              "low_lt0.45":int((s<0.45).sum()),"pct_high":100*(s>=0.70).mean(),"pct_ge0.45":100*(s>=0.45).mean()})
    pd.DataFrame(mr).to_csv(f"{OUT}/match_rate_summary.csv",index=False)
    print(pd.DataFrame(mr).to_string(),flush=True)
    # audit sample 30: stratified by list x stratum (OFF), seed 42
    rng=np.random.default_rng(42); audit_idx=[]
    for (lst,st),sub in matches.groupby(["list","match_stratum_off"]):
        k=min(len(sub),5); audit_idx+=list(rng.choice(sub.index.values,size=k,replace=False))
    # top up / trim to 30
    rest=[i for i in matches.index if i not in audit_idx]
    while len(audit_idx)<30: audit_idx.append(rest.pop(int(rng.integers(0,len(rest)))))
    audit=matches.loc[sorted(audit_idx[:30])].copy()
    audit["quality_judgement"]="PENDING_MANUAL"
    audit.to_csv(f"{OUT}/match_audit_sample30.csv",index=False)
    matches[matches.match_stratum_off=="low"].to_csv(f"{OUT}/matches_low_unmatched.csv",index=False)

    # CIQUAL nutrient panel mapping (sensitivity profile)
    def find_col(keys):
        for c in ciq.columns:
            cl=c.lower()
            if all(k in cl for k in keys): return c
        return None
    ciq_map={"energy-kcal_100g":find_col(["energy","kcal"]),"proteins_100g":find_col(["protein"]),
     "carbohydrates_100g":find_col(["carbohydrate"]),"sugars_100g":find_col(["sugars"]),
     "fat_100g":find_col(["fat"]),"saturated-fat_100g":find_col(["saturated"]),
     "fiber_100g":next((c for c in ciq.columns if c.lower().startswith(("fibres","fiber","fibre"))),None),"salt_100g":find_col(["salt"]),
     "sodium_100g":find_col(["sodium"])}
    print("CIQUAL panel map:",ciq_map,flush=True)
    def ciq_num(s):
        return pd.to_numeric(pd.Series(s).astype(str).str.replace(",",".").str.replace("<","").str.strip(),errors="coerce").values
    ciq_profiles=np.full((231,9),np.nan)
    for j,c in enumerate(PANEL):
        col=ciq_map[c]
        if col is None: continue
        vals=ciq_num(ciq[col].values[top_ciq[:,0]])
        if c=="sodium_100g" and "mg" in col.lower(): vals=vals/1000.0
        ciq_profiles[:,j]=vals
    # fill salt from sodium if needed and vice versa
    if np.isnan(ciq_profiles[:,7]).any(): ciq_profiles[:,7]=np.where(np.isnan(ciq_profiles[:,7]),2.5*ciq_profiles[:,8],ciq_profiles[:,7])
    if np.isnan(ciq_profiles[:,8]).any(): ciq_profiles[:,8]=np.where(np.isnan(ciq_profiles[:,8]),ciq_profiles[:,7]/2.5,ciq_profiles[:,8])
    np.save(f"{OUT}/ciqual_matched_profiles.npy",ciq_profiles)

# ---------- Nutrient models (OFF family split, 9-panel log1p, temp scaled) ----------
Xnut=np.log1p(np.clip(df[PANEL].values.astype(float),0,None))
off_profiles=matches[[f"off_{c}" for c in PANEL]].values.astype(float)
Xoff_match=np.log1p(np.clip(off_profiles,0,None))
Xciq_match=np.log1p(np.clip(np.nan_to_num(ciq_profiles,nan=0.0),0,None))
nut_models={}
for name,clf in [("nutrient_hgb",HistGradientBoostingClassifier(max_iter=300,learning_rate=0.06,random_state=42)),
                 ("nutrient_rf",RandomForestClassifier(n_estimators=400,min_samples_leaf=2,n_jobs=-1,random_state=42,class_weight="balanced_subsample")),
                 ("nutrient_lr",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1.0,class_weight="balanced")))]:
    clf.fit(Xnut[tr],y[tr]); T=temp_scale(clf.predict_proba(Xnut[ca]),y[ca])
    nut_models[name]={"T":T,"off_match":apply_temp(clf.predict_proba(Xoff_match),T),
                      "ciq_match":apply_temp(clf.predict_proba(Xciq_match),T),
                      "off_test_macro_f1":float(f1_score(y[te],apply_temp(clf.predict_proba(Xnut[te]),T).argmax(1),average="macro"))}
    print(name,nut_models[name]["T"],nut_models[name]["off_test_macro_f1"],flush=True)

# ---------- Model families on marketed foods ----------
print("training text families...",flush=True)
families={}  # name -> proba marketed
pipe12,T12,(p12,)=fit_text(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True),
    ing_tr,y[tr],ing_ca,y[ca],mk_ing,cache_key="word12"); families["word_tfidf_1_2_lr"]=p12
_,_,(p11,)=fit_text(TfidfVectorizer(lowercase=True,ngram_range=(1,1),min_df=5,max_features=60000,sublinear_tf=True),
    ing_tr,y[tr],ing_ca,y[ca],mk_ing,cache_key="word11"); families["word_tfidf_1_1_lr"]=p11
_,_,(pchar,)=fit_text(TfidfVectorizer(lowercase=True,analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=60000,sublinear_tf=True),
    ing_tr,y[tr],ing_ca,y[ca],mk_ing,cache_key="charwb"); families["char_wb_3_5_lr"]=pchar
MARKERS=["flavour","flavor","aroma","emulsifier","stabilizer","stabiliser","thickener","sweetener",
"glucose syrup","maltodextrin","hydrogenated","isolate","hydrolysed","hydrolyzed","modified starch",
"colour","color","dye","preservative","antioxidant","acidifier","gelling","carrageenan","lecithin",
"mono- and diglycerides","e4","e3","e2","e1","aspartame","sucralose","acesulfame","sorbitol","xanthan","pectin"]
def marker_feats(texts):
    return np.array([[str(t).lower().count(m) for m in MARKERS]+[len(str(t).split()),str(t).count(",")+1] for t in texts],dtype=float)
mpipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
mpipe.fit(marker_feats(ing_tr),y[tr]); Tm=temp_scale(mpipe.predict_proba(marker_feats(ing_ca)),y[ca])
families["marker_lr"]=apply_temp(mpipe.predict_proba(marker_feats(mk_ing)),Tm)
# TF-IDF SVD embedding
vec12=pipe12.steps[0][1] if pipe12 is not None else TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True).fit(ing_tr)
Xtr_t=vec12.transform(ing_tr); Xca_t=vec12.transform(ing_ca); Xmk_t=vec12.transform(mk_ing)
svd=TruncatedSVD(n_components=256,random_state=42); Ztr=svd.fit_transform(Xtr_t)
svd_lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=4.0,class_weight="balanced"))
svd_lr.fit(Ztr,y[tr]); Tsvd=temp_scale(svd_lr.predict_proba(svd.transform(Xca_t)),y[ca])
families["tfidf_svd256_lr_proxy"]=apply_temp(svd_lr.predict_proba(svd.transform(Xmk_t)),Tsvd)
print("svd explained var",float(svd.explained_variance_ratio_.sum()),flush=True)
for nm in nut_models: families[nm+"_offmatch"]=nut_models[nm]["off_match"][:120]
ing_names=["word_tfidf_1_2_lr","word_tfidf_1_1_lr","char_wb_3_5_lr","marker_lr","tfidf_svd256_lr_proxy"]
ens=np.mean([families[n] for n in ing_names],axis=0); families["ensemble_meanprob_ingredient"]=ens
std_max=np.std([families[n].max(1) for n in ing_names],axis=0)
def mean_pairwise_kl(names):
    vals=np.zeros(120); cnt=0
    for a,b in itertools.permutations(names,2):
        pa=np.clip(families[a],1e-9,1); pb=np.clip(families[b],1e-9,1)
        vals+=np.sum(pa*np.log(pa/pb),axis=1); cnt+=1
    return vals/cnt
kl_dis=mean_pairwise_kl(ing_names)

fam_rows=[]
for nm,p in families.items():
    r=metrics(p,mk_votes,nm); r["uncertainty_score"]="1-maxprob"; fam_rows.append(r); print(nm,round(r["rho"],3),flush=True)
for nm,unc in [("ensemble_std_maxprob",std_max),("ensemble_mean_pairwise_kl",kl_dis)]:
    r=metrics(ens,mk_votes,nm,unc_override=unc); r["uncertainty_score"]=nm; fam_rows.append(r)
fam=pd.DataFrame(fam_rows); fam["rho_p_holm"]=holm(fam.rho_p.values)
fam.to_csv(f"{OUT}/model_families_marketed.csv",index=False)
# sanity vs stage3
sanity={"word12_rho":float(fam[fam.label=="word_tfidf_1_2_lr"].rho.iloc[0]),
        "marker_rho":float(fam[fam.label=="marker_lr"].rho.iloc[0]),
        "stage3_word12":0.7890007732471089,"stage3_marker":0.839837165305064}
print("SANITY",sanity,flush=True)
# save marketed predictions all families
pred=pd.DataFrame({"food":mk.food})
for nm,p in families.items():
    for k in range(4): pred[f"{nm}_p{k+1}"]=p[:,k]
    pred[f"{nm}_unc"]=1-p.max(1)
pred["ensemble_std_maxprob"]=std_max; pred["ensemble_mean_pairwise_kl"]=kl_dis
vp_mk=vote_props(mk_votes)
for k in range(4): pred[f"vote_p{k+1}"]=vp_mk[:,k]
pred["vote_entropy"]=entropy(vp_mk); pred["majority_share"]=vp_mk.max(1); pred["majority_class"]=vp_mk.argmax(1)+1
pred.to_csv(f"{OUT}/marketed_family_predictions.csv",index=False)

# ---------- Combined analysis ----------
print("name model...",flush=True)
name_tr=df.product_name.fillna("").values[tr]; name_ca=df.product_name.fillna("").values[ca]
_,Tn,(name_mk_p,name_gen_p)=fit_text(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=3,max_features=40000,sublinear_tf=True),
    name_tr,y[tr],name_ca,y[ca],mk.food.astype(str).values,gen.Foods.astype(str).values,cache_key="name")
all_votes=np.vstack([mk_votes,gen_votes]); vp_all=vote_props(all_votes); ent_all=entropy(vp_all)
list_ind=np.array([0]*120+[1]*111)
def combined_stats(proba,label):
    unc=1-proba.max(1); rows=[]
    r=metrics(proba,all_votes,f"{label}_combined_n231"); rows.append(r)
    r=metrics(proba[:120],mk_votes,f"{label}_marketed"); rows.append(r)
    r=metrics(proba[120:],gen_votes,f"{label}_generic"); rows.append(r)
    # partial rho: rank-residual after list dummy
    def resid(v):
        rv=rankdata(v); X=np.column_stack([np.ones(len(v)),list_ind])
        beta,*_=np.linalg.lstsq(X,rv,rcond=None); return rv-X@beta
    prho,pp=spearmanr(resid(unc),resid(ent_all))
    # list-stratified bootstrap: overall rho + mean within-list rho
    rng=np.random.default_rng(11); ov=[]; wi=[]
    for _ in range(2000):
        i1=rng.integers(0,120,120); i2=120+rng.integers(0,111,111); idx=np.concatenate([i1,i2])
        ov.append(spearmanr(unc[idx],ent_all[idx]).statistic)
        wi.append(np.mean([spearmanr(unc[i1],ent_all[i1]).statistic,spearmanr(unc[i2],ent_all[i2]).statistic]))
    rows.append({"label":f"{label}_partial_rho_list_adjusted","n":231,"rho":float(prho),"rho_p":float(pp),
        "rho_ci_lo":np.nan,"rho_ci_hi":np.nan})
    rows.append({"label":f"{label}_combined_stratified_bootstrap","n":231,"rho":float(spearmanr(unc,ent_all).statistic),
        "rho_ci_lo":float(np.quantile(ov,.025)),"rho_ci_hi":float(np.quantile(ov,.975)),
        "mean_within_rho":float(np.mean([spearmanr(unc[:120],ent_all[:120]).statistic,spearmanr(unc[120:],ent_all[120:]).statistic])),
        "mean_within_ci_lo":float(np.quantile(wi,.025)),"mean_within_ci_hi":float(np.quantile(wi,.975))})
    return rows
comb_rows=[]
comb_rows+=combined_stats(np.vstack([name_mk_p,name_gen_p]),"common_name_model")
comb_rows+=combined_stats(np.vstack([p12,name_gen_p]),"best_per_list_NONCOMMON_ingr_marketed_name_generic")
comb=pd.DataFrame(comb_rows); comb.to_csv(f"{OUT}/combined_braesco.csv",index=False)
print(comb[["label","n","rho","auc_disputed60"]].to_string(),flush=True)
sanity["name_generic_rho"]=float(comb[comb.label=="common_name_model_generic"].rho.iloc[0])
sanity["stage3_name_generic"]=0.44992058547805347

# class-stratified (common name + best-per-list)
strat_rows=[]
for score_label,proba in [("common_name",np.vstack([name_mk_p,name_gen_p])),
                          ("best_per_list_noncommon",np.vstack([p12,name_gen_p]))]:
    unc=1-proba.max(1)
    for lst,sl in [("marketed",slice(0,120)),("generic",slice(120,231)),("combined",slice(0,231))]:
        maj_all=np.concatenate([mk.most_common.values.astype(int),gen['Most common assignment'].values.astype(int)])
        maj_cls=maj_all[sl]  # provided most-common; differs from vote argmax for 2 generic foods
        for c in [1,2,3,4]:
            m=maj_cls==c; n=int(m.sum())
            if n==0: continue
            rho,pv=(spearmanr(unc[sl][m],ent_all[sl][m]) if n>=10 else (np.nan,np.nan))
            strat_rows.append({"score":score_label,"list":lst,"majority_class":c,"n":n,
              "mean_uncertainty":float(unc[sl][m].mean()),"mean_vote_entropy":float(ent_all[sl][m].mean()),
              "mean_majority_share":float(vp_all[sl][m].max(1).mean()),
              "rho_within_stratum":float(rho) if rho==rho else np.nan,"rho_p":float(pv) if pv==pv else np.nan,
              "note":"descriptive only, n<10" if n<10 else ("small-n caution" if n<20 else "")})
pd.DataFrame(strat_rows).to_csv(f"{OUT}/class_stratified.csv",index=False)

# vote-share NOVA1/2 marketed
vs_rows=[]; share_rows=[]
for k,cls in [(0,"NOVA1"),(1,"NOVA2")]:
    s=vp_mk[:,k]
    vs_rows.append({"class":cls,"mean_share":s.mean(),"median_share":np.median(s),"max_share":s.max(),
      "q75":np.quantile(s,.75),"q90":np.quantile(s,.90),"n_share_gt0":int((s>0).sum()),
      "n_ge10pct":int((s>=0.10).sum()),"n_ge25pct":int((s>=0.25).sum()),"n_ge50pct":int((s>=0.50).sum())})
    for i in np.where(s>=0.10)[0]:
        share_rows.append({"class":cls,"food":mk.food[i],"vote_share":s[i],"votes":mk_votes[i,k],
          "majority_class":int(vp_mk[i].argmax()+1),"majority_share":vp_mk[i].max(),
          "model_p_class_word12":p12[i,k],"model_unc_word12":1-p12[i].max()})
pd.DataFrame(vs_rows).to_csv(f"{OUT}/nova12_vote_share_summary_marketed.csv",index=False)
pd.DataFrame(share_rows).sort_values(["class","vote_share"],ascending=[True,False]).to_csv(f"{OUT}/nova12_foods_ge10pct_marketed.csv",index=False)
corr_rows=[]
for k,cls in [(0,"NOVA1"),(1,"NOVA2"),(2,"NOVA3"),(3,"NOVA4")]:
    for nm,p in [("word12",p12),("marker",families["marker_lr"]),("name",name_mk_p)]:
        rho,pv=spearmanr(p[:,k],vp_mk[:,k]); r,pp=pearsonr(p[:,k],vp_mk[:,k])
        corr_rows.append({"class":cls,"model":nm,"spearman_modelp_vs_voteshare":rho,"spearman_p":pv,
          "pearson":r,"mean_model_p":p[:,k].mean(),"mean_vote_share":vp_mk[:,k].mean()})
# generic NOVA1/2 vote shares too (scope)
for k,cls in [(0,"NOVA1"),(1,"NOVA2")]:
    s=vote_props(gen_votes)[:,k]
    corr_rows.append({"class":cls+"_generic_voteshare_only","model":"name","mean_vote_share":s.mean(),
      "spearman_modelp_vs_voteshare":spearmanr(name_gen_p[:,k],s).statistic,
      "mean_model_p":name_gen_p[:,k].mean()})
pd.DataFrame(corr_rows).to_csv(f"{OUT}/modelp_vs_voteshare_corr.csv",index=False)

# nutrient uncertainty by strata / lists / source sensitivity
nut_rows=[]
strata=matches.match_stratum_off.values
for nm in nut_models:
    for src,key in [("OFFmatch","off_match"),("CIQUALmatch","ciq_match")]:
        proba=nut_models[nm][key]
        nut_rows.append({**metrics(proba[:120],mk_votes,f"{nm}_{src}_marketed"),"source":src})
        nut_rows.append({**metrics(proba[120:],gen_votes,f"{nm}_{src}_generic"),"source":src})
        nut_rows.append({**metrics(proba,all_votes,f"{nm}_{src}_combined"),"source":src})
        if src=="OFFmatch":
            for st in ["high","medium","low"]:
                m=strata==st
                if m.sum()>=10:
                    nut_rows.append({**metrics(proba[m],all_votes[m],f"{nm}_{src}_combined_stratum_{st}"),"source":src})
                mm=m.copy(); mm[120:]=False
                if mm.sum()>=10:
                    nut_rows.append({**metrics(proba[mm],all_votes[mm],f"{nm}_{src}_marketed_stratum_{st}"),"source":src})
            m=strata!="low"
            nut_rows.append({**metrics(proba[m],all_votes[m],f"{nm}_{src}_combined_highmedium"),"source":src})
pd.DataFrame(nut_rows).to_csv(f"{OUT}/nutrient_model_disagreement.csv",index=False)

# ---------- Robustness ----------
rob_rows=[]
primary={"word12_marketed":(p12,mk_votes),"marker_marketed":(families["marker_lr"],mk_votes),
 "name_marketed":(name_mk_p,mk_votes),"name_generic":(name_gen_p,gen_votes),
 "nutrient_hgb_offmatch_marketed":(nut_models["nutrient_hgb"]["off_match"][:120],mk_votes),
 "ensemble_marketed":(ens,mk_votes)}
for nm,(p,votes) in primary.items():
    vp=vote_props(votes); maj=vp.max(1); unc=1-p.max(1)
    for thr in [0.50,0.60,0.70]:
        d=(maj<thr).astype(int)
        rob_rows.append({"model":nm,"analysis":f"disputed_maj_lt{int(thr*100)}","n":len(unc),
          "disputed_n":int(d.sum()),"auc":float(roc_auc_score(d,unc)) if 0<d.sum()<len(d) else np.nan,
          "enrichment80":float(enrich(unc,d,0.80))})
    d=(maj<0.6).astype(int)
    for cov in [0.70,0.80,0.90]:
        rob_rows.append({"model":nm,"analysis":f"abstention_coverage_{int(cov*100)}","n":len(unc),
          "disputed_n":int(d.sum()),"enrichment":float(enrich(unc,d,cov)),
          "disputed_rate_abstained":float(d[np.argsort(-unc)[:int(round((1-cov)*len(unc)))]].mean())})
pd.DataFrame(rob_rows).to_csv(f"{OUT}/robustness_thresholds_coverage.csv",index=False)

CATS={
 "dairy":["yogurt","milk","custard","pudding","flan","mousse","fromage","cream","tiramisu","profiteroles","fermented","soy pudding","floating island"],
 "bread_bakery":["bread","brioche","croissant","croisssant","bun","toast","baguette","tortilla","muffin","cracker","melba","zwieback","flatbread","popcorn cakes"],
 "mixed_dish":["bourguignon","ham","rice","cassoulet","curry","brandade","hake","beans","lentil","gratin","tagine","parmentier","lasagna","moussaka","potato","chicken","casserole","spaghetti","ravioli","squid","risotto","cordon bleu","stuffed","trout","vegetable","endives","pork","poultry","zucchini","ratatouille","fritter"]}
cat_rows=[]; ent_mk=entropy(vp_mk); unc12=1-p12.max(1)
for cat,kws in CATS.items():
    m=np.array([any(k in f.lower() for k in kws) for f in mk.food])
    for scope,mask in [("within",m),("excluding",~m)]:
        rho,pv=spearmanr(unc12[mask],ent_mk[mask]) if mask.sum()>=10 else (np.nan,np.nan)
        d=(vp_mk[mask].max(1)<0.6).astype(int)
        cat_rows.append({"category":cat,"keywords":";".join(kws),"scope":scope,"n":int(mask.sum()),
          "rho_word12":float(rho) if rho==rho else np.nan,"rho_p":float(pv) if pv==pv else np.nan,
          "auc_disputed60":float(roc_auc_score(d,unc12[mask])) if 0<d.sum()<len(d) else np.nan,
          "disputed_n":int(d.sum())})
    cat_rows.append({"category":cat,"scope":"foods_in_category","n":int(m.sum()),
      "foods":"; ".join(mk.food[m])})
pd.DataFrame(cat_rows).to_csv(f"{OUT}/category_exclusion.csv",index=False)

# France vs non-France (single-country, intersect stage3 train/cal)
ct=df.countries_tags.fillna("")
fr_mask=(ct=="en:france").values
nonfr_mask=((~ct.str.contains(","))&(ct!="en:france")&(ct!="")).values
fr_rows=[]
for nm,mask in [("france_single",fr_mask),("nonfrance_single",nonfr_mask),("all_analytic",np.ones(len(df),bool))]:
    tr_m=np.intersect1d(tr,np.where(mask)[0]); ca_m=np.intersect1d(ca,np.where(mask)[0])
    if nm=="all_analytic":
        p,T=p12,T12
        r=metrics(p,mk_votes,f"ingredient_word12_{nm}")
        r.update({"train_n":len(tr_m),"cal_n":len(ca_m),"temperature":T,"train_class_counts":json.dumps({int(k+1):int(v) for k,v in zip(*np.unique(y[tr_m],return_counts=True))})})
        fr_rows.append(r); continue
    _,T,(p,)=fit_text(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True),
        df.ingredients_text.fillna("").values[tr_m],y[tr_m],df.ingredients_text.fillna("").values[ca_m],y[ca_m],mk_ing,cache_key=f"country_{nm}")
    r=metrics(p,mk_votes,f"ingredient_word12_{nm}")
    r.update({"train_n":len(tr_m),"cal_n":len(ca_m),"temperature":T,
      "train_class_counts":json.dumps({int(k+1):int(v) for k,v in zip(*np.unique(y[tr_m],return_counts=True))})})
    fr_rows.append(r); print(nm,len(tr_m),round(r["rho"],3),flush=True)
pd.DataFrame(fr_rows).to_csv(f"{OUT}/france_vs_nonfrance.csv",index=False)

# seed stability
seed_rows=[]
for seed in [42,1,2,3,4]:
    tr_s,ca_s,te_s=group_split(df.family_id.values,seed=seed)
    if seed==42:
        p,T=p12,T12
        r=metrics(p,mk_votes,f"word12_family_seed{seed}",boot=1000)
        r.update({"seed":seed,"train_n":len(tr_s),"cal_n":len(ca_s),"temperature":T}); seed_rows.append(r); continue
    _,T,(p,)=fit_text(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True),
        df.ingredients_text.fillna("").values[tr_s],y[tr_s],df.ingredients_text.fillna("").values[ca_s],y[ca_s],mk_ing,cache_key=f"seed{seed}")
    r=metrics(p,mk_votes,f"word12_family_seed{seed}",boot=1000)
    r.update({"seed":seed,"train_n":len(tr_s),"cal_n":len(ca_s),"temperature":T})
    seed_rows.append(r); print("seed",seed,round(r["rho"],3),flush=True)
seed_df=pd.DataFrame(seed_rows); seed_df.to_csv(f"{OUT}/seed_stability.csv",index=False)

json.dump({"sanity_vs_stage3":sanity,"ciqual_panel_map":{k:v for k,v in ciq_map.items()},
  "nutrient_models":{k:{"temperature":v["T"],"off_test_macro_f1":v["off_test_macro_f1"]} for k,v in nut_models.items()},
  "svd_explained_variance_ratio_sum":float(svd.explained_variance_ratio_.sum()),
  "seed_rho_mean":float(seed_df.rho.mean()),"seed_rho_sd":float(seed_df.rho.std()),
  "seed_rho_min":float(seed_df.rho.min()),"seed_rho_max":float(seed_df.rho.max())},
  open(f"{OUT}/summary.json","w"),indent=1)
print("DONE",sanity,flush=True)
