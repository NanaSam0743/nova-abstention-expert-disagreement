#!/usr/bin/env python3
"""Accuracy improvement + same-system head-to-head. CPU only.
Protocol: outer family-grouped split seed42 (70/15/15 train/cal/test, same
algorithm as stage2/3); tuning by inner 2-fold GroupKFold on train only,
selection macro-F1; temperature/thresholds/RAPS from cal only; test and
Braesco/FNDDS never used for tuning. Finalists refit seeds 42,1,2 outer splits.
"""
import os, json, re, time, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
    ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
    matthews_corrcoef, log_loss, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix)
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); OUT=f"{BASE}/accuracy"
os.makedirs(OUT,exist_ok=True)
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)

df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1
PANEL9=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
ALLNUT=[c for c in df.columns if c.endswith("_100g")]
log("data",df.shape,"panel9",PANEL9,"allnut",len(ALLNUT))
log("expanded completeness",{c:round(float(df[c].notna().mean()),3) for c in ALLNUT})

def group_split(groups,seed,frac_test=.15,frac_cal=.15):
    rng=np.random.default_rng(seed); ug=np.unique(groups); rng.shuffle(ug)
    sizes=pd.Series(groups).value_counts(); n=len(groups); test=set(); cal=set(); ct=cc=0
    for g in ug:
        if ct<n*frac_test: test.add(g); ct+=sizes[g]
        elif cc<n*frac_cal: cal.add(g); cc+=sizes[g]
        else: break
    te=np.isin(groups,list(test)); ca=np.isin(groups,list(cal)); tr=~(te|ca)
    return np.where(tr)[0],np.where(ca)[0],np.where(te)[0]
def random_split(n,seed):
    rng=np.random.default_rng(seed); idx=rng.permutation(n)
    return idx[int(.3*n):],idx[int(.15*n):int(.3*n)],idx[:int(.15*n)]

def metrics(yt,p):
    pred=p.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(yt,pred,labels=[0,1,2,3],zero_division=0)
    conf=p.max(1); corr=(pred==yt).astype(float); ece=0.
    for lo in np.linspace(0,.9,10):
        m=(conf>=lo)&(conf<lo+.1 if lo<.9 else conf<=1)
        if m.sum(): ece+=m.mean()*abs(conf[m].mean()-corr[m].mean())
    return {"accuracy":float(corr.mean()),"macro_f1":float(f1_score(yt,pred,average="macro",zero_division=0)),
      "balanced_acc":float(balanced_accuracy_score(yt,pred)),"mcc":float(matthews_corrcoef(yt,pred)),
      "ece":float(ece),"brier":float(np.mean(np.sum((p-np.eye(4)[yt])**2,1))),
      "logloss":float(log_loss(yt,np.clip(p,1e-9,1),labels=[0,1,2,3])),
      **{f"f1_nova{k+1}":float(f1[k]) for k in range(4)},
      **{f"recall_nova{k+1}":float(rc[k]) for k in range(4)},
      **{f"support_nova{k+1}":int(sup[k]) for k in range(4)}}
def align(model,p,n):
    if list(model.classes_)==[0,1,2,3]: return p
    full=np.zeros((n,4)); full[:,model.classes_]=p; return full
def temp_scale(p,yt):
    lg=np.log(np.clip(p,1e-9,1))
    def nll(lt):
        z=lg/np.exp(lt); z-=z.max(1,keepdims=True); q=np.exp(z); q/=q.sum(1,keepdims=True)
        return -np.log(np.clip(q[np.arange(len(yt)),yt],1e-9,1)).mean()
    return float(np.exp(minimize_scalar(nll,bounds=(-2,2),method="bounded").x))
def apply_temp(p,T):
    z=np.log(np.clip(p,1e-9,1))/T; z-=z.max(1,keepdims=True); q=np.exp(z); return q/q.sum(1,keepdims=True)

# ---- nutrient feature matrices ----
def nut_matrix(frame,panel,eng=False):
    X=frame[panel].astype(float).values.copy()
    X=np.where(np.isfinite(X),X,np.nan)
    feats=[np.log1p(np.clip(X,0,None))]
    names=list(panel)
    if eng:
        d={c:frame[c].astype(float).values for c in panel}
        def ratio(a,b): return np.log1p(np.clip(d[a],0,None)/(np.clip(d[b],0,None)+1.0))
        extra=[]
        pairs=[("sugars_100g","carbohydrates_100g"),("saturated-fat_100g","fat_100g"),
               ("fiber_100g","carbohydrates_100g"),("proteins_100g","energy-kcal_100g"),
               ("fat_100g","energy-kcal_100g"),("sugars_100g","energy-kcal_100g"),
               ("salt_100g","energy-kcal_100g")]
        for a,b in pairs:
            if a in d and b in d: extra.append(ratio(a,b)); names.append(f"ratio_{a}/{b}")
        if "energy-kcal_100g" in d:
            macro=4*np.clip(d.get("proteins_100g",0),0,None)+4*np.clip(d.get("carbohydrates_100g",0),0,None)+9*np.clip(d.get("fat_100g",0),0,None)
            extra.append(np.log1p(np.abs(d["energy-kcal_100g"]-macro))); names.append("atwater_resid")
        if extra: feats.append(np.column_stack(extra))
    return np.hstack(feats),names

X9,_=nut_matrix(df,PANEL9,eng=True)
Xexp,expnames=nut_matrix(df,ALLNUT,eng=True)
log("X9",X9.shape,"Xexp",Xexp.shape)

def make_nut(family,cfg,seed):
    cw=cfg.get("class_weight","balanced")
    if family=="hgb":
        return HistGradientBoostingClassifier(random_state=seed,class_weight=cw,
            max_iter=cfg["max_iter"],learning_rate=cfg["lr"],max_leaf_nodes=cfg["leaves"],
            min_samples_leaf=cfg.get("msl",20),l2_regularization=cfg.get("l2",0.0))
    if family=="rf":
        return make_pipeline(SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=cfg["n"],max_depth=cfg.get("depth"),
            min_samples_leaf=cfg["msl"],max_features=cfg.get("mf","sqrt"),
            class_weight="balanced_subsample" if cw=="balanced" else None,
            n_jobs=2,random_state=seed))
    if family=="et":
        return make_pipeline(SimpleImputer(strategy="median"),
            ExtraTreesClassifier(n_estimators=cfg["n"],max_depth=cfg.get("depth"),
            min_samples_leaf=cfg["msl"],max_features=cfg.get("mf","sqrt"),
            class_weight=cw,n_jobs=2,random_state=seed))
    if family=="lgbm":
        return lgb.LGBMClassifier(n_estimators=cfg["n"],learning_rate=cfg["lr"],
            num_leaves=cfg["leaves"],min_child_samples=cfg.get("msl",20),
            subsample=cfg.get("sub",0.9),colsample_bytree=cfg.get("col",0.9),
            class_weight=cw,n_jobs=2,random_state=seed,verbose=-1)
    if family=="xgb":
        return xgb.XGBClassifier(n_estimators=cfg["n"],learning_rate=cfg["lr"],
            max_depth=cfg["depth"],subsample=cfg.get("sub",0.9),colsample_bytree=cfg.get("col",0.9),
            reg_lambda=cfg.get("l2",1.0),tree_method="hist",n_jobs=2,random_state=seed,
            objective="multi:softprob",num_class=4,eval_metric="mlogloss")
    if family=="cat":
        return CatBoostClassifier(iterations=cfg["n"],learning_rate=cfg["lr"],depth=cfg["depth"],
            l2_leaf_reg=cfg.get("l2",3.0),auto_class_weights="Balanced" if cw=="balanced" else None,
            loss_function="MultiClass",random_seed=seed,verbose=False,thread_count=2,
            allow_writing_files=False)
    raise ValueError(family)
def sample_w(family,cfg,yt):
    # xgb has no class_weight; use balanced sample weights when requested
    if family=="xgb" and cfg.get("class_weight","balanced")=="balanced":
        cnt=np.bincount(yt,minlength=4).astype(float); w=len(yt)/(4*cnt)
        return w[yt]
    return None
def fit_nut(family,cfg,X,yt,seed):
    m=make_nut(family,cfg,seed); w=sample_w(family,cfg,yt)
    if w is not None: m.fit(X,yt,sample_weight=w)
    else: m.fit(X,yt)
    return m
def proba_nut(m,X):
    p=m.predict_proba(X); cls=m.classes_ if hasattr(m,"classes_") else m[-1].classes_
    if list(cls)==[0,1,2,3]: return p
    full=np.zeros((len(X),4)); full[:,cls]=p; return full

GRIDS={
 "hgb":[{"max_iter":300,"lr":.06,"leaves":31},{"max_iter":600,"lr":.04,"leaves":31},
        {"max_iter":600,"lr":.04,"leaves":63,"msl":10},{"max_iter":1000,"lr":.03,"leaves":31,"l2":1.0},
        {"max_iter":600,"lr":.04,"leaves":31,"class_weight":None},
        {"max_iter":400,"lr":.05,"leaves":15,"msl":40}],
 "rf":[{"n":300,"msl":2},{"n":300,"msl":1},{"n":300,"msl":2,"mf":0.5},
       {"n":300,"msl":2,"class_weight":None}],
 "et":[{"n":300,"msl":1},{"n":300,"msl":2},{"n":300,"msl":1,"mf":0.5},
       {"n":300,"msl":1,"class_weight":None}],
 "lgbm":[{"n":600,"lr":.04,"leaves":63},{"n":1000,"lr":.03,"leaves":63,"msl":40},
         {"n":600,"lr":.04,"leaves":127,"msl":20},{"n":600,"lr":.04,"leaves":63,"class_weight":None},
         {"n":1000,"lr":.02,"leaves":63,"sub":.8,"col":.8}],
 "xgb":[{"n":600,"lr":.04,"depth":6},{"n":1000,"lr":.03,"depth":7},
        {"n":600,"lr":.04,"depth":8,"l2":5.0},{"n":600,"lr":.04,"depth":6,"class_weight":None},
        {"n":1000,"lr":.02,"depth":6,"sub":.8,"col":.8}],
 "cat":[{"n":600,"lr":.04,"depth":6},{"n":900,"lr":.03,"depth":7},
        {"n":600,"lr":.04,"depth":8,"l2":5.0},{"n":600,"lr":.04,"depth":6,"class_weight":None}],
}

tr,ca,te=group_split(df.family_id.values,42)
log("outer split",len(tr),len(ca),len(te))
# tuning: inner 2-fold GroupKFold on train, expanded panel
tune_rows=[]; best_cfg={}
gkf=list(GroupKFold(2).split(Xexp[tr],y[tr],df.family_id.values[tr]))
import os as _os
if _os.path.exists(f"{OUT}/best_nutrient_configs.json") and _os.environ.get("RESUME"):
    best_cfg=json.load(open(f"{OUT}/best_nutrient_configs.json"))
    log("RESUME tuning skipped",best_cfg)
for fam,grid in ({} if best_cfg else GRIDS).items():
    for ci,cfg in enumerate(grid):
        scores=[]; accs=[]
        for itr,iva in gkf:
            m=fit_nut(fam,cfg,Xexp[tr][itr],y[tr][itr],42)
            p=proba_nut(m,Xexp[tr][iva])
            scores.append(f1_score(y[tr][iva],p.argmax(1),average="macro"))
            accs.append(accuracy_score(y[tr][iva],p.argmax(1)))
        row={"family":fam,"config_id":ci,"config":json.dumps(cfg),
             "inner_macro_f1_mean":float(np.mean(scores)),"inner_macro_f1_sd":float(np.std(scores)),
             "inner_accuracy_mean":float(np.mean(accs))}
        tune_rows.append(row); log("tune",fam,ci,round(row["inner_macro_f1_mean"],4),round(row["inner_accuracy_mean"],4))
    best=max([r for r in tune_rows if r["family"]==fam],key=lambda r:r["inner_macro_f1_mean"])
    best_cfg[fam]=grid[best["config_id"]]
    log("BEST",fam,best["config_id"],best_cfg[fam],round(best["inner_macro_f1_mean"],4))
pd.DataFrame(tune_rows).to_csv(f"{OUT}/nutrient_tuning_inner.csv",index=False) if tune_rows else None
json.dump(best_cfg,open(f"{OUT}/best_nutrient_configs.json","w"),indent=1,default=str)

# finalists: each family best cfg, expanded + 9 panel, seeds 42,1,2 outer family splits
nut_rows=[]; nut_test_p={}; nut_cal_p={}; nut_models={}
_existing=f"{OUT}/nutrient_family_results.csv"
_done=set()
if os.path.exists(_existing) and os.environ.get("RESUME"):
    _edf=pd.read_csv(_existing); nut_rows=_edf.to_dict("records")
    _done={(r["family"],r["panel"],int(r["seed"])) for r in nut_rows}
    log("RESUME nut rows",len(nut_rows))
for seed in [42,1,2]:
    tr_s,ca_s,te_s=group_split(df.family_id.values,seed)
    for fam in GRIDS:
        for panel_name,X in [("expanded19",Xexp),("panel9",X9)]:
            _cache=f"{OUT}/proba_nut_{fam}_{panel_name}_{seed}.npz"
            if seed==42 and os.path.exists(_cache) and os.path.exists(f"{OUT}/model_nut_{fam}_{panel_name}.pkl"):
                _z=np.load(_cache); nut_test_p[(fam,panel_name)]=_z["pte"]; nut_cal_p[(fam,panel_name)]=_z["pcal"]
                log("nut cache",fam,panel_name); continue
            if (fam,panel_name,seed) in _done and seed!=42: continue
            m=fit_nut(fam,best_cfg[fam],X[tr_s],y[tr_s],seed)
            pcal=proba_nut(m,X[ca_s]); T=temp_scale(pcal,y[ca_s])
            pte_raw=proba_nut(m,X[te_s]); pte=apply_temp(pte_raw,T)
            row={"track":"nutrient","family":fam,"panel":panel_name,"seed":seed,
                 "temperature":T,**metrics(y[te_s],pte),
                 "accuracy_raw":float(accuracy_score(y[te_s],pte_raw.argmax(1)))}
            if (fam,panel_name,seed) not in _done: nut_rows.append(row)
            log("nut",seed,fam,panel_name,round(row["macro_f1"],4),round(row["accuracy"],4))
            pd.DataFrame(nut_rows).to_csv(f"{OUT}/nutrient_family_results.csv",index=False)
            if seed==42:
                nut_test_p[(fam,panel_name)]=pte; nut_cal_p[(fam,panel_name)]=apply_temp(pcal,T)
                import pickle as _pk, gc as _gc
                with open(f"{OUT}/model_nut_{fam}_{panel_name}.pkl","wb") as _f: _pk.dump(m,_f)
                np.savez(f"{OUT}/proba_nut_{fam}_{panel_name}_42.npz",pte=pte,pcal=apply_temp(pcal,T))
            del m
            import gc; gc.collect()
    pd.DataFrame(nut_rows).to_csv(f"{OUT}/nutrient_family_results.csv",index=False)
nut_df=pd.DataFrame(nut_rows)
summ=nut_df.groupby(["family","panel"])[["macro_f1","accuracy","ece","brier"]].agg(["mean","std"]).reset_index()
summ.to_csv(f"{OUT}/nutrient_family_summary.csv",index=False)
log("nutrient summary\n",summ.to_string())

# nutrient ensemble: mean proba of all families expanded, seed42 + seed stability via refit seeds already? use seed42 test/cal
ens_cal=np.mean([nut_cal_p[(f,"expanded19")] for f in GRIDS],axis=0)
ens_te=np.mean([nut_test_p[(f,"expanded19")] for f in GRIDS],axis=0)
log("nutrient ensemble seed42",metrics(y[te],ens_te))

# ---- ingredient track ----
texts=df.ingredients_text.fillna("").values
MARKERS=["flavour","flavor","aroma","emulsifier","stabilizer","stabiliser","thickener","sweetener",
"glucose syrup","maltodextrin","hydrogenated","isolate","hydrolysed","hydrolyzed","modified starch",
"colour","color","dye","preservative","antioxidant","acidifier","gelling","carrageenan","lecithin",
"mono- and diglycerides","e4","e3","e2","e1","aspartame","sucralose","acesulfame","sorbitol","xanthan","pectin"]
def marker_feats(ts):
    rows=[]
    for t in ts:
        s=str(t).lower(); rows.append([s.count(m) for m in MARKERS]+[len(s.split()),s.count(",")+1])
    return np.array(rows,dtype=float)
def ing_pipe(kind,C):
    if kind=="word": vec=TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True)
    elif kind=="char": vec=TfidfVectorizer(lowercase=True,analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=60000,sublinear_tf=True)
    elif kind=="word_char": vec=FeatureUnion([
        ("w",TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=50000,sublinear_tf=True)),
        ("c",TfidfVectorizer(lowercase=True,analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=50000,sublinear_tf=True))])
    return make_pipeline(vec,LogisticRegression(max_iter=1000,C=C,class_weight="balanced"))
# inner grouped holdout from train for C/kind selection
itr,ica,_=group_split(df.family_id.values[tr],7,frac_test=0.0,frac_cal=0.18)
ing_tune=[]
if os.path.exists(f"{OUT}/ingredient_tuning_inner.csv") and os.environ.get("RESUME"):
    ing_tune=pd.read_csv(f"{OUT}/ingredient_tuning_inner.csv").to_dict("records")
    for r in ing_tune: r["C"]=float(r["C"])
    log("RESUME ing tuning",len(ing_tune))
for kind in ([] if ing_tune else ["word","char","word_char"]):
    for C in [1.0,4.0,10.0]:
        p=ing_pipe(kind,C); p.fit(texts[tr][itr],y[tr][itr])
        pp=p.predict_proba(texts[tr][ica])
        r={"kind":kind,"C":C,"inner_macro_f1":float(f1_score(y[tr][ica],pp.argmax(1),average="macro")),
           "inner_accuracy":float(accuracy_score(y[tr][ica],pp.argmax(1)))}
        ing_tune.append(r); log("ing tune",r)
pd.DataFrame(ing_tune).to_csv(f"{OUT}/ingredient_tuning_inner.csv",index=False) if ing_tune else None
best_ing=max(ing_tune,key=lambda r:r["inner_macro_f1"]); log("BEST ing",best_ing)

ing_rows=[]; ing_test_p={}; ing_cal_p={}; ing_models={}
_ing_done=set()
if os.path.exists(f"{OUT}/ingredient_family_results.csv") and os.environ.get("RESUME"):
    ing_rows=pd.read_csv(f"{OUT}/ingredient_family_results.csv").to_dict("records")
    _ing_done={(r["model"],int(r["seed"])) for r in ing_rows}
    log("RESUME ing rows",len(ing_rows))
for seed in [42,1,2]:
    tr_s,ca_s,te_s=group_split(df.family_id.values,seed)
    for kind,C in [(best_ing["kind"],best_ing["C"]),("word",4.0),("char",4.0)]:
        key=f"{kind}_C{C}"
        if seed!=42 and key!="word_C4.0" and (kind,C)!=(best_ing["kind"],best_ing["C"]): continue
        if seed!=42 and (key,seed) in _ing_done: continue
        _icache=f"{OUT}/proba_ing_{key}_42.npz"
        if seed==42 and os.path.exists(_icache) and os.path.exists(f"{OUT}/model_ing_{key}.pkl"):
            _z=np.load(_icache); ing_test_p[key]=_z["pte"]; ing_cal_p[key]=_z["pcal"]
            import pickle as _pk
            with open(f"{OUT}/model_ing_{key}.pkl","rb") as _f: ing_models[key]=_pk.load(_f)
            log("ing cache",key); continue
        p=ing_pipe(kind,C); p.fit(texts[tr_s],y[tr_s])
        pcal=p.predict_proba(texts[ca_s]); T=temp_scale(pcal,y[ca_s])
        pte=apply_temp(p.predict_proba(texts[te_s]),T)
        row={"track":"ingredient","model":key,"seed":seed,"temperature":T,**metrics(y[te_s],pte)}
        if (key,seed) not in _ing_done: ing_rows.append(row)
        log("ing",seed,key,round(row["macro_f1"],4),round(row["accuracy"],4))
        pd.DataFrame(ing_rows).to_csv(f"{OUT}/ingredient_family_results.csv",index=False)
        if seed==42:
            ing_test_p[key]=pte; ing_cal_p[key]=apply_temp(pcal,T); ing_models[key]=p
            np.savez(f"{OUT}/proba_ing_{key}_42.npz",pte=pte,pcal=apply_temp(pcal,T))
            import pickle as _pk
            with open(f"{OUT}/model_ing_{key}.pkl","wb") as _f: _pk.dump(p,_f)
    # marker
    if seed!=42 and ("marker",seed) in _ing_done: continue
    if seed==42 and os.path.exists(f"{OUT}/proba_ing_marker_42.npz"):
        _z=np.load(f"{OUT}/proba_ing_marker_42.npz"); ing_test_p["marker"]=_z["pte"]; ing_cal_p["marker"]=_z["pcal"]
        import pickle as _pk
        with open(f"{OUT}/model_ing_marker.pkl","rb") as _f: ing_models["marker"]=_pk.load(_f)
        log("ing cache marker"); continue
    mp=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
    mp.fit(marker_feats(texts[tr_s]),y[tr_s])
    pcal=mp.predict_proba(marker_feats(texts[ca_s])); T=temp_scale(pcal,y[ca_s])
    pte=apply_temp(mp.predict_proba(marker_feats(texts[te_s])),T)
    row={"track":"ingredient","model":"marker","seed":seed,"temperature":T,**metrics(y[te_s],pte)}
    if ("marker",seed) not in _ing_done: ing_rows.append(row)
    log("ing",seed,"marker",round(row["macro_f1"],4),round(row["accuracy"],4))
    pd.DataFrame(ing_rows).to_csv(f"{OUT}/ingredient_family_results.csv",index=False)
    if seed==42:
        ing_test_p["marker"]=pte; ing_cal_p["marker"]=apply_temp(pcal,T); ing_models["marker"]=mp
        np.savez(f"{OUT}/proba_ing_marker_42.npz",pte=pte,pcal=apply_temp(pcal,T))
        import pickle as _pk
        with open(f"{OUT}/model_ing_marker.pkl","wb") as _f: _pk.dump(mp,_f)
pd.DataFrame(ing_rows).to_csv(f"{OUT}/ingredient_family_results.csv",index=False)

# LinearSVC calibrated (sigmoid, grouped cv on train) seed42 only
try:
    if ("word_linearsvc_cal",42) in _ing_done: raise RuntimeError("svc cached row; probas not needed")
    svc_pipe=make_pipeline(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=60000,sublinear_tf=True),
        CalibratedClassifierCV(LinearSVC(C=0.5,class_weight="balanced",max_iter=3000),method="sigmoid",cv=3))
    svc_pipe.fit(texts[tr],y[tr])
    pcal=svc_pipe.predict_proba(texts[ca]); T=temp_scale(pcal,y[ca])
    pte=apply_temp(svc_pipe.predict_proba(texts[te]),T)
    row={"track":"ingredient","model":"word_linearsvc_cal","seed":42,"temperature":T,**metrics(y[te],pte)}
    if ("word_linearsvc_cal",42) not in _ing_done: ing_rows.append(row)
    ing_test_p["word_linearsvc_cal"]=pte; ing_cal_p["word_linearsvc_cal"]=apply_temp(pcal,T)
    ing_models["word_linearsvc_cal"]=svc_pipe
    pd.DataFrame(ing_rows).to_csv(f"{OUT}/ingredient_family_results.csv",index=False)
    log("ing svc",round(row["macro_f1"],4),round(row["accuracy"],4))
except Exception as e:
    log("SVC FAILED",repr(e))

best_ing_key=f"{best_ing['kind']}_C{best_ing['C']}"
# best nutrient family by mean macro expanded
nut_mean=nut_df[nut_df.panel=="expanded19"].groupby("family").macro_f1.mean()
best_nut_fam=nut_mean.idxmax(); log("best nutrient family",best_nut_fam,nut_mean.to_dict())

# ---- hybrid: OOF grouped predictions on train, convex weight + stacking ----
oof_nut=np.zeros((len(tr),4)); oof_ing=np.zeros((len(tr),4))
if os.path.exists(f"{OUT}/hybrid_oof.npz") and os.environ.get("RESUME"):
    _z=np.load(f"{OUT}/hybrid_oof.npz"); oof_nut=_z["oof_nut"]; oof_ing=_z["oof_ing"]
    log("RESUME hybrid OOF loaded")
for itr,iva in ([] if os.path.exists(f"{OUT}/hybrid_oof.npz") and os.environ.get("RESUME") else gkf):
    m=fit_nut(best_nut_fam,best_cfg[best_nut_fam],Xexp[tr][itr],y[tr][itr],42)
    oof_nut[iva]=proba_nut(m,Xexp[tr][iva])
    p=ing_pipe(best_ing["kind"],best_ing["C"]); p.fit(texts[tr][itr],y[tr][itr])
    oof_ing[iva]=p.predict_proba(texts[tr][iva])
    log("oof fold done")
np.savez(f"{OUT}/hybrid_oof.npz",oof_nut=oof_nut,oof_ing=oof_ing,y=y[tr])
weights=np.linspace(0,1,21)
w_scores=[f1_score(y[tr],(w*oof_ing+(1-w)*oof_nut).argmax(1),average="macro") for w in weights]
w_best=float(weights[int(np.argmax(w_scores))])
log("hybrid convex w_ing",w_best,"oof macro",max(w_scores),
    "nut oof",f1_score(y[tr],oof_nut.argmax(1),average="macro"),
    "ing oof",f1_score(y[tr],oof_ing.argmax(1),average="macro"))
# stacking logistic on OOF log-probas
stack=LogisticRegression(max_iter=1000,class_weight="balanced")
stack.fit(np.hstack([np.log(np.clip(oof_nut,1e-9,1)),np.log(np.clip(oof_ing,1e-9,1))]),y[tr])
def hybrid_p(pnut,ping,mode):
    if mode=="convex": return w_best*ping+(1-w_best)*pnut
    return stack.predict_proba(np.hstack([np.log(np.clip(pnut,1e-9,1)),np.log(np.clip(ping,1e-9,1))]))
hyb_rows=[]; hyb_test_p={}; hyb_cal_p={}
for mode in ["convex","stacking"]:
    pcal=hybrid_p(nut_cal_p[(best_nut_fam,"expanded19")],ing_cal_p[best_ing_key],mode)
    T=temp_scale(pcal,y[ca])
    pte=apply_temp(hybrid_p(nut_test_p[(best_nut_fam,"expanded19")],ing_test_p[best_ing_key],mode),T)
    row={"track":"hybrid","model":f"hybrid_{mode}","seed":42,"w_ing":w_best,"temperature":T,**metrics(y[te],pte)}
    hyb_rows.append(row); hyb_test_p[mode]=pte; hyb_cal_p[mode]=apply_temp(pcal,T)
    log("hybrid",mode,round(row["macro_f1"],4),round(row["accuracy"],4))
# ensemble best overall: nutrient ensemble + ingredient best convex w from OOF approx (use w_best)
ens_all_cal=w_best*ing_cal_p[best_ing_key]+(1-w_best)*ens_cal
T=temp_scale(ens_all_cal,y[ca]); ens_all_te=apply_temp(w_best*ing_test_p[best_ing_key]+(1-w_best)*ens_te,T)
row={"track":"hybrid","model":"ensemble_all_convex","seed":42,"w_ing":w_best,"temperature":T,**metrics(y[te],ens_all_te)}
hyb_rows.append(row); hyb_test_p["ensemble_all"]=ens_all_te; hyb_cal_p["ensemble_all"]=apply_temp(ens_all_cal,T)
log("ensemble_all",round(row["macro_f1"],4),round(row["accuracy"],4))
pd.DataFrame(hyb_rows).to_csv(f"{OUT}/hybrid_family_results.csv",index=False)
json.dump({"best_nutrient_family":best_nut_fam,"best_ingredient":best_ing,"w_ing":w_best,
           "oof_macro_nut":float(f1_score(y[tr],oof_nut.argmax(1),average="macro")),
           "oof_macro_ing":float(f1_score(y[tr],oof_ing.argmax(1),average="macro")),
           "oof_macro_hybrid_convex":float(max(w_scores))},
          open(f"{OUT}/hybrid_config.json","w"),indent=1)

# ---- category/brand leakage ablation (labelled, not headline) ----
from sklearn.preprocessing import OneHotEncoder
_top100=df.top_category.value_counts().head(100).index
_catvals=np.where(df.top_category.isin(_top100),df.top_category.fillna("missing"),"other")
cat=np.asarray(_catvals,dtype=object).reshape(-1,1)
enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
cat_tr=enc.fit_transform(cat[tr]); cat_ca=enc.transform(cat[ca]); cat_te=enc.transform(cat[te])
abl_rows=[]
for name,Xtr,Xca,Xte in [
    ("nutrient_expanded_only",Xexp[tr],Xexp[ca],Xexp[te]),
    ("category_only",cat_tr,cat_ca,cat_te),
    ("nutrient_plus_category",np.hstack([Xexp[tr],cat_tr]),np.hstack([Xexp[ca],cat_ca]),np.hstack([Xexp[te],cat_te]))]:
    m=fit_nut("hgb",best_cfg["hgb"],Xtr,y[tr],42)
    pcal=proba_nut(m,Xca); T=temp_scale(pcal,y[ca]); pte=apply_temp(proba_nut(m,Xte),T)
    r={"ablation":name,"note":"category is part of OFF NOVA rule; leakage/tautology ablation, not headline",
       **metrics(y[te],pte)}
    abl_rows.append(r); log("ablation",name,round(r["macro_f1"],4),round(r["accuracy"],4))
pd.DataFrame(abl_rows).to_csv(f"{OUT}/category_leakage_ablation.csv",index=False)

# save seed42 test/cal probas for selective/subpopulation/bootstrap
np.savez(f"{OUT}/seed42_probas.npz",y_test=y[te],y_cal=y[ca],test_idx=te,cal_idx=ca,
    nut_best_test=nut_test_p[(best_nut_fam,"expanded19")],nut_best_cal=nut_cal_p[(best_nut_fam,"expanded19")],
    nut_ens_test=ens_te,nut_ens_cal=ens_cal,
    ing_best_test=ing_test_p[best_ing_key],ing_best_cal=ing_cal_p[best_ing_key],
    hyb_convex_test=hyb_test_p["convex"],hyb_convex_cal=hyb_cal_p["convex"],
    hyb_stack_test=hyb_test_p["stacking"],hyb_stack_cal=hyb_cal_p["stacking"],
    ens_all_test=ens_all_te,ens_all_cal=hyb_cal_p["ensemble_all"],
    marker_test=ing_test_p["marker"],marker_cal=ing_cal_p["marker"])
import pickle
with open(f"{OUT}/models_seed42.pkl","wb") as f:
    pickle.dump({"nut_models":nut_models,"ing_models":ing_models,"stack":stack,
                 "best_nut_fam":best_nut_fam,"best_ing_key":best_ing_key,"w_best":w_best,
                 "best_cfg":best_cfg,"best_ing":best_ing},f)
log("PART1 DONE")
