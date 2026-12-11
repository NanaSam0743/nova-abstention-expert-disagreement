import os, pandas as pd, numpy as np, json, itertools, time, warnings, hashlib
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from joblib import Parallel, delayed

base=os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "replication") + "/"
df=pd.read_csv(base+"analytical_2484.csv",low_memory=False)
nut=list(df.columns[2:101])  # manual merge: Food_code, manual_nova, then 99 nutrients? verify below
# safer: nutrients are columns before Food_code in train part; reconstruct from train file header
train_head=pd.read_csv(os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "data_inspection/FNDDS_2009-10_Training_Data.csv"),nrows=1)
nut=list(train_head.columns[:99])
assert len(nut)==99 and all(c in df.columns for c in nut), nut[:3]
X=df[nut].to_numpy(float); y=df["manual_nova"].to_numpy(int)
groups=pd.util.hash_pandas_object(df[nut],index=False).to_numpy()
print("X",X.shape,"classes",np.bincount(y),"unique profiles",len(np.unique(groups)),flush=True)

def make(model,cfg,seed):
    if model=="LR": return make_pipeline(StandardScaler(),LogisticRegression(C=cfg["C"],class_weight="balanced",max_iter=1000))
    if model=="SVM": return make_pipeline(StandardScaler(),SVC(C=cfg["C"],gamma=cfg["gamma"],class_weight="balanced"))
    if model=="RF": return RandomForestClassifier(n_estimators=300,max_depth=cfg["depth"],min_samples_leaf=cfg["minleaf"],class_weight="balanced_subsample",random_state=seed,n_jobs=1)
    if model=="HGB": return HistGradientBoostingClassifier(learning_rate=cfg["lr"],max_leaf_nodes=cfg["leaves"],min_samples_leaf=cfg["minleaf"],class_weight="balanced",random_state=seed)
    if model=="PRIOR": return DummyClassifier(strategy="prior")
    if model=="LGBM_OURS": return lgb.LGBMClassifier(n_estimators=600,learning_rate=0.04,num_leaves=127,min_child_samples=20,random_state=seed,n_jobs=-1,verbose=-1)
    raise ValueError(model)

grids={
 "LR":[{"C":c} for c in [0.1,1,10]],
 "SVM":[{"C":c,"gamma":g} for c in [1,5,10] for g in ["scale",0.01]],
 "RF":[{"depth":d,"minleaf":m} for d in [None,16] for m in [1,3,6]],
 "HGB":[{"lr":lr,"leaves":lv,"minleaf":m} for lr in [0.05,0.10] for lv in [15,31] for m in [10,25]],
 "PRIOR":[{}],
}

def inner_select(model,Xtr,ytr,gtr,seed):
    inner=StratifiedGroupKFold(3,shuffle=True,random_state=seed)
    splits=list(inner.split(Xtr,ytr,gtr))
    def eval_cfg(cfg):
        scores=[]
        for itr,ite in splits:
            est=make(model,cfg,seed); est.fit(Xtr[itr],ytr[itr])
            scores.append(f1_score(ytr[ite],est.predict(Xtr[ite]),average="macro"))
        return float(np.mean(scores)),cfg,scores
    results=Parallel(n_jobs=4)(delayed(eval_cfg)(cfg) for cfg in grids[model])
    return max(results,key=lambda r:r[0])

def temperature_fit(proba,ytrue):
    # proba columns classes 1..4
    def nll(logT):
        p=softmax(np.log(np.clip(proba,1e-12,1))/np.exp(logT),axis=1)
        return log_loss(ytrue,p,labels=[1,2,3,4])
    r=minimize_scalar(nll,bounds=(-2,2),method="bounded")
    return float(np.exp(r.x))

rows=[]; preds=[]
seed_sets={"primary_seed20260803":[20260803,20260804,20260805],"sensitivity_012":[0,1,2],"sensitivity_424344":[42,43,44]}
for setname,seeds in seed_sets.items():
  for seed in seeds:
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for fold,(tr,te) in enumerate(outer.split(X,y,groups)):
        t0=time.time()
        for model in (["RF","HGB"] if setname=="sensitivity_424344" else ["LR","SVM","RF","HGB","PRIOR"]):
            best_macro,cfg,inner_scores=inner_select(model,X[tr],y[tr],groups[tr],seed)
            est=make(model,cfg,seed); est.fit(X[tr],y[tr]); pred=est.predict(X[te])
            rows.append(dict(seed_set=setname,seed=seed,fold=fold,model=model,cfg=json.dumps(cfg),inner_macro=best_macro,
                accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average="macro"),
                **{f"f1_nova{k}":f1_score(y[te],pred,labels=[k],average="macro",zero_division=0) for k in [1,2,3,4]},
                n_test=len(te)))
            preds.append(pd.DataFrame(dict(seed_set=setname,seed=seed,fold=fold,model=model,idx=te,food_code=df.Food_code.to_numpy()[te],y_true=y[te],y_pred=pred)))
        # ours: full-train LGBM + calibrated selective via inner grouped cal split
        est=make("LGBM_OURS",{},seed); est.fit(X[tr],y[tr]); pred=est.predict(X[te])
        rows.append(dict(seed_set=setname,seed=seed,fold=fold,model="LGBM_OURS_FULL",cfg="n600 lr0.04 leaves127 msl20",inner_macro=np.nan,
            accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average="macro"),
            **{f"f1_nova{k}":f1_score(y[te],pred,labels=[k],average="macro",zero_division=0) for k in [1,2,3,4]},n_test=len(te)))
        preds.append(pd.DataFrame(dict(seed_set=setname,seed=seed,fold=fold,model="LGBM_OURS_FULL",idx=te,food_code=df.Food_code.to_numpy()[te],y_true=y[te],y_pred=pred)))
        # cal split: 1 fold of 5-fold grouped on train as calibration (~20%)
        cal_cv=StratifiedGroupKFold(5,shuffle=True,random_state=seed+1000)
        subtr,cal=next(cal_cv.split(X[tr],y[tr],groups[tr]))
        est2=make("LGBM_OURS",{},seed); est2.fit(X[tr][subtr],y[tr][subtr])
        pcal=est2.predict_proba(X[tr][cal]); T=temperature_fit(pcal,y[tr][cal])
        pcal_s=softmax(np.log(np.clip(pcal,1e-12,1))/T,axis=1)
        pte=softmax(np.log(np.clip(est2.predict_proba(X[te]),1e-12,1))/T,axis=1)
        pred2=np.array([1,2,3,4])[pte.argmax(1)]; conf=pte.max(1)
        # ECE
        bins=np.linspace(0,1,11); ece=0.0
        for b in range(10):
            m=(conf>bins[b])&(conf<=bins[b+1]) if b else (conf>=bins[b])&(conf<=bins[b+1])
            if m.sum(): ece+=m.mean()*abs((pred2[m]==y[te][m]).mean()-conf[m].mean())
        rec=dict(seed_set=setname,seed=seed,fold=fold,model="LGBM_OURS_CAL",cfg=f"T={T:.3f}",inner_macro=np.nan,
            accuracy=accuracy_score(y[te],pred2),macro_f1=f1_score(y[te],pred2,average="macro"),ece=ece,
            **{f"f1_nova{k}":f1_score(y[te],pred2,labels=[k],average="macro",zero_division=0) for k in [1,2,3,4]},n_test=len(te))
        for cov in [0.9,0.8,0.7]:
            thr=np.quantile(pcal_s.max(1),1-cov); keep=conf>=thr
            rec[f"sel_macro_{int(cov*100)}"]=f1_score(y[te][keep],pred2[keep],average="macro") if keep.sum()>10 else np.nan
            rec[f"sel_acc_{int(cov*100)}"]=accuracy_score(y[te][keep],pred2[keep]) if keep.sum() else np.nan
            rec[f"coverage_{int(cov*100)}"]=float(keep.mean())
        rows.append(rec)
        preds.append(pd.DataFrame(dict(seed_set=setname,seed=seed,fold=fold,model="LGBM_OURS_CAL",idx=te,food_code=df.Food_code.to_numpy()[te],y_true=y[te],y_pred=pred2,conf=conf)))
        print(setname,seed,fold,"done",round(time.time()-t0,1),"s",flush=True)
        pd.DataFrame(rows).to_csv(base+"replication_fold_results.csv",index=False)

res=pd.DataFrame(rows); res.to_csv(base+"replication_fold_results.csv",index=False)
pd.concat(preds).to_csv(base+"replication_predictions.csv",index=False)
summ=res.groupby(["seed_set","model"]).agg(acc_mean=("accuracy","mean"),acc_sd=("accuracy","std"),macro_mean=("macro_f1","mean"),macro_sd=("macro_f1","std"),
    macro_min=("macro_f1","min"),macro_max=("macro_f1","max"),f1_nova2=("f1_nova2","mean"),f1_nova4=("f1_nova4","mean"),folds=("fold","count")).reset_index()
summ.to_csv(base+"replication_summary.csv",index=False)
print(summ.to_string())
# first repetition confusion HGB/RF primary seed0 pooled
pr=pd.concat(preds)
for model in ["HGB","RF"]:
    sub=pr[(pr.seed_set=="primary_seed20260803")&(pr.seed==20260803)&(pr.model==model)]
    print(model,"seed0 pooled acc",accuracy_score(sub.y_true,sub.y_pred),"macro",f1_score(sub.y_true,sub.y_pred,average="macro"))
    print(confusion_matrix(sub.y_true,sub.y_pred,labels=[1,2,3,4]))
# corrected paired comparison HGB vs RF primary
piv=res[res.seed_set=="primary_seed20260803"].pivot_table(index=["seed","fold"],columns="model",values="macro_f1")
for a,b in [("HGB","RF"),("LGBM_OURS_FULL","HGB"),("LGBM_OURS_CAL","HGB")]:
    d=(piv[a]-piv[b]).to_numpy(); k=len(d); # Nadeau-Bengio correction approx ntest/ntrain=0.25
    var=d.var(ddof=1)*(1/k+0.25); t=d.mean()/np.sqrt(var)
    from scipy import stats
    print(a,"vs",b,"mean diff",d.mean(),"corrected t",t,"p",2*stats.t.sf(abs(t),k-1),"fold wins",int((d>0).sum()),"/",k)
print("DONE")
