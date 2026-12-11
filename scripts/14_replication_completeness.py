"""Replication completeness computations for Goren et al. 2026 (PMC13627070).
Refits saved per-fold configs (no new inner search for outer folds), full Table 3/4/5
metrics, Sec 2.6 Shapley, calibration, full-data refit +
5-fold full-data selection check, figures. All outputs labelled replication."""
import pandas as pd, numpy as np, json, itertools, warnings, os
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef, roc_auc_score,
    confusion_matrix, log_loss)
from scipy import stats

BASE=os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "replication") + "/"
OUT=BASE+"completeness/"; os.makedirs(OUT,exist_ok=True)
df=pd.read_csv(BASE+"analytical_2484.csv",low_memory=False)
train_head=pd.read_csv(os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "data_inspection/FNDDS_2009-10_Training_Data.csv"),nrows=1)
nut=list(train_head.columns[:99]); assert len(nut)==99
X=df[nut].to_numpy(float); y=df["manual_nova"].to_numpy(int)
groups=pd.util.hash_pandas_object(df[nut],index=False).to_numpy()
LAB=[1,2,3,4]
print("X",X.shape,"classes",[int((y==k).sum()) for k in LAB],"profiles",len(np.unique(groups)),flush=True)

def make(model,cfg,seed):
    if model=="LR": return make_pipeline(StandardScaler(),LogisticRegression(C=cfg["C"],class_weight="balanced",max_iter=1000))
    if model=="SVM": return make_pipeline(StandardScaler(),SVC(C=cfg["C"],gamma=cfg["gamma"],class_weight="balanced"))
    if model=="RF": return RandomForestClassifier(n_estimators=300,max_depth=cfg["depth"],min_samples_leaf=cfg["minleaf"],class_weight="balanced_subsample",random_state=seed,n_jobs=1)
    if model=="HGB": return HistGradientBoostingClassifier(learning_rate=cfg["lr"],max_leaf_nodes=cfg["leaves"],min_samples_leaf=cfg["minleaf"],class_weight="balanced",random_state=seed)
    if model=="PRIOR": return DummyClassifier(strategy="prior")
    raise ValueError(model)

def scores(est,Xte):
    """return pred, proba (classes 1-4), auc-score matrix"""
    pred=est.predict(Xte)
    if hasattr(est,"predict_proba"):
        p=est.predict_proba(Xte); cls=list(est.classes_); proba=np.zeros((len(Xte),4))
        for j,c in enumerate(cls): proba[:,LAB.index(c)]=p[:,j]
        return pred,proba,proba
    d=est.decision_function(Xte); cls=list(est.classes_); sc=np.zeros((len(Xte),4))
    for j,c in enumerate(cls): sc[:,LAB.index(c)]=d[:,j]
    return pred,None,sc

def fold_metrics(yte,pred,sc):
    yb=label_binarize(yte,classes=LAB)
    return dict(accuracy=accuracy_score(yte,pred),
        macro_f1=f1_score(yte,pred,average="macro"),
        weighted_f1=f1_score(yte,pred,average="weighted"),
        balanced_acc=balanced_accuracy_score(yte,pred),
        kappa=cohen_kappa_score(yte,pred), mcc=matthews_corrcoef(yte,pred),
        macro_auc=roc_auc_score(yb,sc,average="macro"),
        weighted_auc=roc_auc_score(yb,sc,average="weighted"),
        macro_precision=precision_score(yte,pred,average="macro",zero_division=0),
        macro_recall=recall_score(yte,pred,average="macro",zero_division=0))

folds=pd.read_csv(BASE+"replication_primary_fold_results.csv")
folds=folds[folds.model.isin(["LR","SVM","RF","HGB","PRIOR"])].copy()
rows=[]; oof={}  # (seed,model) -> dict idx->(y,pred,proba)
first_hgb_models=[]  # (fold,tr,te,est,cfg)
for seed in [20260803,20260804,20260805]:
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    splits=list(outer.split(X,y,groups))
    for fold,(tr,te) in enumerate(splits):
        for model in ["PRIOR","LR","SVM","RF","HGB"]:
            r=folds[(folds.seed==seed)&(folds.fold==fold)&(folds.model==model)]
            assert len(r)==1,(seed,fold,model)
            cfg=json.loads(r.iloc[0].cfg) if model!="PRIOR" else {}
            est=make(model,cfg,seed); est.fit(X[tr],y[tr])
            pred,proba,sc=scores(est,X[te])
            m=fold_metrics(y[te],pred,sc)
            # verify against saved fold results
            assert abs(m["accuracy"]-r.iloc[0].accuracy)<1e-9,(seed,fold,model,m,r.iloc[0].accuracy)
            assert abs(m["macro_f1"]-r.iloc[0].macro_f1)<1e-9
            rows.append(dict(seed=seed,fold=fold,model=model,cfg=json.dumps(cfg),
                             n_test=len(te),n_train=len(tr),**m))
            oof.setdefault((seed,model),[]).append((te,pred,proba))
            if seed==20260803 and model=="HGB":
                first_hgb_models.append((fold,tr,te,est,cfg))
        print("refit",seed,fold,"done",flush=True)
fm=pd.DataFrame(rows); fm.to_csv(OUT+"table3_fold_metrics_all.csv",index=False)

# Table 3 summary mean/sd/95% t interval
summ=[]
for model,g in fm.groupby("model"):
    rec=dict(model=model,n_folds=len(g))
    for c in ["accuracy","macro_f1","weighted_f1","balanced_acc","kappa","mcc","macro_auc","weighted_auc","macro_precision","macro_recall"]:
        v=g[c].to_numpy(); rec[c+"_mean"]=v.mean(); rec[c+"_sd"]=v.std(ddof=1)
        half=stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        rec[c+"_ci_low"]=v.mean()-half; rec[c+"_ci_high"]=v.mean()+half
    summ.append(rec)
summ=pd.DataFrame(summ); summ.to_csv(OUT+"table3_summary_replication.csv",index=False)
print(summ[["model","accuracy_mean","macro_f1_mean","macro_f1_sd","weighted_f1_mean","balanced_acc_mean","kappa_mean","mcc_mean","macro_auc_mean"]].to_string(),flush=True)

# Table 5 corrected repeated CV (Nadeau-Bengio), Holm over 4
piv=fm.pivot_table(index=["seed","fold"],columns="model",values="macro_f1")
ratio=(fm[fm.model=="HGB"].n_test/fm[fm.model=="HGB"].n_train).mean()
t5=[]
for model in ["PRIOR","LR","SVM","RF"]:
    d=(piv["HGB"]-piv[model]).to_numpy(); k=len(d)
    var=d.var(ddof=1)*(1/k+ratio); t=d.mean()/np.sqrt(var)
    p=2*stats.t.sf(abs(t),k-1)
    t5.append(dict(comparison=model,mean_delta=d.mean(),sd_delta=d.std(ddof=1),
                   corrected_t=t,df=k-1,raw_p=p,ntest_ntrain_ratio=ratio,
                   hgb_fold_wins=int((d>0).sum())))
t5=pd.DataFrame(t5)
order=t5.raw_p.argsort().to_numpy(); holm=np.empty(len(t5)); run=0
for rank,idx in enumerate(order):
    run=max(run,(len(t5)-rank)*t5.raw_p.iloc[idx]); holm[idx]=min(1,run)
t5["holm_p"]=holm; t5.to_csv(OUT+"table5_corrected_comparisons_replication.csv",index=False)
print(t5.to_string(),flush=True)

# First-rep OOF HGB: verify saved predictions, Table 4, confusion, calibration
def assemble(seed,model):
    idx=np.concatenate([a[0] for a in oof[(seed,model)]])
    pred=np.concatenate([a[1] for a in oof[(seed,model)]])
    proba=np.vstack([a[2] for a in oof[(seed,model)]]) if oof[(seed,model)][0][2] is not None else None
    o=np.argsort(idx); return idx[o],pred[o],(proba[o] if proba is not None else None)
idx,pred,proba=assemble(20260803,"HGB")
assert (idx==np.arange(len(y))).all()
saved=pd.read_csv(BASE+"first_rep_predictions_HGB.csv")
merged=pd.DataFrame(dict(food_code=df.Food_code.to_numpy(),y_true=y,y_pred_refit=pred)).merge(saved,on=["food_code","y_true"])
agree=(merged.y_pred_refit==merged.y_pred).mean()
print("first-rep HGB refit vs saved prediction agreement",agree,len(merged),flush=True)
pd.DataFrame(dict(food_code=df.Food_code,y_true=y,y_pred=pred,
    **{f"proba_nova{k}":proba[:,i] for i,k in enumerate(LAB)})).to_csv(OUT+"first_rep_hgb_oof_predictions_proba.csv",index=False)
cm=confusion_matrix(y,pred,labels=LAB)
pd.DataFrame(cm,index=[f"true_NOVA{k}" for k in LAB],columns=[f"pred_NOVA{k}" for k in LAB]).to_csv(OUT+"figure4_confusion_counts_replication.csv")
pd.DataFrame(np.round(100*cm/cm.sum(1,keepdims=True),2),index=[f"true_NOVA{k}" for k in LAB],columns=[f"pred_NOVA{k}" for k in LAB]).to_csv(OUT+"figure4_confusion_rowpct_replication.csv")
t4=pd.DataFrame(dict(nova=LAB,support=[int((y==k).sum()) for k in LAB],
    precision=precision_score(y,pred,average=None,labels=LAB),
    recall=recall_score(y,pred,average=None,labels=LAB),
    f1=f1_score(y,pred,average=None,labels=LAB)))
t4.to_csv(OUT+"table4_perclass_hgb_firstrep_replication.csv",index=False)
print("CM\n",cm,"\n",t4.to_string(),flush=True)

# Calibration (no calibration analysis in Goren et al.; their Sec 4.2 lists it as future work)
conf=proba.max(1); correct=(pred==y).astype(float)
bins=np.linspace(0,1,11); cal=[]
for b in range(10):
    m=(conf>bins[b])&(conf<=bins[b+1]) if b else (conf>=bins[b])&(conf<=bins[b+1])
    if m.sum(): cal.append(dict(bin_low=bins[b],bin_high=bins[b+1],n=int(m.sum()),
        mean_confidence=conf[m].mean(),accuracy=correct[m].mean()))
cal=pd.DataFrame(cal); cal.to_csv(OUT+"calibration_reliability_bins_hgb_firstrep.csv",index=False)
ece=float((cal.n/len(y)*abs(cal.accuracy-cal.mean_confidence)).sum())
yb=label_binarize(y,classes=LAB)
cal_summary=dict(scope="Replication calibration; no calibration/reliability analysis published in Goren et al.",
    model="HGB first repetition OOF (seed 20260803)",n=len(y),ece_10bin=ece,
    multiclass_brier=float(np.mean(np.sum((proba-yb)**2,axis=1))),
    log_loss=float(log_loss(y,proba,labels=LAB)),
    mean_confidence=float(conf.mean()),accuracy=float(correct.mean()))
json.dump(cal_summary,open(OUT+"calibration_summary_hgb_firstrep.json","w"),indent=2)
print(cal_summary,flush=True)

# Hyperparameter selections per fold (ours) + frequencies
hp=folds[["seed","fold","model","cfg","inner_macro"]].sort_values(["model","seed","fold"])
hp.to_csv(OUT+"hyperparameter_selections_per_fold_replication.csv",index=False)
freq=hp.groupby(["model","cfg"]).size().reset_index(name="folds_of_15").sort_values(["model","folds_of_15"],ascending=[True,False])
freq.to_csv(OUT+"hyperparameter_selection_frequencies_replication.csv",index=False)
print(freq.to_string(),flush=True)

# ---- Sec 2.6 Shapley: 5 first-rep outer HGB models, <=25 held-out/class,
# 6 training backgrounds each, permutation order once per background, 4 class probs
rng=np.random.default_rng(20260803)
fold_imp=[]; bees=[]  # bees: per obs signed NOVA4 contribution averaged over backgrounds
for fold,tr,te,est,cfg in first_hgb_models:
    obs=[]
    for k in LAB:
        cand=te[y[te]==k]
        take=rng.choice(cand,size=min(25,len(cand)),replace=False)
        obs.extend(take.tolist())
    obs=np.array(obs); B=6
    bg_idx=rng.choice(tr,size=(len(obs),B),replace=True)  # assumption documented
    # pairs: obs repeated, background rows
    pair_obs=np.repeat(obs,B); pair_bg=bg_idx.ravel()
    cur=X[pair_bg].copy(); prev=est.predict_proba(cur)  # classes 1..4 order check
    assert list(est.classes_)==LAB
    contrib=np.zeros((len(pair_obs),99,4))
    # one random order per background instance (per pair)
    orders=np.array([rng.permutation(99) for _ in range(len(pair_obs))])
    for step in range(99):
        feat=orders[:,step]
        cur[np.arange(len(cur)),feat]=X[pair_obs,feat]
        new=est.predict_proba(cur)
        contrib[np.arange(len(cur)),feat,:]=new-prev
        prev=new
    # sanity: sum contrib = proba(obs)-proba(bg)
    resid=np.abs(contrib.sum(1)-(est.predict_proba(X[pair_obs])-est.predict_proba(X[pair_bg]))).max()
    # global: mean |contrib| over obs-pairs and 4 outputs, normalized sum 1
    imp=np.abs(contrib).mean(axis=(0,2)); imp=imp/imp.sum()
    fold_imp.append(imp)
    # per-obs signed (mean over backgrounds), NOVA4
    per_obs=contrib.reshape(len(obs),B,99,4).mean(axis=1)
    for i,o in enumerate(obs):
        bees.append(dict(fold=fold,idx=int(o),food_code=int(df.Food_code.iloc[o]),y_true=int(y[o]),
                         **{nut[j]:per_obs[i,j,3] for j in range(99)}))
    print(f"shapley fold {fold} obs {len(obs)} pairs {len(pair_obs)} max_resid {resid:.2e} top {nut[int(np.argmax(imp))]} {imp.max():.4f}",flush=True)
fold_imp=np.array(fold_imp)  # 5 x 99
pd.DataFrame(fold_imp,columns=nut).to_csv(OUT+"shapley_fold_importance_replication.csv",index=False)
ranks=np.array([stats.rankdata(-fold_imp[f]) for f in range(5)])
shap=pd.DataFrame(dict(feature=nut,mean_importance=fold_imp.mean(0),sd_importance=fold_imp.std(0,ddof=1),
    mean_rank=ranks.mean(0),top10_folds=(ranks<=10).sum(0))).sort_values("mean_importance",ascending=False)
shap.to_csv(OUT+"table6_shapley_stability_replication.csv",index=False)
spears=[]
for a,b in itertools.combinations(range(5),2):
    spears.append(dict(fold_a=a,fold_b=b,spearman=stats.spearmanr(fold_imp[a],fold_imp[b]).statistic))
spears=pd.DataFrame(spears); spears.to_csv(OUT+"shapley_pairwise_spearman_replication.csv",index=False)
bees=pd.DataFrame(bees); bees.to_csv(OUT+"shapley_nova4_signed_per_obs_replication.csv",index=False)
print(shap.head(15).to_string(),"\nspearman range/median",spears.spearman.min(),spears.spearman.max(),spears.spearman.median(),flush=True)

# ---- Full-data refit (Table 2 settings) + 5-fold full-data selection check (Sec 2.4)
refit_cfg={"LR":{"C":10},"SVM":{"C":5,"gamma":"scale"},
           "RF":{"depth":None,"minleaf":1},"HGB":{"lr":0.10,"leaves":31,"minleaf":25}}
grids={"LR":[{"C":c} for c in [0.1,1,10]],
 "SVM":[{"C":c,"gamma":g} for c in [1,5,10] for g in ["scale",0.01]],
 "RF":[{"depth":d,"minleaf":m} for d in [None,16] for m in [1,3,6]],
 "HGB":[{"lr":lr,"leaves":lv,"minleaf":m} for lr in [0.05,0.10] for lv in [15,31] for m in [10,25]]}
import sys
SKIP_SEL="--skip-selection" in sys.argv
sel_rows=[]; refit_rows=[]
cv5=list(StratifiedGroupKFold(5,shuffle=True,random_state=20260803).split(X,y,groups))
for model in ["LR","SVM","RF","HGB"]:
    for cfg in ([] if SKIP_SEL else grids[model]):
        sc=[]
        for tr,te in cv5:
            e=make(model,cfg,20260803); e.fit(X[tr],y[tr])
            sc.append(f1_score(y[te],e.predict(X[te]),average="macro"))
        sel_rows.append(dict(model=model,cfg=json.dumps(cfg),mean_macro_f1_5fold=np.mean(sc),
                             sd=np.std(sc,ddof=1),is_published_refit=(cfg==refit_cfg[model])))
    e=make(model,refit_cfg[model],20260803); e.fit(X,y)
    p,proba_r,sc_r=scores(e,X)
    refit_rows.append(dict(model=model,cfg=json.dumps(refit_cfg[model]),
        insample_accuracy=accuracy_score(y,p),insample_macro_f1=f1_score(y,p,average="macro"),
        note="in-sample fit on all 2484; NOT a performance estimate (paper Sec 3.3)"))
    print("fulldata",model,"done",flush=True)
sel=pd.DataFrame(sel_rows); sel.to_csv(OUT+"fulldata_5fold_selection_check_replication.csv",index=False)
pd.DataFrame(refit_rows).to_csv(OUT+"fulldata_refit_insample_replication.csv",index=False)
print(sel.sort_values(["model","mean_macro_f1_5fold"],ascending=[True,False]).to_string(),flush=True)

# ---- Figures (replication recreations, labelled)
LBL="Replication (this audit), not original figure"
# Fig2 class distribution
fig,ax=plt.subplots(figsize=(6,4))
counts=[int((y==k).sum()) for k in LAB]
ax.bar([f"NOVA {k}" for k in LAB],counts,color=["#4C72B0","#DD8452","#55A868","#C44E52"])
for i,c in enumerate(counts): ax.text(i,c+40,f"{c}\n({100*c/len(y):.1f}%)",ha="center",fontsize=9)
ax.set_ylabel("Foods"); ax.set_ylim(0,max(counts)*1.18)
ax.set_title(f"Figure 2 recreation: class distribution (n=2,484)\n{LBL}",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"fig2_class_distribution_replication.png",dpi=200); plt.close(fig)
# Fig3 macro-F1 + balanced acc
order=["PRIOR","LR","SVM","RF","HGB"]; names={"PRIOR":"Prior","LR":"Logistic\nregression","SVM":"RBF-SVM","RF":"Random\nforest","HGB":"Hist. gradient\nboosting"}
fig,ax=plt.subplots(figsize=(8,4.5)); xs=np.arange(len(order)); w=0.38
for j,(met,lab) in enumerate([("macro_f1","Macro-F1"),("balanced_acc","Balanced accuracy")]):
    means=[summ.set_index("model").loc[m,met+"_mean"] for m in order]
    sds=[summ.set_index("model").loc[m,met+"_sd"] for m in order]
    ax.bar(xs+(j-0.5)*w,means,w,yerr=sds,capsize=3,label=lab)
    for i,v in enumerate(means): ax.text(xs[i]+(j-0.5)*w,v+0.03,f"{v:.3f}",ha="center",fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([names[m] for m in order]); ax.set_ylim(0,1.05); ax.legend()
ax.set_title(f"Figure 3 recreation: repeated nested-validation performance (mean ± SD, 15 folds)\n{LBL}",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"fig3_model_performance_replication.png",dpi=200); plt.close(fig)
# Fig4 confusion row %
fig,ax=plt.subplots(figsize=(5.5,4.8))
pct=100*cm/cm.sum(1,keepdims=True)
im=ax.imshow(pct,cmap="Blues",vmin=0,vmax=100)
for i in range(4):
    for j in range(4):
        ax.text(j,i,f"{cm[i,j]}\n{pct[i,j]:.1f}%",ha="center",va="center",
                color="white" if pct[i,j]>55 else "black",fontsize=10)
ax.set_xticks(range(4)); ax.set_xticklabels([f"NOVA {k}" for k in LAB]); ax.set_xlabel("Predicted")
ax.set_yticks(range(4)); ax.set_yticklabels([f"NOVA {k}" for k in LAB]); ax.set_ylabel("Manual label")
ax.set_title(f"Figure 4 recreation: HGB first-repetition OOF confusion\n(row %, counts; n=2,484)\n{LBL}",fontsize=10)
fig.colorbar(im,ax=ax,label="Row %"); fig.tight_layout()
fig.savefig(OUT+"fig4_confusion_matrix_replication.png",dpi=200); plt.close(fig)
# Fig5 shapley top15
top=shap.head(15).iloc[::-1]
fig,ax=plt.subplots(figsize=(7.5,5.5))
ax.barh(top.feature,top.mean_importance,xerr=top.sd_importance,capsize=3,color="#4C72B0")
for i,(_,r) in enumerate(top.iterrows()):
    ax.text(r.mean_importance+r.sd_importance+0.002,i,f"top-10 {int(r.top10_folds)}/5",va="center",fontsize=8)
ax.set_xlabel("Mean normalized |Shapley contribution| (± SD across 5 folds)")
ax.set_title(f"Figure 5 recreation: global Shapley importance & stability (HGB)\n{LBL}",fontsize=10)
ax.set_xlim(0,top.mean_importance.max()*1.35)
fig.tight_layout(); fig.savefig(OUT+"fig5_shapley_importance_replication.png",dpi=200); plt.close(fig)
# Fig6 beeswarm top12 signed NOVA4, color by within-feature percentile of value
top12=shap.head(12).feature.tolist()
fig,ax=plt.subplots(figsize=(8,6))
rng2=np.random.default_rng(20260803)
for i,feat in enumerate(reversed(top12)):
    vals=bees[feat].to_numpy(); raw=X[bees.idx.to_numpy(),nut.index(feat)]
    pctile=stats.rankdata(raw)/len(raw)
    ax.scatter(vals,i+rng2.normal(0,0.09,len(vals)),c=pctile,cmap="coolwarm",s=14,alpha=0.75,vmin=0,vmax=1)
ax.set_yticks(range(len(top12))); ax.set_yticklabels(list(reversed(top12)))
ax.axvline(0,color="k",lw=0.8); ax.set_xlabel("Approx. Shapley contribution to predicted NOVA 4 probability")
sm=plt.cm.ScalarMappable(cmap="coolwarm"); sm.set_array([])
fig.colorbar(sm,ax=ax,label="Within-feature value percentile (low→high)")
ax.set_title(f"Figure 6 recreation: signed Shapley contributions, NOVA 4 (held-out obs)\n{LBL}",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"fig6_shapley_nova4_beeswarm_replication.png",dpi=200); plt.close(fig)
# Fig1 workflow boxes
fig,ax=plt.subplots(figsize=(10,2.6)); ax.axis("off")
steps=["FNDDS 2009–2010\n7,253 aligned foods","Manual NOVA labels\n2,484 foods","99 log-nutrient variables\nno missing values","Repeated nested CV\n3 × 5 outer, 3 inner\nprofile-grouped"]
for i,s in enumerate(steps):
    ax.text(i,0.5,s,ha="center",va="center",fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5",facecolor="#DCE6F2",edgecolor="#4C72B0"))
    if i<3: ax.annotate("",xy=(i+0.32,0.5),xytext=(i+0.68,0.5),arrowprops=dict(arrowstyle="->"))
ax.set_xlim(-0.6,3.6); ax.set_ylim(0,1)
ax.set_title(f"Figure 1 recreation: data provenance & evaluation workflow\n{LBL}",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"fig1_workflow_replication.png",dpi=200); plt.close(fig)
# Calibration reliability (extra)
fig,ax=plt.subplots(figsize=(5.5,4.8))
ax.plot([0,1],[0,1],"k--",label="Perfect")
ax.plot(cal.mean_confidence,cal.accuracy,"o-",label="HGB first-rep OOF")
for _,r in cal.iterrows(): ax.annotate(str(int(r.n)),(r.mean_confidence,r.accuracy),fontsize=7,xytext=(3,3),textcoords="offset points")
ax.set_xlabel("Mean predicted confidence (max class prob.)"); ax.set_ylabel("Observed accuracy")
ax.set_title(f"HGB reliability, ECE={ece:.3f}\n{LBL}",fontsize=10); ax.legend()
fig.tight_layout(); fig.savefig(OUT+"calibration_reliability_hgb.png",dpi=200); plt.close(fig)
print("ALL DONE",flush=True)
