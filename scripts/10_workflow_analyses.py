#!/usr/bin/env python3
"""Workflow and calibration analyses. CPU, existing predictions only.
Calibrators fitted ONLY on grouped OFF calibration partition (seed42).
Stored probas are temperature-scaled; raw recovered by inverting stored T.
FNDDS probas regenerated from saved panel9 LightGBM model (verify vs csv).
No tuning on FNDDS/Braesco/test. No new data."""
import os, json, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, logsumexp
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupKFold

BASE=os.environ.get("NOVA_PROJECT_ROOT", ".")
OUT=f"{BASE}/robustness/workflow"; os.makedirs(OUT,exist_ok=True)
rng_global=np.random.default_rng(20261210)

def apply_temp(p,T):
    z=np.log(np.clip(p,1e-12,1))/T; return softmax(z,axis=1)
def fit_temp(p,y):
    lg=np.log(np.clip(p,1e-12,1))
    def nll(lt):
        z=lg/np.exp(lt); return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y]))
    return float(np.exp(minimize_scalar(nll,bounds=(-2,2),method="bounded").x))
def ece_max(y,p,bins=10):
    conf=p.max(1); corr=(p.argmax(1)==y).astype(float); e=0.0
    edges=np.linspace(0,1,bins+1)
    for b in range(bins):
        m=(conf>=edges[b])&(conf<edges[b+1] if b<bins-1 else conf<=1)
        if m.sum(): e+=m.mean()*abs(conf[m].mean()-corr[m].mean())
    return float(e)
def ece_ovr(y,p,k,bins=10):
    x=p[:,k]; t=(y==k).astype(float); e=0.0; edges=np.linspace(0,1,bins+1)
    for b in range(bins):
        m=(x>=edges[b])&(x<edges[b+1] if b<bins-1 else x<=1)
        if m.sum(): e+=m.mean()*abs(x[m].mean()-t[m].mean())
    return float(e)
def metrics(y,p):
    pred=p.argmax(1)
    return dict(n=len(y),accuracy=float((pred==y).mean()),
        macro_f1=float(f1_score(y,pred,average="macro",zero_division=0)),
        ece_maxprob=ece_max(y,p),
        brier_multiclass=float(np.mean(np.sum((p-np.eye(4)[y])**2,1))),
        logloss=float(-np.mean(np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)))))

# ---------- load ----------
store=np.load(f"{BASE}/accuracy/seed42_probas.npz")
y_cal,y_te,cal_idx,test_idx=store["y_cal"],store["y_test"],store["cal_idx"],store["test_idx"]
df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
assert (df.nova_group.values[cal_idx].astype(int)-1==y_cal).all()
assert (df.nova_group.values[test_idx].astype(int)-1==y_te).all()
cal_groups=df.family_id.values[cal_idx]; test_groups=df.family_id.values[test_idx]
nut_rows=pd.read_csv(f"{BASE}/accuracy/nutrient_family_results.csv")
ing_rows=pd.read_csv(f"{BASE}/accuracy/ingredient_family_results.csv")
def getT_nut(fam,panel):
    return float(nut_rows[(nut_rows.family==fam)&(nut_rows.panel==panel)&(nut_rows.seed==42)].temperature.iloc[0])
T_nut_exp=getT_nut("lgbm","expanded19"); T_nut9=getT_nut("lgbm","panel9")
T_ing=float(ing_rows[(ing_rows.model=="word_char_C10.0")&(ing_rows.seed==42)].temperature.iloc[0])

# FNDDS regenerated probas
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_accuracy_tuning.py")).read()
exec("def nut_matrix"+src.split("def nut_matrix",1)[1].split("\nX9,_=",1)[0])
PANEL9=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
f=pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv",low_memory=False)
lab=f[f.novaclass.isin([1,2,3,4])].copy().reset_index(drop=True); fy=lab.novaclass.astype(int).values-1
def inv(col):
    v=lab[col].astype(float).values; return np.where(v<=-19.9,0.0,np.exp(v))
prot,carb,fat,sug,fib,sat=inv("Protein"),inv("Carbohydrate"),inv("Total Fat"),inv("Sugars, total"),inv("Fiber, total dietary"),inv("Fatty acids, total saturated")
sod=inv("Sodium")/1000.; energy=4*prot+4*carb+9*fat+2*fib
fmap={"energy-kcal_100g":energy,"proteins_100g":prot,"carbohydrates_100g":carb,"sugars_100g":sug,
 "fat_100g":fat,"saturated-fat_100g":sat,"fiber_100g":fib,"salt_100g":sod*2.5,"sodium_100g":sod}
FX9,_=nut_matrix(pd.DataFrame(fmap),PANEL9,eng=True)
with open(f"{BASE}/accuracy/model_nut_lgbm_panel9.pkl","rb") as fh: nut9_model=pickle.load(fh)
p_fndds_raw=nut9_model.predict_proba(FX9)
# exact-profile groups for FNDDS cluster bootstrap
nut99=list(f.columns[:99]); LX=lab[nut99].astype(float).values
fndds_groups=pd.factorize(pd.Series(list(map(tuple,np.round(LX,6)))))[0]

bra=np.load(f"{BASE}/accuracy/braesco_probas.npz")
votes=bra["votes"]; vp=votes/votes.sum(1,keepdims=True); maj=vp.argmax(1)
mk=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
assert len(mk)==120 and (mk.most_common.values-1==maj).all()

z9=np.load(f"{BASE}/accuracy/proba_nut_lgbm_panel9_42.npz")
MODELS={
 "nutrient_lgbm_expanded19": dict(cal_temp=store["nut_best_cal"],test_temp=store["nut_best_test"],T=T_nut_exp),
 "ingredient_word_char_C10": dict(cal_temp=store["ing_best_cal"],test_temp=store["ing_best_test"],T=T_ing),
 "nutrient_lgbm_panel9": dict(cal_temp=z9["pcal"],test_temp=z9["pte"],T=T_nut9),
}
for m in MODELS.values():
    m["cal_raw"]=apply_temp(m["cal_temp"],1.0/m["T"])
    m["test_raw"]=apply_temp(m["test_temp"],1.0/m["T"])

verify={}
verify["nutrient_seed42_test_macro_temp"]=metrics(y_te,MODELS["nutrient_lgbm_expanded19"]["test_temp"])["macro_f1"]
verify["ingredient_seed42_test_macro_temp"]=metrics(y_te,MODELS["ingredient_word_char_C10"]["test_temp"])["macro_f1"]
verify["panel9_seed42_test_macro_temp"]=metrics(y_te,MODELS["nutrient_lgbm_panel9"]["test_temp"])["macro_f1"]
p_fndds_temp=apply_temp(p_fndds_raw,T_nut9)
verify["fndds_macro_temp"]=metrics(fy,p_fndds_temp)["macro_f1"]
verify["fndds_acc_temp"]=metrics(fy,p_fndds_temp)["accuracy"]
unc=1-bra["p_ing"].max(1); ent=-(vp*np.log(np.clip(vp,1e-12,1))).sum(1)
verify["braesco_rho_temp"]=float(spearmanr(unc,ent).statistic)
print("VERIFY",json.dumps(verify,indent=1),flush=True)

# ---------- calibration: vector / Dirichlet ----------
def fit_affine(p,y,lam,kind):
    """softmax(W log p + b); vector: W diagonal. Penalty lam*(||W-I||^2+||b||^2), per-sample NLL."""
    X=np.log(np.clip(p,1e-12,1)); n=len(y)
    if kind=="vector":
        def unpack(th): return np.diag(th[:4]),th[4:]
        th0=np.concatenate([np.ones(4),np.zeros(4)])
    else:
        def unpack(th): return th[:16].reshape(4,4),th[16:]
        th0=np.concatenate([np.eye(4).ravel(),np.zeros(4)])
    def fg(th):
        W,b=unpack(th); Z=X@W.T+b
        lse=logsumexp(Z,axis=1); nll=np.mean(lse-Z[np.arange(n),y])
        pen=lam*(np.sum((W-np.eye(4))**2)+np.sum(b**2))
        P=softmax(Z,axis=1); P[np.arange(n),y]-=1; P/=n
        gW=P.T@X+2*lam*(W-np.eye(4)); gb=P.sum(0)+2*lam*b
        if kind=="vector": g=np.concatenate([np.diag(gW),gb])
        else: g=np.concatenate([gW.ravel(),gb])
        return nll+pen,g
    r=minimize(fg,th0,jac=True,method="L-BFGS-B",options=dict(maxiter=500))
    W,b=unpack(r.x); return W,b,float(r.fun)
def apply_affine(p,W,b):
    return softmax(np.log(np.clip(p,1e-12,1))@W.T+b,axis=1)

calib_rows=[]; perclass_rows=[]; params={}
LAMS=[1e-5,1e-4,1e-3,1e-2,1e-1]
gkf=list(GroupKFold(5).split(np.zeros(len(y_cal)),y_cal,cal_groups))
for name,m in MODELS.items():
    pcal=m["cal_raw"]
    cands={}
    Trefit=fit_temp(pcal,y_cal)
    cands["raw"]=lambda p:p
    cands["temperature"]=lambda p,T=Trefit:apply_temp(p,T)
    chosen={}
    for kind in ["vector","dirichlet"]:
        # inner grouped CV within calibration partition only, select lambda by logloss
        scores={}
        for lam in LAMS:
            ll=[]
            for itr,iva in gkf:
                W,b,_=fit_affine(pcal[itr],y_cal[itr],lam,kind)
                pv=apply_affine(pcal[iva],W,b)
                ll.append(-np.mean(np.log(np.clip(pv[np.arange(len(iva)),y_cal[iva]],1e-12,1))))
            scores[lam]=float(np.mean(ll))
        lam_best=min(scores,key=scores.get); chosen[kind]=(lam_best,scores)
        W,b,obj=fit_affine(pcal,y_cal,lam_best,kind)
        cands[kind]=lambda p,W=W,b=b:apply_affine(p,W,b)
        params[f"{name}:{kind}"]=dict(lam=lam_best,inner_cv_logloss=scores,W=W.tolist(),b=b.tolist())
    params[f"{name}:temperature"]=dict(T_stored=m["T"],T_refit=Trefit)
    m["cands"]=cands; m["chosen"]=chosen
    # evaluation sets
    evalsets=[("OFF_test_family_grouped",y_te,m["test_raw"])]
    if name=="nutrient_lgbm_panel9": evalsets.append(("FNDDS_external_2971",fy,p_fndds_raw))
    if name=="ingredient_word_char_C10":
        evalsets.append(("Braesco_majority_120",maj,apply_temp(bra["p_ing"],1.0/T_ing)))
    for ds,yy,praw in evalsets:
        for meth,fn in cands.items():
            p=fn(praw); r=dict(model=name,dataset=ds,method=meth,**metrics(yy,p))
            if ds.startswith("Braesco"):
                u=1-p.max(1)
                r.update(rho_unc_entropy=float(spearmanr(u,ent).statistic),
                    auc_disputed=float(roc_auc_score((vp.max(1)<0.6).astype(int),u)),
                    brier_vs_votes=float(np.mean(np.sum((p-vp)**2,1))),
                    majority_agreement=float((p.argmax(1)==maj).mean()))
            calib_rows.append(r)
            for k in range(4):
                sup=int((yy==k).sum())
                perclass_rows.append(dict(model=name,dataset=ds,method=meth,class_nova=k+1,support=sup,
                    prevalence=float((yy==k).mean()),mean_pred_prob=float(p[:,k].mean()),
                    ece_ovr=ece_ovr(yy,p,k) if sup>0 else np.nan,
                    brier_ovr=float(np.mean((p[:,k]-(yy==k))**2)),
                    support_flag="ok" if sup>=100 else ("low" if sup>0 else "none_no_claim")))
    print(name,"T stored/refit",m["T"],Trefit,"chosen",{k:v[0] for k,v in chosen.items()},flush=True)
pd.DataFrame(calib_rows).to_csv(f"{OUT}/calibration_overall.csv",index=False)
pd.DataFrame(perclass_rows).to_csv(f"{OUT}/calibration_perclass.csv",index=False)
json.dump(params,open(f"{OUT}/calibration_params.json","w"),indent=1)

# reliability bins (temperature, headline models OFF + FNDDS)
bin_rows=[]
for name,ds,yy,p in [("nutrient_lgbm_expanded19","OFF_test",y_te,MODELS["nutrient_lgbm_expanded19"]["test_temp"]),
                     ("ingredient_word_char_C10","OFF_test",y_te,MODELS["ingredient_word_char_C10"]["test_temp"]),
                     ("nutrient_lgbm_panel9","FNDDS_external",fy,p_fndds_temp)]:
    conf=p.max(1); corr=(p.argmax(1)==yy).astype(float)
    for b in range(10):
        mm=(conf>=b/10)&(conf<(b+1)/10 if b<9 else conf<=1)
        if mm.sum(): bin_rows.append(dict(model=name,dataset=ds,bin_lo=b/10,bin_hi=(b+1)/10,n=int(mm.sum()),
            mean_conf=float(conf[mm].mean()),accuracy=float(corr[mm].mean())))
pd.DataFrame(bin_rows).to_csv(f"{OUT}/calibration_reliability_bins.csv",index=False)

# ---------- Mondrian conformal (temperature probas, cal-frozen) ----------
def conf_scores(p,yy,u,lam):
    order=np.argsort(-p,axis=1); sp=np.take_along_axis(p,order,axis=1)
    pos=np.argsort(order,axis=1)[np.arange(len(yy)),yy]
    cum_before=np.cumsum(sp,axis=1)-sp
    return cum_before[np.arange(len(yy)),pos]+u*sp[np.arange(len(yy)),pos]+lam*np.maximum(pos,0)
def conf_sets(p,qhat,u,lam):
    # qhat scalar or per-class array (Mondrian: candidate class j uses qhat[j])
    order=np.argsort(-p,axis=1); sp=np.take_along_axis(p,order,axis=1)
    cum_before=np.cumsum(sp,axis=1)-sp
    pen=lam*np.maximum(np.arange(4),0)[None,:]
    score_ranked=cum_before+u[:,None]*sp+pen
    if np.isscalar(qhat): incl=score_ranked<=qhat
    else: incl=score_ranked<=np.asarray(qhat)[order]
    sets=np.zeros_like(incl); np.put_along_axis(sets,order,incl,axis=1); return sets
def qhat_of(s,alpha):
    n=len(s); return float(np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method="higher"))

conf_rows=[]
conf_specs=[("nutrient_lgbm_expanded19","OFF_test",y_te,MODELS["nutrient_lgbm_expanded19"]["test_temp"]),
            ("ingredient_word_char_C10","OFF_test",y_te,MODELS["ingredient_word_char_C10"]["test_temp"]),
            ("nutrient_lgbm_panel9","OFF_test",y_te,MODELS["nutrient_lgbm_panel9"]["test_temp"]),
            ("nutrient_lgbm_panel9","FNDDS_external_transfer",fy,p_fndds_temp),
            ("ingredient_word_char_C10","Braesco_majority_transfer",maj,bra["p_ing"])]
for name,ds,yy,pte in conf_specs:
    pcal=MODELS[name]["cal_temp"]
    for lam in [0.01,0.2]:
        for alpha in [0.10,0.05]:
            for mondrian in [False,True]:
                agg=[]; agg_class={k:[] for k in range(4)}
                for rep in range(20):
                    r=np.random.default_rng(1000+rep)
                    s=conf_scores(pcal,y_cal,r.random(len(y_cal)),lam)
                    if mondrian:
                        q=np.array([qhat_of(s[y_cal==k],alpha) for k in range(4)])
                    else: q=qhat_of(s,alpha)
                    sets=conf_sets(pte,q,r.random(len(yy)),lam)
                    sizes=sets.sum(1); cov=sets[np.arange(len(yy)),yy]
                    agg.append((cov.mean(),sizes.mean(),(sizes==1).mean(),(sizes==0).mean(),
                                float(np.mean(sets[:,2]&sets[:,3]&(sizes==2)))))
                    for k in range(4):
                        mm=yy==k
                        if mm.sum(): agg_class[k].append((cov[mm].mean(),sizes[mm].mean()))
                a=np.nanmean(agg,axis=0)
                base=dict(model=name,dataset=ds,method=("Mondrian_RAPS" if mondrian else "marginal_RAPS"),
                          lam=lam,alpha=alpha,reps=20,scope="overall",class_nova="all",support=len(yy),
                          coverage=float(a[0]),mean_set_size=float(a[1]),singleton_rate=float(a[2]),
                          empty_rate=float(a[3]),exact_34_set_rate=float(a[4]))
                conf_rows.append(base)
                for k in range(4):
                    if agg_class[k]:
                        ca=np.mean(agg_class[k],axis=0)
                        conf_rows.append(dict(model=name,dataset=ds,method=base["method"],lam=lam,alpha=alpha,
                            reps=20,scope="per_class",class_nova=k+1,support=int((yy==k).sum()),
                            coverage=float(ca[0]),mean_set_size=float(ca[1]),
                            singleton_rate=np.nan,empty_rate=np.nan,exact_34_set_rate=np.nan))
    print("conformal",name,ds,flush=True)
pd.DataFrame(conf_rows).to_csv(f"{OUT}/mondrian_conformal.csv",index=False)

# ---------- simulated expert workflow ----------
# thresholds frozen from OFF cal maxprob quantiles (temperature probas)
def workflow_rows(name,ds,yy,p,cal_p,disputed=None):
    rows=[]; pred=p.argmax(1); err=(pred!=yy)
    for cov_t in [1.0,0.95,0.90,0.80,0.70,0.60,0.50]:
        thr=0.0 if cov_t==1 else float(np.quantile(cal_p.max(1),1-cov_t))
        keep=p.max(1)>=thr; rev=~keep
        r=dict(model=name,dataset=ds,coverage_target=cov_t,threshold_maxprob=thr,n=len(yy),
            auto_coverage=float(keep.mean()),reviews_per_1000=float(rev.mean()*1000),
            selective_accuracy=float((pred[keep]==yy[keep]).mean()) if keep.sum() else np.nan,
            selective_macro_f1=float(f1_score(yy[keep],pred[keep],average="macro",zero_division=0)) if keep.sum() else np.nan,
            residual_errors_per_1000=float((err&keep).mean()*1000),
            errors_in_review_per_1000=float((err&rev).mean()*1000),
            error_capture_rate=float((err&rev).sum()/err.sum()) if err.sum() else np.nan,
            review_precision_error=float(err[rev].mean()) if rev.sum() else np.nan)
        if disputed is not None:
            r.update(disputed_total_per_1000=float(disputed.mean()*1000),
                disputed_caught_per_1000=float((disputed&rev).mean()*1000),
                disputed_capture_rate=float((disputed&rev).sum()/disputed.sum()),
                disputed_rate_review=float(disputed[rev].mean()) if rev.sum() else np.nan,
                disputed_rate_auto=float(disputed[keep].mean()) if keep.sum() else np.nan)
        # expert-accuracy scenarios: reviewed items resolved correctly w.p. a (assumption)
        for a in [1.0,0.9,0.8]:
            # system errors = residual auto errors + (1-a)*reviews ; errors avoided vs no review
            sys_err=(err&keep).mean()+(1-a)*rev.mean()
            r[f"system_accuracy_expert{int(a*100)}"]=float(1-sys_err)
            r[f"errors_avoided_per_1000_expert{int(a*100)}"]=float((err.mean()-sys_err)*1000)
        rows.append(r)
    return rows
wf=[]
wf+=workflow_rows("nutrient_lgbm_expanded19","OFF_test_rule_labels",y_te,
    MODELS["nutrient_lgbm_expanded19"]["test_temp"],MODELS["nutrient_lgbm_expanded19"]["cal_temp"])
wf+=workflow_rows("ingredient_word_char_C10","OFF_test_rule_labels",y_te,
    MODELS["ingredient_word_char_C10"]["test_temp"],MODELS["ingredient_word_char_C10"]["cal_temp"])
wf+=workflow_rows("nutrient_lgbm_panel9","FNDDS_external_human_labels",fy,p_fndds_temp,
    MODELS["nutrient_lgbm_panel9"]["cal_temp"])
wf+=workflow_rows("ingredient_word_char_C10","Braesco_majority_disputed",maj,bra["p_ing"],
    MODELS["ingredient_word_char_C10"]["cal_temp"],disputed=(vp.max(1)<0.6))
wf_df=pd.DataFrame(wf); wf_df.to_csv(f"{OUT}/expert_workflow_frozen_thresholds.csv",index=False)

# cost scenarios (currency-neutral units + minutes; stated assumptions only)
cost=[]
for _,r in wf_df.iterrows():
    if r.coverage_target==1.0: continue
    for mins in [2,5,10]:
        for unit in [1,3,5]:
            ea=r["errors_avoided_per_1000_expert90"]
            cost.append(dict(model=r.model,dataset=r.dataset,coverage_target=r.coverage_target,
                reviews_per_1000=r.reviews_per_1000,minutes_per_review=mins,
                expert_hours_per_1000=r.reviews_per_1000*mins/60,
                cost_units_per_review=unit,cost_units_per_1000=r.reviews_per_1000*unit,
                errors_avoided_per_1000_expert90=ea,
                cost_units_per_error_avoided=(r.reviews_per_1000*unit/ea if ea>0 else np.nan),
                disputed_caught_per_1000=r.get("disputed_caught_per_1000",np.nan),
                cost_units_per_disputed_caught=(r.reviews_per_1000*unit/r["disputed_caught_per_1000"]
                    if pd.notna(r.get("disputed_caught_per_1000")) and r["disputed_caught_per_1000"]>0 else np.nan)))
pd.DataFrame(cost).to_csv(f"{OUT}/expert_workflow_cost_scenarios.csv",index=False)

# ranked review-budget curve (within-dataset ranking; simulation upper bound style)
budget=[]
for name,ds,yy,p,disp in [
    ("nutrient_lgbm_expanded19","OFF_test_rule_labels",y_te,MODELS["nutrient_lgbm_expanded19"]["test_temp"],None),
    ("ingredient_word_char_C10","OFF_test_rule_labels",y_te,MODELS["ingredient_word_char_C10"]["test_temp"],None),
    ("nutrient_lgbm_panel9","FNDDS_external_human_labels",fy,p_fndds_temp,None),
    ("ingredient_word_char_C10","Braesco_majority_disputed",maj,bra["p_ing"],(vp.max(1)<0.6))]:
    order=np.argsort(p.max(1))  # most uncertain first
    pred=p.argmax(1); err=(pred!=yy)
    for frac in [0.05,0.10,0.20,0.30,0.50]:
        k=int(round(frac*len(yy))); rev=np.zeros(len(yy),bool); rev[order[:k]]=True; keep=~rev
        r=dict(model=name,dataset=ds,review_fraction_target=frac,reviews_per_1000=float(rev.mean()*1000),
            auto_coverage=float(keep.mean()),
            selective_accuracy=float((pred[keep]==yy[keep]).mean()),
            selective_macro_f1=float(f1_score(yy[keep],pred[keep],average="macro",zero_division=0)),
            error_capture_rate=float((err&rev).sum()/err.sum()),
            residual_errors_per_1000=float((err&keep).mean()*1000))
        if disp is not None:
            r.update(disputed_capture_rate=float((disp&rev).sum()/disp.sum()),
                     disputed_caught_per_1000=float((disp&rev).mean()*1000))
        budget.append(r)
pd.DataFrame(budget).to_csv(f"{OUT}/expert_workflow_review_budget.csv",index=False)

# ---------- bootstrap headline CIs ----------
def macro_from_cm(cm):
    tp=np.diag(cm).astype(float); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    f1=np.where(2*tp+fp+fn>0,2*tp/np.maximum(2*tp+fp+fn,1e-12),0)
    return float(f1.mean()),f1
def cluster_boot(yy,p,groups,B=2000,seed=7,extra=None):
    """extra: dict name->fn(idx)->value computed on resampled idx"""
    ug,inv=np.unique(groups,return_inverse=True)
    members=[np.where(inv==i)[0] for i in range(len(ug))]
    pred=p.argmax(1); r=np.random.default_rng(seed)
    out={k:[] for k in ["macro_f1","accuracy","ece","brier"]+(list(extra) if extra else [])}
    for _ in range(B):
        sel=r.integers(0,len(ug),len(ug))
        idx=np.concatenate([members[i] for i in sel])
        cm=np.bincount(yy[idx]*4+pred[idx],minlength=16).reshape(4,4)
        out["macro_f1"].append(macro_from_cm(cm)[0]); out["accuracy"].append(float((pred[idx]==yy[idx]).mean()))
        out["ece"].append(ece_max(yy[idx],p[idx]))
        out["brier"].append(float(np.mean(np.sum((p[idx]-np.eye(4)[yy[idx]])**2,1))))
        if extra:
            for k,fn in extra.items(): out[k].append(fn(idx))
    return out
def ci_row(headline,metric,point,vals,method,n):
    v=np.array(vals,dtype=float); v=v[np.isfinite(v)]
    return dict(headline=headline,metric=metric,point=float(point),
        ci95_lo=float(np.quantile(v,.025)),ci95_hi=float(np.quantile(v,.975)),
        boot_sd=float(v.std(ddof=1)),B=len(v),method=method,n=n)

boot=[]
# OFF nutrient / ingredient / hybrid seed42 cluster bootstrap
hyb_te=store["hyb_convex_test"]; hyb_cal=store["hyb_convex_cal"]
def sel_macro_fn(yy,p,cal_p,cov):
    thr=float(np.quantile(cal_p.max(1),1-cov))
    def fn(idx):
        keep=p[idx].max(1)>=thr
        if keep.sum()<100: return np.nan
        cm=np.bincount(yy[idx][keep]*4+p[idx].argmax(1)[keep],minlength=16).reshape(4,4)
        return macro_from_cm(cm)[0]
    return fn
for name,p,cal_p in [("nutrient_lgbm_expanded19_OFF",MODELS["nutrient_lgbm_expanded19"]["test_temp"],MODELS["nutrient_lgbm_expanded19"]["cal_temp"]),
                     ("ingredient_word_char_C10_OFF",MODELS["ingredient_word_char_C10"]["test_temp"],MODELS["ingredient_word_char_C10"]["cal_temp"]),
                     ("hybrid_convex_OFF",hyb_te,hyb_cal)]:
    extra={"sel_macro80":sel_macro_fn(y_te,p,cal_p,0.80),"sel_macro90":sel_macro_fn(y_te,p,cal_p,0.90)}
    res=cluster_boot(y_te,p,test_groups,B=2000,seed=11,extra=extra)
    m=metrics(y_te,p)
    boot.append(ci_row(name,"macro_f1_seed42",m["macro_f1"],res["macro_f1"],"family-cluster bootstrap, test conditional",len(y_te)))
    boot.append(ci_row(name,"accuracy_seed42",m["accuracy"],res["accuracy"],"family-cluster bootstrap",len(y_te)))
    boot.append(ci_row(name,"ece_maxprob_seed42",m["ece_maxprob"],res["ece"],"family-cluster bootstrap",len(y_te)))
    boot.append(ci_row(name,"brier_seed42",m["brier_multiclass"],res["brier"],"family-cluster bootstrap",len(y_te)))
    for cov in [80,90]:
        thr=float(np.quantile(cal_p.max(1),1-cov/100)); keep=p.max(1)>=thr
        pt=f1_score(y_te[keep],p[keep].argmax(1),average="macro")
        boot.append(ci_row(name,f"selective_macro_f1_cov{cov}_frozen_thr",pt,res[f"sel_macro{cov}"],
                           "family-cluster bootstrap, threshold frozen from cal",len(y_te)))
    print("boot",name,flush=True)
# FNDDS external profile-cluster bootstrap
res=cluster_boot(fy,p_fndds_temp,fndds_groups,B=2000,seed=13,
    extra={f"f1_nova{k+1}":(lambda k:lambda idx:macro_from_cm(np.bincount(fy[idx]*4+p_fndds_temp[idx].argmax(1),minlength=16).reshape(4,4))[1][k])(k) for k in range(4)})
m=metrics(fy,p_fndds_temp)
boot.append(ci_row("nutrient_lgbm_panel9_FNDDS_external","macro_f1",m["macro_f1"],res["macro_f1"],"exact-profile cluster bootstrap",len(fy)))
boot.append(ci_row("nutrient_lgbm_panel9_FNDDS_external","accuracy",m["accuracy"],res["accuracy"],"exact-profile cluster bootstrap",len(fy)))
boot.append(ci_row("nutrient_lgbm_panel9_FNDDS_external","ece_maxprob",m["ece_maxprob"],res["ece"],"exact-profile cluster bootstrap",len(fy)))
cm=np.bincount(fy*4+p_fndds_temp.argmax(1),minlength=16).reshape(4,4); _,f1s=macro_from_cm(cm)
for k in range(4):
    boot.append(ci_row("nutrient_lgbm_panel9_FNDDS_external",f"f1_nova{k+1}",f1s[k],res[f"f1_nova{k+1}"],"exact-profile cluster bootstrap",len(fy)))
# Braesco bootstrap
r=np.random.default_rng(17); vals={k:[] for k in ["rho","auc","maj_agree","brier_votes","enrich80"]}
disp=(vp.max(1)<0.6).astype(int)
for _ in range(10000):
    idx=r.integers(0,120,120)
    if len(np.unique(disp[idx]))<2: continue
    u=1-bra["p_ing"][idx].max(1)
    vals["rho"].append(spearmanr(u,ent[idx]).statistic)
    vals["auc"].append(roc_auc_score(disp[idx],u))
    vals["maj_agree"].append((bra["p_ing"][idx].argmax(1)==maj[idx]).mean())
    vals["brier_votes"].append(np.mean(np.sum((bra["p_ing"][idx]-vp[idx])**2,1)))
    k=int(round(.2*120)); abst=idx[np.argsort(-u)[:k]]; keep=np.setdiff1d(idx,abst)
    if disp[keep].mean()>0: vals["enrich80"].append(disp[abst].mean()/disp[keep].mean())
pt_rho=float(spearmanr(unc,ent).statistic)
boot.append(ci_row("ingredient_Braesco","spearman_rho_unc_entropy",pt_rho,vals["rho"],"food bootstrap",120))
boot.append(ci_row("ingredient_Braesco","auc_disputed60",roc_auc_score(disp,unc),vals["auc"],"food bootstrap",120))
boot.append(ci_row("ingredient_Braesco","majority_agreement",(bra["p_ing"].argmax(1)==maj).mean(),vals["maj_agree"],"food bootstrap",120))
boot.append(ci_row("ingredient_Braesco","brier_vs_votes",np.mean(np.sum((bra["p_ing"]-vp)**2,1)),vals["brier_votes"],"food bootstrap",120))
k=24; abst=np.argsort(-unc)[:k]; keep=np.setdiff1d(np.arange(120),abst)
boot.append(ci_row("ingredient_Braesco","enrichment_abstain20",disp[abst].mean()/disp[keep].mean(),vals["enrich80"],"food bootstrap",120))
# base-system selective 0.918: fold-level only (no pooled probas saved for exact 2484)
rep=pd.read_csv(f"{BASE}/replication/replication_primary_fold_results.csv")
cal_rep=rep[rep.model=="LGBM_OURS_CAL"]
for cov in [90,80,70]:
    v=cal_rep[f"sel_macro_{cov}"].dropna().values
    # t interval across 15 folds (folds not independent; labelled as such)
    from scipy.stats import t as tdist
    se=v.std(ddof=1)/np.sqrt(len(v)); tc=tdist.ppf(.975,len(v)-1)
    boot.append(dict(headline="base_system_LGBM_calibrated_2484",metric=f"selective_macro_f1_target{cov}",
        point=float(v.mean()),ci95_lo=float(v.mean()-tc*se),ci95_hi=float(v.mean()+tc*se),
        boot_sd=float(v.std(ddof=1)),B=len(v),method="t interval across 15 outer folds (not independent; no pooled probas saved)",n=2484))
    v2=cal_rep[f"coverage_{cov}"].dropna().values
    boot.append(dict(headline="base_system_LGBM_calibrated_2484",metric=f"retained_coverage_target{cov}",
        point=float(v2.mean()),ci95_lo=float(np.quantile(v2,.025)),ci95_hi=float(np.quantile(v2,.975)),
        boot_sd=float(v2.std(ddof=1)),B=len(v2),method="fold quantiles across 15 outer folds",n=2484))
# RAPS corrected headline conditional bootstrap (nutrient OFF, lam .01 alpha .10)
pcal=MODELS["nutrient_lgbm_expanded19"]["cal_temp"]; pte=MODELS["nutrient_lgbm_expanded19"]["test_temp"]
r=np.random.default_rng(1000); s=conf_scores(pcal,y_cal,r.random(len(y_cal)),0.01); q=qhat_of(s,0.10)
# average set membership over 20 randomizations per test row, then cluster bootstrap means
cov_row=np.zeros(len(y_te)); size_row=np.zeros(len(y_te)); sing_row=np.zeros(len(y_te))
for rep_i in range(20):
    rr=np.random.default_rng(1000+rep_i)
    s_i=conf_scores(pcal,y_cal,rr.random(len(y_cal)),0.01); q_i=qhat_of(s_i,0.10)
    sets=conf_sets(pte,q_i,rr.random(len(y_te)),0.01)
    cov_row+=sets[np.arange(len(y_te)),y_te]/20; size_row+=sets.sum(1)/20; sing_row+=(sets.sum(1)==1)/20
ug,inv=np.unique(test_groups,return_inverse=True); members=[np.where(inv==i)[0] for i in range(len(ug))]
rb=np.random.default_rng(19); cv=[];sz=[];sg=[]
for _ in range(2000):
    sel=rb.integers(0,len(ug),len(ug)); idx=np.concatenate([members[i] for i in sel])
    cv.append(cov_row[idx].mean()); sz.append(size_row[idx].mean()); sg.append(sing_row[idx].mean())
boot.append(ci_row("nutrient_OFF_RAPS_lam0.01_alpha0.10","empirical_coverage",cov_row.mean(),cv,"family-cluster bootstrap conditional on cal, 20 randomizations averaged",len(y_te)))
boot.append(ci_row("nutrient_OFF_RAPS_lam0.01_alpha0.10","mean_set_size",size_row.mean(),sz,"family-cluster bootstrap conditional on cal",len(y_te)))
boot.append(ci_row("nutrient_OFF_RAPS_lam0.01_alpha0.10","singleton_rate",sing_row.mean(),sg,"family-cluster bootstrap conditional on cal",len(y_te)))
pd.DataFrame(boot).to_csv(f"{OUT}/headline_bootstrap_cis.csv",index=False)
print(pd.DataFrame(boot).to_string(),flush=True)

# ---------- error analysis ----------
err_rows=[]; conf_rows2=[]; ex_rows=[]
def error_analysis(name,ds,yy,p,names,cats):
    pred=p.argmax(1); cm=confusion_matrix(yy,pred,labels=[0,1,2,3])
    total_err=int((pred!=yy).sum())
    for i in range(4):
        for j in range(4):
            conf_rows2.append(dict(model=name,dataset=ds,true_nova=i+1,pred_nova=j+1,n=int(cm[i,j]),
                row_share=float(cm[i,j]/cm[i].sum()) if cm[i].sum() else np.nan,
                share_of_all_errors=float(cm[i,j]/total_err) if i!=j and total_err else 0.0))
    e34=int(cm[2,3]+cm[3,2]); e2=int(cm[1].sum()-cm[1,1]+cm[:,1].sum()-cm[1,1])
    err_rows.append(dict(model=name,dataset=ds,n=len(yy),errors=total_err,error_rate=total_err/len(yy),
        nova34_cross_errors=e34,nova34_share_of_errors=e34/total_err,
        true3_pred4=int(cm[2,3]),true4_pred3=int(cm[3,2]),
        nova2_support=int(cm[1].sum()),nova2_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else np.nan,
        nova2_precision=float(cm[1,1]/cm[:,1].sum()) if cm[:,1].sum() else np.nan,
        nova2_involved_errors=e2,nova2_share_of_errors=e2/total_err))
    # highest-confidence errors per key confusion pair
    conf=p.max(1)
    for i,j in [(2,3),(3,2),(1,3),(3,1),(1,2),(2,1),(0,3),(3,0)]:
        idx=np.where((yy==i)&(pred==j))[0]
        if len(idx)==0: continue
        for t in idx[np.argsort(-conf[idx])[:5]]:
            ex_rows.append(dict(model=name,dataset=ds,true_nova=i+1,pred_nova=j+1,
                confidence=float(conf[t]),p_true=float(p[t,i]),name=str(names[t])[:160],category=str(cats[t])[:120]))
    return cm
test_df=df.iloc[test_idx]
error_analysis("nutrient_lgbm_expanded19","OFF_test",y_te,MODELS["nutrient_lgbm_expanded19"]["test_temp"],
    test_df.product_name.fillna("").values,test_df.top_category.fillna("").values)
error_analysis("ingredient_word_char_C10","OFF_test",y_te,MODELS["ingredient_word_char_C10"]["test_temp"],
    test_df.product_name.fillna("").values,test_df.top_category.fillna("").values)
error_analysis("nutrient_lgbm_panel9","FNDDS_external",fy,p_fndds_temp,
    lab.Main_food_description.fillna("").values,lab.catname.fillna("").values)
error_analysis("ingredient_word_char_C10","Braesco_majority",maj,bra["p_ing"],
    mk.food.values,["majority_share=%.3f"%x for x in vp.max(1)])
pd.DataFrame(err_rows).to_csv(f"{OUT}/error_analysis_summary.csv",index=False)
pd.DataFrame(conf_rows2).to_csv(f"{OUT}/confusion_long.csv",index=False)
pd.DataFrame(ex_rows).to_csv(f"{OUT}/error_examples_highest_confidence.csv",index=False)

# category error rates OFF (n>=200) + FNDDS catname (n>=50)
cat_rows=[]
for name,p in [("nutrient_lgbm_expanded19",MODELS["nutrient_lgbm_expanded19"]["test_temp"]),
               ("ingredient_word_char_C10",MODELS["ingredient_word_char_C10"]["test_temp"])]:
    d=pd.DataFrame(dict(cat=test_df.top_category.fillna("missing").values,y=y_te,pred=p.argmax(1),conf=p.max(1)))
    g=d.groupby("cat").apply(lambda x:pd.Series(dict(n=len(x),error_rate=(x.y!=x.pred).mean(),
        nova34_share=((x.y.isin([2,3]))).mean(),mean_conf=x.conf.mean())),include_groups=False).reset_index()
    g=g[g.n>=200].sort_values("error_rate",ascending=False); g.insert(0,"model",name); g.insert(1,"dataset","OFF_test")
    cat_rows.append(g)
d=pd.DataFrame(dict(cat=lab.catname.fillna("missing").values,y=fy,pred=p_fndds_temp.argmax(1),conf=p_fndds_temp.max(1)))
g=d.groupby("cat").apply(lambda x:pd.Series(dict(n=len(x),error_rate=(x.y!=x.pred).mean(),
    nova34_share=((x.y.isin([2,3]))).mean(),mean_conf=x.conf.mean())),include_groups=False).reset_index()
g=g[g.n>=50].sort_values("error_rate",ascending=False); g.insert(0,"model","nutrient_lgbm_panel9"); g.insert(1,"dataset","FNDDS_external")
cat_rows.append(g)
pd.concat(cat_rows).to_csv(f"{OUT}/error_by_category.csv",index=False)

# Braesco disputed / error detail
bd=pd.DataFrame(dict(food=mk.food.values,majority_nova=maj+1,majority_share=vp.max(1),
    vote_entropy=ent,pred_nova=bra["p_ing"].argmax(1)+1,uncertainty=unc,
    disputed=vp.max(1)<0.6,model_error_vs_majority=bra["p_ing"].argmax(1)!=maj))
bd.sort_values("uncertainty",ascending=False).to_csv(f"{OUT}/braesco_disputed_detail.csv",index=False)

# ---------- seed sensitivity from existing runs ----------
seed_rows=[]
for (fam,panel),g in nut_rows.groupby(["family","panel"]):
    if fam in ["lgbm","rf","hgb"]:
        seed_rows.append(dict(source="accuracy/nutrient_family_results.csv",model=f"nutrient_{fam}_{panel}",
            metric="macro_f1",seeds=",".join(map(str,sorted(g.seed))),n_seeds=len(g),
            mean=float(g.macro_f1.mean()),sd=float(g.macro_f1.std(ddof=1)) if len(g)>1 else np.nan,
            min=float(g.macro_f1.min()),max=float(g.macro_f1.max()),
            values=";".join(f"{r.seed}:{r.macro_f1:.4f}" for r in g.itertuples())))
for model,g in ing_rows.groupby("model"):
    seed_rows.append(dict(source="accuracy/ingredient_family_results.csv",model=f"ingredient_{model}",
        metric="macro_f1",seeds=",".join(map(str,sorted(g.seed))),n_seeds=len(g),
        mean=float(g.macro_f1.mean()),sd=float(g.macro_f1.std(ddof=1)) if len(g)>1 else np.nan,
        min=float(g.macro_f1.min()),max=float(g.macro_f1.max()),
        values=";".join(f"{r.seed}:{r.macro_f1:.4f}" for r in g.itertuples())))
ss=pd.read_csv(f"{BASE}/robustness/model_families/seed_stability.csv")
seed_rows.append(dict(source="robustness/model_families/seed_stability.csv (word model)",
    model="ingredient_word_C4_Braesco",metric="spearman_rho",seeds=",".join(map(str,ss.seed)),
    n_seeds=len(ss),mean=float(ss.rho.mean()),sd=float(ss.rho.std(ddof=1)),
    min=float(ss.rho.min()),max=float(ss.rho.max()),
    values=";".join(f"{r.seed}:{r.rho:.4f}" for r in ss.itertuples())))
lad=pd.read_csv(f"{BASE}/stage2/split_ladder_results.csv")
for (split,model),g in lad[lad.model=="hgb"].groupby(["split","model"]):
    seed_rows.append(dict(source="stage2/split_ladder_results.csv",model=f"HGB_panel9_{split}",
        metric="macro_f1",seeds=",".join(map(str,sorted(g.seed))),n_seeds=len(g),
        mean=float(g.macro_f1.mean()),sd=float(g.macro_f1.std(ddof=1)),
        min=float(g.macro_f1.min()),max=float(g.macro_f1.max()),
        values=";".join(f"{r.seed}:{r.macro_f1:.4f}" for r in g.itertuples())))
for model,g in rep.groupby("model"):
    per=g.groupby("seed").macro_f1.mean()
    seed_rows.append(dict(source="replication/replication_primary_fold_results.csv (15 folds, 3 repeats)",
        model=f"base2484_{model}",metric="macro_f1_repeat_mean",seeds=",".join(map(str,per.index)),
        n_seeds=len(per),mean=float(per.mean()),sd=float(per.std(ddof=1)),
        min=float(per.min()),max=float(per.max()),
        values=";".join(f"{i}:{v:.4f}" for i,v in per.items())))
sens=pd.read_csv(f"{BASE}/replication/replication_sensitivity_seed0_fold_results.csv")
for model,g in sens.groupby("model"):
    seed_rows.append(dict(source="replication/replication_sensitivity_seed0_fold_results.csv (1 repeat)",
        model=f"base2484_{model}",metric="macro_f1_repeat_mean",seeds=str(g.seed.iloc[0]) if "seed" in g else "0",
        n_seeds=1,mean=float(g.macro_f1.mean()),sd=np.nan,min=float(g.macro_f1.mean()),max=float(g.macro_f1.mean()),
        values=f"seed0:{g.macro_f1.mean():.4f}"))
pd.DataFrame(seed_rows).to_csv(f"{OUT}/seed_sensitivity_summary.csv",index=False)

json.dump(verify,open(f"{OUT}/verification.json","w"),indent=1)
print("DONE",flush=True)
