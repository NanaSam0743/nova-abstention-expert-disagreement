#!/usr/bin/env python3
import os, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, log_loss, confusion_matrix, precision_recall_fscore_support
from scipy.optimize import minimize_scalar

BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); S1=f"{BASE}/stage1"; S2=f"{BASE}/stage2"
panel=json.load(open(f"{S1}/primary_panel.json"))["primary_panel"]
ana=f"{S1}/off_analytic_sample_120k.parquet"
df=pd.read_parquet(ana if os.path.exists(ana) else f"{S1}/off_eligible.parquet")
print("data",df.shape,"panel",panel,flush=True)
df=df.reset_index(drop=True); y=df.nova_group.astype(int).values-1
X=np.log1p(df[panel].astype(float).clip(lower=0).values)
df["profile_id"]=pd.factorize(pd.Series(list(map(tuple,df[panel].round(6).values))))[0]
# country single
def countries(s):
    if pd.isna(s): return []
    return [c.strip() for c in str(s).split(",") if c.strip()]
df["clist"]=df.countries_tags.map(countries)
df["country_single"]=df.clist.map(lambda x:x[0] if len(x)==1 else None)
print(df.country_single.value_counts().head(10).to_dict())

def metrics(ytrue,proba):
    pred=proba.argmax(1)
    pr,rc,f1,sup=precision_recall_fscore_support(ytrue,pred,labels=[0,1,2,3],zero_division=0)
    # ECE max-prob 10 bins
    conf=proba.max(1); correct=(pred==ytrue).astype(float); ece=0
    for lo in np.linspace(0,0.9,10):
        m=(conf>=lo)&(conf<lo+0.1 if lo<0.9 else conf<=1)
        if m.sum(): ece+=m.mean()*abs(conf[m].mean()-correct[m].mean())
    brier=np.mean(np.sum((proba-np.eye(4)[ytrue])**2,axis=1))
    return {"macro_f1":f1_score(ytrue,pred,average="macro",zero_division=0),
      "balanced_acc":balanced_accuracy_score(ytrue,pred),"mcc":matthews_corrcoef(ytrue,pred),
      "accuracy":float(correct.mean()),"ece":float(ece),"brier":float(brier),
      "logloss":float(log_loss(ytrue,np.clip(proba,1e-9,1),labels=[0,1,2,3])),
      **{f"f1_nova{k+1}":float(f1[k]) for k in range(4)},
      **{f"recall_nova{k+1}":float(rc[k]) for k in range(4)},
      "conf_3to4":int(confusion_matrix(ytrue,pred,labels=[0,1,2,3])[2,3]),
      "conf_4to3":int(confusion_matrix(ytrue,pred,labels=[0,1,2,3])[3,2])}

def make_model(name,seed):
    if name=="hgb": return HistGradientBoostingClassifier(max_iter=300,learning_rate=0.06,max_leaf_nodes=31,class_weight="balanced",random_state=seed)
    if name=="rf": return RandomForestClassifier(n_estimators=200,max_depth=None,min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=-1,random_state=seed)
    if name=="lr": return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1.0,class_weight="balanced"))
    raise ValueError(name)

def group_split(groups,seed,frac_test=0.15,frac_cal=0.15):
    rng=np.random.default_rng(seed); ug=np.unique(groups); rng.shuffle(ug)
    # assign groups by cumulative product count
    sizes=pd.Series(groups).value_counts()
    order=[(g,sizes[g]) for g in ug]; n=len(groups); test=set(); cal=set(); ct=cc=0
    for g,s in order:
        if ct<n*frac_test: test.add(g); ct+=s
        elif cc<n*frac_cal: cal.add(g); cc+=s
        else: break
    te=np.isin(groups,list(test)); ca=np.isin(groups,list(cal)); tr=~(te|ca)
    return np.where(tr)[0],np.where(ca)[0],np.where(te)[0]

def random_split(seed):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(df))
    nte=int(.15*len(df)); nca=int(.15*len(df))
    return idx[nte+nca:],idx[nte:nte+nca],idx[:nte]

def temp_scale(proba,ytrue):
    logits=np.log(np.clip(proba,1e-9,1))
    def nll(logT):
        z=logits/np.exp(logT); z=z-z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
        return -np.log(np.clip(p[np.arange(len(ytrue)),ytrue],1e-9,1)).mean()
    r=minimize_scalar(nll,bounds=(-2,2),method="bounded"); T=float(np.exp(r.x))
    return T
def apply_temp(proba,T):
    z=np.log(np.clip(proba,1e-9,1))/T; z=z-z.max(1,keepdims=True); p=np.exp(z); return p/p.sum(1,keepdims=True)

def selective(cal_p,cal_y,test_p,test_y):
    rows=[]
    for cov in [1.0,0.95,0.90,0.80,0.70]:
        thr=0.0 if cov==1 else np.quantile(cal_p.max(1),1-cov)
        keep=test_p.max(1)>=thr
        m=metrics(test_y[keep],test_p[keep]) if keep.sum()>100 else {}
        rows.append({"coverage_target":cov,"threshold":float(thr),"coverage_actual":float(keep.mean()),
          "n_kept":int(keep.sum()),"selective_macro_f1":m.get("macro_f1"),"selective_error":1-m.get("accuracy",np.nan),
          "abstain_nova3_share":float((test_y[~keep]==2).mean()) if (~keep).sum() else None,
          "abstain_true34_share":float(np.isin(test_y[~keep],[2,3]).mean()) if (~keep).sum() else None})
    return rows

def conformal(cal_p,cal_y,test_p,test_y):
    # APS score: cumulative sorted prob up to and including true class
    def aps(p,yy):
        order=np.argsort(-p,axis=1); sp=np.take_along_axis(p,order,axis=1); cum=np.cumsum(sp,axis=1)
        pos=np.array([np.where(order[i]==yy[i])[0][0] for i in range(len(yy))])
        return cum[np.arange(len(yy)),pos]
    cal_s=aps(cal_p,cal_y); rows=[]
    order=np.argsort(-test_p,axis=1); sp=np.take_along_axis(test_p,order,axis=1); cum=np.cumsum(sp,axis=1)
    for alpha in [0.10,0.05]:
        q=np.quantile(cal_s,min(1,np.ceil((len(cal_s)+1)*(1-alpha))/len(cal_s)),method="higher")
        # set = classes until cumulative >= q (include crossing class)
        sizes=np.array([int(np.searchsorted(cum[i],q)+1) for i in range(len(test_y))])
        sizes=np.clip(sizes,1,4)
        covered=np.array([test_y[i] in order[i,:sizes[i]] for i in range(len(test_y))])
        set34=np.array([set(order[i,:sizes[i]].tolist())=={2,3} for i in range(len(test_y))])
        rows.append({"alpha":alpha,"qhat":float(q),"empirical_coverage":float(covered.mean()),
          "mean_set_size":float(sizes.mean()),"singleton_rate":float((sizes==1).mean()),
          "set_34_rate":float(set34.mean())})
    return rows

results=[]; sel_rows=[]; conf_rows=[]; pred_store={}
splits={}
for seed in [42,1,2,3,4]:
    splits[("random",seed)]=random_split(seed)
    splits[("profile",seed)]=group_split(df.profile_id.values,seed)
    splits[("family",seed)]=group_split(df.family_id.values,seed)
    splits[("brand",seed)]=group_split(df.brand_norm.values,seed)
# country holdout: test France single-country (or top), train/cal other single-country family-grouped
top_country=df.country_single.value_counts().idxmax()
mask_single=df.country_single.notna().values
test_idx=np.where(df.country_single.values==top_country)[0]
rest=np.where(mask_single & (df.country_single.values!=top_country))[0]
tr_r,ca_r,_=group_split(df.family_id.values[rest],42,frac_test=0.0,frac_cal=0.18)
splits[("country_"+str(top_country),42)]=(rest[tr_r],rest[ca_r],test_idx)
# entry-time
order=np.argsort(df.created_t.fillna(0).values); n=len(df)
splits[("entry_time",42)]=(order[:int(.7*n)],order[int(.7*n):int(.85*n)],order[int(.85*n):])

for (split,seed),(tr,ca,te) in splits.items():
    for model_name in ["hgb","rf","lr","prior"]:
        if model_name=="prior":
            prior=np.bincount(y[tr],minlength=4)/len(tr); proba=np.tile(prior,(len(te),1)); cal_p=np.tile(prior,(len(ca),1))
        else:
            # RF only seeds 42,1,2 for grouped splits to bound CPU; state in report
            if model_name=="rf" and seed not in (42,1,2): continue
            m=make_model(model_name,seed); m.fit(X[tr],y[tr])
            proba=m.predict_proba(X[te]); cal_p=m.predict_proba(X[ca])
            # align classes
            if list(m.classes_)!=[0,1,2,3]:
                full=np.zeros((len(te),4)); full[:,m.classes_]=proba; proba=full
                full=np.zeros((len(ca),4)); full[:,m.classes_]=cal_p; cal_p=full
        row={"split":split,"seed":seed,"model":model_name,"n_train":len(tr),"n_cal":len(ca),"n_test":len(te),**metrics(y[te],proba)}
        results.append(row); print(row,flush=True)
        if model_name=="hgb" and split in ("family","random"):
            T=temp_scale(cal_p,y[ca]); cal_cal=apply_temp(cal_p,T); test_cal=apply_temp(proba,T)
            for r in selective(cal_cal,y[ca],test_cal,y[te]): sel_rows.append({"split":split,"seed":seed,"temperature":T,**r})
            for r in conformal(cal_cal,y[ca],test_cal,y[te]): conf_rows.append({"split":split,"seed":seed,**r})
            if seed==42:
                pred_store[split]={"test_idx":te,"proba":test_cal,"y":y[te]}
                # final model for FNDDS: family split seed42 train+cal refit later below
    # save incrementally
    pd.DataFrame(results).to_csv(f"{S2}/split_ladder_results.csv",index=False)

pd.DataFrame(sel_rows).to_csv(f"{S2}/selective_results.csv",index=False)
pd.DataFrame(conf_rows).to_csv(f"{S2}/conformal_results.csv",index=False)
np.savez(f"{S2}/seed42_predictions.npz",**{f"{k}_{kk}":vv for k,v in pred_store.items() for kk,vv in v.items()})

# cluster bootstrap RQ1 seed42: random rows vs family clusters
rng=np.random.default_rng(7); diffs=[]
rp=pred_store["random"]; fp=pred_store["family"]
fam_test=df.family_id.values[fp["test_idx"]]; uf=np.unique(fam_test)
fam_to_idx={g:np.where(fam_test==g)[0] for g in uf}
for b in range(500):
    ri=rng.integers(0,len(rp["y"]),len(rp["y"]))
    f1r=f1_score(rp["y"][ri],rp["proba"][ri].argmax(1),average="macro",zero_division=0)
    chosen=rng.choice(uf,size=len(uf),replace=True)
    fi=np.concatenate([fam_to_idx[g] for g in chosen])
    f1f=f1_score(fp["y"][fi],fp["proba"][fi].argmax(1),average="macro",zero_division=0)
    diffs.append(f1r-f1f)
boot={"diff_random_minus_family_seed42":float(f1_score(rp["y"],rp["proba"].argmax(1),average="macro")-f1_score(fp["y"],fp["proba"].argmax(1),average="macro")),
 "bootstrap_mean":float(np.mean(diffs)),"ci95":[float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))],"n_boot":500}
json.dump(boot,open(f"{S2}/rq1_bootstrap.json","w"),indent=1); print(boot)

# ---- FNDDS external ----
f=pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv",low_memory=False)
lab=f[f.novaclass.isin([1,2,3,4])].copy(); fy=lab.novaclass.astype(int).values-1
def inv(col): 
    v=lab[col].astype(float).values; return np.where(v<=-19.9,0.0,np.exp(v))
prot,carb,fat,sug,fib,sat=inv("Protein"),inv("Carbohydrate"),inv("Total Fat"),inv("Sugars, total"),inv("Fiber, total dietary"),inv("Fatty acids, total saturated")
sodium_mg=inv("Sodium"); sodium_g=sodium_mg/1000.0; salt_g=sodium_g*2.5
energy=4*prot+4*carb+9*fat+2*fib  # Atwater approx, no energy column in file
fmap={"energy-kcal_100g":energy,"proteins_100g":prot,"carbohydrates_100g":carb,"sugars_100g":sug,
 "fat_100g":fat,"saturated-fat_100g":sat,"fiber_100g":fib,"salt_100g":salt_g,"sodium_100g":sodium_g}
FX=np.log1p(np.column_stack([np.clip(fmap[c],0,None) for c in panel]))
unit_check={c:{"fndds_median":float(np.median(fmap[c])),"off_median":float(df[c].median()),
  "fndds_p95":float(np.quantile(fmap[c],.95)),"off_p95":float(df[c].quantile(.95))} for c in panel}
json.dump(unit_check,open(f"{S2}/fndds_unit_check.json","w"),indent=1); print(unit_check)
# train HGB on family-split train+cal seed42, temp from cal, frozen thresholds from cal
tr,ca,te=splits[("family",42)]
m=make_model("hgb",42); m.fit(X[np.concatenate([tr,ca])],y[np.concatenate([tr,ca])])
# temperature/thresholds from earlier family seed42 selective rows (cal-based)
fam_sel=[r for r in sel_rows if r["split"]=="family" and r["seed"]==42]
T=fam_sel[0]["temperature"]
fproba=apply_temp(m.predict_proba(FX),T)
frow={"dataset":"FNDDS_2971","model":"hgb_family_trained","temperature":T,**metrics(fy,fproba)}
pd.DataFrame([frow]).to_csv(f"{S2}/fndds_external_results.csv",index=False); print(frow)
fsel=[]
for r in fam_sel:
    keep=fproba.max(1)>=r["threshold"]
    mm=metrics(fy[keep],fproba[keep]) if keep.sum()>50 else {}
    fsel.append({"coverage_target_cal":r["coverage_target"],"threshold_frozen":r["threshold"],
      "coverage_actual_fndds":float(keep.mean()),"n_kept":int(keep.sum()),
      "selective_macro_f1":mm.get("macro_f1"),"selective_error":1-mm.get("accuracy",np.nan)})
pd.DataFrame(fsel).to_csv(f"{S2}/fndds_selective_frozen_thresholds.csv",index=False)
np.savez(f"{S2}/fndds_predictions.npz",proba=fproba,y=fy)
# FNDDS-internal 99-nutrient grouped CV bridge, 3 seeds
nut99=list(f.columns[:99]); LX=lab[nut99].astype(float).values
lab_prof=pd.factorize(pd.Series(list(map(tuple,np.round(LX,6)))))[0]
rows=[]
for seed in [42,1,2]:
    tr2,ca2,te2=group_split(lab_prof,seed)
    mm=make_model("hgb",seed); mm.fit(LX[tr2],fy[tr2]); pp=mm.predict_proba(LX[te2])
    rows.append({"seed":seed,"n_test":len(te2),**metrics(fy[te2],pp)})
pd.DataFrame(rows).to_csv(f"{S2}/fndds_internal_99nutrient.csv",index=False); print(rows)
print("STAGE2 DONE")
