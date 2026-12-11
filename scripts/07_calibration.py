#!/usr/bin/env python3
import os,json,sys,collections,re
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score,precision_recall_fscore_support,log_loss,confusion_matrix
from scipy.optimize import minimize_scalar
import importlib.util
_spec=importlib.util.spec_from_file_location("loose_families",os.path.join(os.path.dirname(os.path.abspath(__file__)),"08_loose_families.py"))
_loose=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_loose)
prepare,build=_loose.prepare,_loose.build
BASE=os.environ.get("NOVA_PROJECT_ROOT", "."); OUT=f"{BASE}/robustness/calibration"; os.makedirs(OUT,exist_ok=True)
panel=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1; X=np.log1p(df[panel].astype(float).clip(lower=0).values)

def group_split(groups,seed,frac_test=.15,frac_cal=.15):
    rng=np.random.default_rng(seed); ug=np.unique(groups); rng.shuffle(ug)
    sizes=pd.Series(groups).value_counts(); n=len(groups); test=set();cal=set();ct=cc=0
    for g in ug:
        if ct<n*frac_test: test.add(g);ct+=sizes[g]
        elif cc<n*frac_cal: cal.add(g);cc+=sizes[g]
        else: break
    te=np.isin(groups,list(test));ca=np.isin(groups,list(cal));tr=~(te|ca)
    return np.where(tr)[0],np.where(ca)[0],np.where(te)[0]
def make_model(name,seed):
    if name=="hgb": return HistGradientBoostingClassifier(max_iter=300,learning_rate=.06,max_leaf_nodes=31,class_weight="balanced",random_state=seed)
    if name=="rf": return RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=-1,random_state=seed)
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1.0,class_weight="balanced"))
def align(m,p,n):
    if list(m.classes_)==[0,1,2,3]: return p
    f=np.zeros((n,4));f[:,m.classes_]=p;return f
def temp_scale(p,yy):
    lg=np.log(np.clip(p,1e-9,1))
    def nll(lt):
        z=lg/np.exp(lt);z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True)
        return -np.log(np.clip(q[np.arange(len(yy)),yy],1e-9,1)).mean()
    return float(np.exp(minimize_scalar(nll,bounds=(-2,2),method="bounded").x))
def apply_temp(p,T):
    z=np.log(np.clip(p,1e-9,1))/T;z-=z.max(1,keepdims=True);q=np.exp(z);return q/q.sum(1,keepdims=True)
def macro(yy,p): return float(f1_score(yy,p.argmax(1),average="macro",zero_division=0))

# ---------- 1 loose ----------
def do_loose():
    rows=prepare(df,cache=f"{OUT}/pair_scores.pkl")
    sens=[]
    for it,nt in [(0.9,0.8),(0.85,0.7),(0.8,0.6),(0.7,0.5)]:
        c,st=build(df,rows,it,nt); sens.append(st); print(st,flush=True)
        if (it,nt)==(0.8,0.6): codes=c; primary=st
    pd.DataFrame([{k:(json.dumps(v) if isinstance(v,dict) else v) for k,v in s.items()} for s in sens]).to_csv(f"{OUT}/loose_threshold_sensitivity.csv",index=False)
    json.dump(primary,open(f"{OUT}/loose_stats.json","w"),indent=1)
    pd.DataFrame({"code":df.code,"family_id":df.family_id,"loose_family_id":codes,"brand_norm":df.brand_norm,"nova_group":df.nova_group}).to_parquet(f"{OUT}/loose_assignment_analytic.parquet",index=False)
    # audit sample 50 families size>=2, stratified-ish: 25 size2, 25 size>=3
    rng=np.random.default_rng(42); tmp=df.copy(); tmp["loose"]=codes
    sz=tmp.groupby("loose").size()
    pool2=sz[sz==2].index.values; pool3=sz[sz>=3].index.values
    chosen=np.concatenate([rng.choice(pool2,25,replace=False),rng.choice(pool3,25,replace=False)])
    arows=[]
    for g in chosen:
        m=tmp[tmp.loose==g]
        arows.append({"loose_family_id":int(g),"size":len(m),"n_strict_families":m.family_id.nunique(),
          "brands":" | ".join(map(str,m.brand_norm.unique())),"nova_groups":",".join(map(str,sorted(m.nova_group.astype(int).unique()))),
          "member_names":" || ".join(map(str,m.product_name.fillna(""))),
          "member_categories":" || ".join(map(str,m.top_category.fillna(""))),
          "assessment":"PENDING_MANUAL"})
    pd.DataFrame(arows).to_csv(f"{OUT}/loose_audit_sample_50.csv",index=False)
    # splits
    res=[]; store={}
    for seed in [42,1,2,3,4]:
        tr,ca,te=group_split(codes,seed)
        for name in (["hgb","rf"] if seed in (42,1,2) else ["hgb"]):
            m=make_model(name,seed);m.fit(X[tr],y[tr]);p=align(m,m.predict_proba(X[te]),len(te))
            pr,rc,f1,sup=precision_recall_fscore_support(y[te],p.argmax(1),labels=[0,1,2,3],zero_division=0)
            r={"split":"loose_family","seed":seed,"model":name,"n_train":len(tr),"n_cal":len(ca),"n_test":len(te),
               "macro_f1":macro(y[te],p),"accuracy":float((p.argmax(1)==y[te]).mean()),
               **{f"f1_nova{k+1}":float(f1[k]) for k in range(4)}}
            res.append(r);print(r,flush=True)
            if name=="hgb" and seed==42: store={"test_idx":te,"proba_raw":p,"y":y[te],"loose_test":codes[te]}
    pd.DataFrame(res).to_csv(f"{OUT}/loose_split_results.csv",index=False)
    np.savez(f"{OUT}/loose_seed42_predictions.npz",**store)
    # cluster bootstrap random(stage2) minus loose seed42
    z=np.load(f"{BASE}/stage2/seed42_predictions.npz"); rp,ry=z["random_proba"],z["random_y"]
    lp,ly,lg=store["proba_raw"],store["y"],store["loose_test"]
    uf=np.unique(lg); fam={g:np.where(lg==g)[0] for g in uf}; rng=np.random.default_rng(7); diffs=[]
    for b in range(500):
        ri=rng.integers(0,len(ry),len(ry)); f1r=f1_score(ry[ri],rp[ri].argmax(1),average="macro",zero_division=0)
        fi=np.concatenate([fam[g] for g in rng.choice(uf,size=len(uf),replace=True)])
        diffs.append(f1r-f1_score(ly[fi],lp[fi].argmax(1),average="macro",zero_division=0))
    boot={"diff_random_minus_loose_seed42":macro(ry,rp)-macro(ly,lp),"bootstrap_mean":float(np.mean(diffs)),
          "ci95":[float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))],"n_boot":500,
          "note":"random row bootstrap vs loose-family cluster bootstrap; different test sets/models as stage2 RQ1"}
    json.dump(boot,open(f"{OUT}/loose_bootstrap.json","w"),indent=1);print(boot)

# ---------- conformal ----------
def conf_scores(p,yy,u,lam=0.0,kreg=1):
    order=np.argsort(-p,axis=1);sp=np.take_along_axis(p,order,axis=1)
    pos=np.array([np.where(order[i]==yy[i])[0][0] for i in range(len(yy))])
    cum_before=np.concatenate([[0],np.cumsum(sp,axis=1)[0,:-1]]) if False else np.cumsum(sp,axis=1)-sp
    return cum_before[np.arange(len(yy)),pos]+u*sp[np.arange(len(yy)),pos]+lam*np.maximum(pos+1-kreg,0)
def conf_sets(p,qhat,u,lam=0.0,kreg=1,deterministic=False):
    order=np.argsort(-p,axis=1);sp=np.take_along_axis(p,order,axis=1);cum_before=np.cumsum(sp,axis=1)-sp
    pen=lam*np.maximum(np.arange(1,5)-kreg,0)[None,:]
    if deterministic: incl=(cum_before+sp+pen)<=qhat  # stage2-style: include until cum crosses qhat handled below
    else: incl=(cum_before+u[:,None]*sp+pen)<=qhat
    if deterministic:
        # replicate stage2: size = first index cum>=qhat (+1); for RAPS use cum+pen
        vals=np.cumsum(sp,axis=1)+pen; sizes=np.array([min(4,int(np.searchsorted(vals[i],qhat)+1)) for i in range(len(p))])
        incl=np.zeros_like(sp,dtype=bool)
        for i,s in enumerate(sizes): incl[i,:s]=True
    # map back to class space
    sets=np.zeros_like(incl)
    np.put_along_axis(sets,order,incl,axis=1)
    return sets
def qhat_of(scores,alpha):
    n=len(scores); lvl=min(1.0,np.ceil((n+1)*(1-alpha))/n)
    return float(np.quantile(scores,lvl,method="higher"))
def eval_sets(sets,yy):
    sizes=sets.sum(1); covered=sets[np.arange(len(yy)),yy]
    return {"coverage":float(covered.mean()),"mean_set_size":float(sizes.mean()),
      "singleton_rate":float((sizes==1).mean()),"empty_rate":float((sizes==0).mean()),
      "set34_rate":float(np.mean(sets[:,2]&sets[:,3]&(sizes==2)))}

def train_family(seed,models=("hgb",)):
    tr,ca,te=group_split(df.family_id.values,seed); out={}
    for name in models:
        m=make_model(name,seed);m.fit(X[tr],y[tr])
        cp=align(m,m.predict_proba(X[ca]),len(ca)); tp=align(m,m.predict_proba(X[te]),len(te))
        T=temp_scale(cp,y[ca]); out[name]={"cal":apply_temp(cp,T),"test":apply_temp(tp,T),"T":T}
        print(seed,name,"T",T,"test macro",macro(y[te],out[name]["test"]),flush=True)
    return tr,ca,te,out

def do_conformal_abstention():
    tr,ca,te,mods=train_family(42,("hgb","rf","lr"))
    cal_p,test_p=mods["hgb"]["cal"],mods["hgb"]["test"]; cal_y,test_y=y[ca],y[te]
    np.savez(f"{OUT}/family_seed42_cal_test_proba.npz",cal_idx=ca,test_idx=te,cal_proba=cal_p,test_proba=test_p,
             cal_y=cal_y,test_y=test_y,temperature=mods["hgb"]["T"],
             rf_cal=mods["rf"]["cal"],rf_test=mods["rf"]["test"],lr_cal=mods["lr"]["cal"],lr_test=mods["lr"]["test"])
    # lambda tuning on calibration only: split cal in half (seed 123), conformal on half A, eval size/coverage half B, 10 repeats
    tune=[]
    for lam in [0,0.001,0.005,0.01,0.02,0.05,0.1,0.2]:
        covs=[];sizes=[]
        for rep in range(10):
            rng=np.random.default_rng(123+rep); idx=rng.permutation(len(cal_y)); A,B=idx[:len(idx)//2],idx[len(idx)//2:]
            s=conf_scores(cal_p[A],cal_y[A],rng.random(len(A)),lam); q=qhat_of(s,0.10)
            sets=conf_sets(cal_p[B],q,rng.random(len(B)),lam); e=eval_sets(sets,cal_y[B])
            covs.append(e["coverage"]);sizes.append(e["mean_set_size"])
        tune.append({"lambda":lam,"k_reg":1,"cal_internal_coverage_alpha10":float(np.mean(covs)),
                     "cal_internal_mean_set_size":float(np.mean(sizes))})
    pd.DataFrame(tune).to_csv(f"{OUT}/raps_lambda_tuning_calibration.csv",index=False);print(tune)
    # choose smallest size among lambda with internal coverage>=0.895 (MC tolerance), else lambda=0.01 default noted
    elig=[t for t in tune if t["cal_internal_coverage_alpha10"]>=0.895]
    lam_star=min(elig,key=lambda t:t["cal_internal_mean_set_size"])["lambda"] if elig else 0.01
    rows=[];class_rows=[]
    for method,lam,det,mond in [("APS_randomized",0.0,False,False),("RAPS_randomized_lambda_star",lam_star,False,False),
                                ("RAPS_randomized_lambda0.01",0.01,False,False),("APS_deterministic_stage2style",0.0,True,False),
                                ("RAPS_deterministic_lambda_star",lam_star,True,False),
                                ("APS_mondrian_randomized",0.0,False,True),("RAPS_mondrian_randomized_lambda_star",lam_star,False,True)]:
        for alpha in [0.10,0.05]:
            reps=1 if det else 20; agg=[];cagg=collections.defaultdict(list);qhs=[]
            for rep in range(reps):
                rng=np.random.default_rng(1000+rep)
                if mond:
                    sets=np.zeros_like(test_p,dtype=bool); qs={}
                    # candidate-class inclusion needs per-class qhat: build sets class by class
                    order=np.argsort(-test_p,axis=1);sp=np.take_along_axis(test_p,order,axis=1);cb=np.cumsum(sp,axis=1)-sp
                    u=rng.random(len(test_y)); pen=lam*np.maximum(np.arange(1,5)-1,0)[None,:]
                    vals=cb+u[:,None]*sp+pen
                    for k in range(4):
                        mk=cal_y==k; s=conf_scores(cal_p[mk],cal_y[mk],rng.random(mk.sum()),lam); qs[k]=qhat_of(s,alpha)
                    qarr=np.array([[qs[c] for c in order[i]] for i in range(len(test_y))])
                    incl=vals<=qarr; np.put_along_axis(sets,order,incl,axis=1); qhs.append(np.mean(list(qs.values())))
                else:
                    s=conf_scores(cal_p,cal_y,np.ones(len(cal_y)) if det else rng.random(len(cal_y)),lam)
                    q=qhat_of(s,alpha);qhs.append(q)
                    sets=conf_sets(test_p,q,rng.random(len(test_y)),lam,deterministic=det)
                agg.append(eval_sets(sets,test_y))
                for k in range(4):
                    mk=test_y==k; cagg[k].append((float(sets[mk,k].mean()),float(sets[mk].sum(1).mean()),int(mk.sum())))
            r={"method":method,"lambda":lam,"k_reg":1,"alpha":alpha,"qhat_mean":float(np.mean(qhs)),
               **{kk:float(np.mean([a[kk] for a in agg])) for kk in agg[0]},"n_test":len(test_y),"reps":reps}
            rows.append(r);print(r,flush=True)
            for k in range(4):
                class_rows.append({"method":method,"lambda":lam,"alpha":alpha,"true_class":k+1,
                  "support":cagg[k][0][2],"class_coverage":float(np.mean([c[0] for c in cagg[k]])),
                  "mean_set_size":float(np.mean([c[1] for c in cagg[k]]))})
    pd.DataFrame(rows).to_csv(f"{OUT}/conformal_raps_aps.csv",index=False)
    pd.DataFrame(class_rows).to_csv(f"{OUT}/conformal_class_conditional.csv",index=False)
    json.dump({"lambda_star":lam_star,"temperature":mods["hgb"]["T"]},open(f"{OUT}/conformal_meta.json","w"),indent=1)
    # ---- abstention ----
    def scores(p,extra=None):
        sp=np.sort(p,axis=1)[:,::-1]
        d={"one_minus_maxprob":1-sp[:,0],"entropy":-(p*np.log(np.clip(p,1e-12,1))).sum(1),
           "neg_margin":-(sp[:,0]-sp[:,1])}
        if extra: d.update(extra)
        return d
    # disagreement seed42: std of maxprob across models + vote disagreement (share not agreeing with HGB pred)
    def disag(cal):
        ps=[mods[m]["cal" if cal else "test"] for m in ("hgb","rf","lr")]
        maxs=np.column_stack([p.max(1) for p in ps]); preds=np.column_stack([p.argmax(1) for p in ps])
        return {"disagreement_std_maxprob":maxs.std(1),
                "disagreement_vote":(preds!=preds[:,[0]]).mean(1)}
    all_rows=[];aurc_rows=[]
    # seed42 with disagreement + other seeds hgb only
    seed_data={42:(cal_p,cal_y,test_p,test_y,disag(True),disag(False))}
    for seed in [1,2,3,4]:
        _,ca2,te2,mm=train_family(seed,("hgb",))
        seed_data[seed]=(mm["hgb"]["cal"],y[ca2],mm["hgb"]["test"],y[te2],None,None)
    for seed,(cp,cy,tp,ty,dc,dt) in seed_data.items():
        cs=scores(cp,dc); ts=scores(tp,dt)
        for name in cs:
            # AURC: sort test by uncertainty asc, cumulative error vs coverage (trapezoid, coverage 0..1)
            o=np.argsort(ts[name]); err=(tp.argmax(1)!=ty).astype(float)[o]
            cum=np.cumsum(err)/np.arange(1,len(err)+1); cov=np.arange(1,len(err)+1)/len(err)
            aurc=float(np.trapezoid(np.concatenate([[err[0]],cum]),np.concatenate([[0],cov])))
            aurc_rows.append({"seed":seed,"score":name,"aurc_error":aurc})
            for covt in [0.95,0.90,0.80,0.70]:
                thr=np.quantile(cs[name],covt); keep=ts[name]<=thr
                all_rows.append({"seed":seed,"score":name,"coverage_target":covt,"threshold_cal":float(thr),
                  "coverage_actual":float(keep.mean()),"n_kept":int(keep.sum()),
                  "selective_error":float((tp[keep].argmax(1)!=ty[keep]).mean()),
                  "selective_macro_f1":macro(ty[keep],tp[keep])})
    pd.DataFrame(all_rows).to_csv(f"{OUT}/abstention_scores.csv",index=False)
    pd.DataFrame(aurc_rows).to_csv(f"{OUT}/abstention_aurc.csv",index=False)
    print(pd.DataFrame(aurc_rows).groupby("score").aurc_error.agg(["mean","std","count"]))

# ---------- per-class + calibration ----------
def perclass(yy,p,groups=None,nboot=1000,seed=7):
    pred=p.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(yy,pred,labels=[0,1,2,3],zero_division=0)
    rng=np.random.default_rng(seed); boots=[]
    if groups is not None:
        uf=np.unique(groups); fam={g:np.where(groups==g)[0] for g in uf}
    for b in range(nboot):
        if groups is not None:
            idx=np.concatenate([fam[g] for g in rng.choice(uf,size=len(uf),replace=True)])
        else: idx=rng.integers(0,len(yy),len(yy))
        boots.append(precision_recall_fscore_support(yy[idx],pred[idx],labels=[0,1,2,3],zero_division=0)[:3])
    B=np.array(boots)  # boot,3,4
    rows=[]
    for k in range(4):
        r={"class":k+1,"support":int(sup[k]),"predicted_n":int((pred==k).sum())}
        for j,nm in enumerate(["precision","recall","f1"]):
            r[nm]=float([pr,rc,f1][j][k]); r[nm+"_ci_lo"]=float(np.quantile(B[:,j,k],.025)); r[nm+"_ci_hi"]=float(np.quantile(B[:,j,k],.975))
        rows.append(r)
    return rows
def calibration(yy,p,label):
    rows=[];rel=[]
    conf=p.max(1);corr=(p.argmax(1)==yy).astype(float);ece=0
    for lo in np.linspace(0,.9,10):
        m=(conf>=lo)&(conf<lo+.1 if lo<.9 else conf<=1)
        if m.sum(): ece+=m.mean()*abs(conf[m].mean()-corr[m].mean())
    overall={"dataset":label,"n":len(yy),"ece_maxprob":float(ece),
      "brier_multiclass":float(np.mean(np.sum((p-np.eye(4)[yy])**2,axis=1))),
      "logloss":float(log_loss(yy,np.clip(p,1e-9,1),labels=[0,1,2,3])),"accuracy":float(corr.mean()),"macro_f1":macro(yy,p)}
    for k in range(4):
        pk=p[:,k];yk=(yy==k).astype(float);e=0;used=0
        for lo in np.linspace(0,.9,10):
            m=(pk>=lo)&(pk<lo+.1 if lo<.9 else pk<=1);n=int(m.sum())
            rel.append({"dataset":label,"class":k+1,"bin_lo":round(float(lo),2),"bin_hi":round(float(lo+.1),2),"n":n,
              "mean_pred_prob":float(pk[m].mean()) if n else None,"observed_freq":float(yk[m].mean()) if n else None,
              "flag":"insufficient_n<50" if n<50 else ""})
            if n: e+=n/len(yy)*abs(pk[m].mean()-yk[m].mean());used+=n
        rows.append({"dataset":label,"class":k+1,"support":int(yk.sum()),"prevalence":float(yk.mean()),
          "mean_pred_prob":float(pk.mean()),"ece_ovr":float(e),"brier_ovr":float(np.mean((pk-yk)**2))})
    return overall,rows,rel
def do_perclass():
    z=np.load(f"{BASE}/stage2/seed42_predictions.npz")
    fam=df.family_id.values[z["family_test_idx"]]
    off=perclass(z["family_y"],z["family_proba"],groups=fam,nboot=1000)
    f=np.load(f"{BASE}/stage2/fndds_predictions.npz")
    fnd=perclass(f["y"],f["proba"],groups=None,nboot=2000)
    pd.DataFrame([{"dataset":"OFF_family_seed42",**r} for r in off]+[{"dataset":"FNDDS_external",**r} for r in fnd]).to_csv(f"{OUT}/perclass_metrics_ci.csv",index=False)
    ov=[];cl=[];rel=[]
    for yy,p,lab in [(z["family_y"],z["family_proba"],"OFF_family_seed42"),(f["y"],f["proba"],"FNDDS_external")]:
        o,c,r=calibration(yy,p,lab);ov.append(o);cl+=c;rel+=r
    pd.DataFrame(ov).to_csv(f"{OUT}/calibration_overall.csv",index=False)
    pd.DataFrame(cl).to_csv(f"{OUT}/calibration_perclass.csv",index=False)
    pd.DataFrame(rel).to_csv(f"{OUT}/calibration_reliability_bins.csv",index=False)
    print(ov);print(cl)

# ---------- selection bias ----------
def do_selection():
    elig=pd.read_parquet(f"{BASE}/stage1/off_eligible.parquet",columns=["code"])
    elig_codes=set(elig.code.astype(str))
    cols=["code","product_name","brands","categories_tags","countries_tags","ingredients_text","nova_group","completeness"]+panel
    agg={}
    for grp in ["eligible","excluded"]:
        agg[grp]={"n":0,"class":collections.Counter(),"country_single":collections.Counter(),"brands_top":collections.Counter(),
          "brand_present":0,"name_present":0,"cat_present":0,"ing_present":0,"nutrient_present":collections.Counter(),
          "completeness":[],"n_countries":collections.Counter()}
    chunks=pd.read_csv(f"{BASE}/stage1/en.openfoodfacts.org.products.csv.gz",sep="\t",usecols=cols,
                       chunksize=200000,low_memory=False,dtype={"code":str})
    total=0
    for ch in chunks:
        total+=len(ch); ch=ch[ch.nova_group.isin([1,2,3,4])]
        if len(ch)==0: continue
        is_e=ch.code.astype(str).isin(elig_codes).values
        for grp,mask in [("eligible",is_e),("excluded",~is_e)]:
            d=ch[mask]; a=agg[grp]; a["n"]+=len(d)
            a["class"].update(d.nova_group.astype(int).tolist())
            a["brand_present"]+=int(d.brands.notna().sum());a["name_present"]+=int(d.product_name.notna().sum())
            a["cat_present"]+=int(d.categories_tags.notna().sum());a["ing_present"]+=int(d.ingredients_text.notna().sum())
            for c in panel: a["nutrient_present"][c]+=int(d[c].notna().sum())
            a["completeness"].append(pd.to_numeric(d.completeness,errors="coerce").values)
            cs=d.countries_tags.fillna("")
            single=cs[~cs.str.contains(",",regex=False)&(cs!="")]
            a["country_single"].update(single.tolist())
            a["n_countries"].update([0 if s=="" else s.count(",")+1 for s in cs.tolist()])
            br=d.brands.dropna().astype(str).str.split(",").str[0].str.strip().str.lower()
            a["brands_top"].update(br[br!=""].tolist())
        print("rows",total,agg["eligible"]["n"],agg["excluded"]["n"],flush=True)
    rows=[];summary={}
    for grp,a in agg.items():
        comp=np.concatenate(a["completeness"]);comp=comp[~np.isnan(comp)]
        s={"group":grp,"n":a["n"],
           **{f"share_nova{k}":a["class"][k]/a["n"] for k in range(1,5)},
           **{f"n_nova{k}":a["class"][k] for k in range(1,5)},
           "brand_present_rate":a["brand_present"]/a["n"],"name_present_rate":a["name_present"]/a["n"],
           "category_present_rate":a["cat_present"]/a["n"],"ingredients_present_rate":a["ing_present"]/a["n"],
           "completeness_mean":float(comp.mean()),"completeness_median":float(np.median(comp)),
           "completeness_p25":float(np.quantile(comp,.25)),"completeness_p75":float(np.quantile(comp,.75)),
           "share_single_country":sum(a["country_single"].values())/a["n"],
           "share_no_country":a["n_countries"][0]/a["n"],"share_multi_country":sum(v for k,v in a["n_countries"].items() if k>=2)/a["n"]}
        for c in panel: s[f"present_{c}"]=a["nutrient_present"][c]/a["n"]
        rows.append(s);summary[grp]=s
        pd.DataFrame(a["country_single"].most_common(20),columns=["country_single","n"]).assign(
            group=grp,share_of_group=lambda d:d.n/a["n"]).to_csv(f"{OUT}/selection_top_countries_{grp}.csv",index=False)
        pd.DataFrame(a["brands_top"].most_common(20),columns=["brand_first_lower","n"]).assign(
            group=grp,share_of_group=lambda d:d.n/a["n"]).to_csv(f"{OUT}/selection_top_brands_{grp}.csv",index=False)
        # completeness histogram
        hist,edges=np.histogram(comp,bins=np.linspace(0,1.2,13))
        pd.DataFrame({"bin_lo":edges[:-1],"bin_hi":edges[1:],"n":hist,"share":hist/len(comp),"group":grp}).to_csv(
            f"{OUT}/selection_completeness_hist_{grp}.csv",index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/selection_bias_summary.csv",index=False)
    json.dump(summary,open(f"{OUT}/selection_bias_summary.json","w"),indent=1,default=float)
    print(json.dumps(summary,indent=1,default=float))
    # completeness threshold sensitivity within analytic
    rows2=[]
    for thr in [0.0,0.5,0.625,0.75,0.875]:
        m=df.completeness.values>=thr; sub=np.where(m)[0]
        tr,ca,te=group_split(df.family_id.values[sub],42)
        tr,ca,te=sub[tr],sub[ca],sub[te]
        mod=make_model("hgb",42);mod.fit(X[tr],y[tr]);p=align(mod,mod.predict_proba(X[te]),len(te))
        vc=pd.Series(y[sub]).value_counts(normalize=True).sort_index()
        r={"completeness_min":thr,"n":int(m.sum()),"share_of_analytic":float(m.mean()),
           **{f"share_nova{k+1}":float(vc.get(k,0)) for k in range(4)},
           "n_test":len(te),"hgb_family_macro_f1_seed42":macro(y[te],p),
           "accuracy":float((p.argmax(1)==y[te]).mean())}
        pr,rc,f1,sup=precision_recall_fscore_support(y[te],p.argmax(1),labels=[0,1,2,3],zero_division=0)
        r.update({f"f1_nova{k+1}":float(f1[k]) for k in range(4)})
        rows2.append(r);print(r,flush=True)
    pd.DataFrame(rows2).to_csv(f"{OUT}/completeness_threshold_sensitivity.csv",index=False)

if __name__=="__main__":
    what=sys.argv[1] if len(sys.argv)>1 else "all"
    if what in ("loose","all"): do_loose()
    if what in ("conf","all"): do_conformal_abstention()
    if what in ("perclass","all"): do_perclass()
    if what in ("selection","all"): do_selection()
    print("DONE",what)
