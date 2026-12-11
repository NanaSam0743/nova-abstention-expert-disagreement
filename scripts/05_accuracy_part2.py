#!/usr/bin/env python3
"""Part2: Braesco, FNDDS external/domain, selective/RAPS, subpopulations,
same-system head-to-head vs base methodology. Uses part1 models/probas."""
import os, json, pickle, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_accuracy_tuning.py")).read().split("# ---- nutrient feature matrices ----")[0].split("df=pd.read_parquet")[0])
# re-define helpers by importing from part1 source segments
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_accuracy_tuning.py")).read()
for seg in [src.split("def group_split")[1].split("# ---- nutrient")[0]]:
    exec("def group_split"+seg)
df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1
PANEL9=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
ALLNUT=[c for c in df.columns if c.endswith("_100g")]
exec(src.split("def nut_matrix")[1].split("X9,_=")[0].replace("def nut_matrix","def nut_matrix",1)) if False else None
# copy nut_matrix/make_nut/fit/proba/marker definitions from part1
exec("def nut_matrix"+src.split("def nut_matrix",1)[1].split("\nX9,_=",1)[0])
exec("def make_nut"+src.split("def make_nut",1)[1].split("\nGRIDS=",1)[0])
exec("MARKERS="+src.split("MARKERS=",1)[1].split("\n# inner grouped",1)[0])
X9,_=nut_matrix(df,PANEL9,eng=True); Xexp,_=nut_matrix(df,ALLNUT,eng=True)
texts=df.ingredients_text.fillna("").values
tr,ca,te=group_split(df.family_id.values,42)
store=np.load(f"{OUT}/seed42_probas.npz")
with open(f"{OUT}/models_seed42.pkl","rb") as f: M=pickle.load(f)
def load_nut(fam,panel):
    with open(f"{OUT}/model_nut_{fam}_{panel}.pkl","rb") as _f: return pickle.load(_f)
best_nut_fam=M["best_nut_fam"]; best_ing_key=M["best_ing_key"]; w_best=M["w_best"]
best_cfg=M["best_cfg"]; log("loaded",best_nut_fam,best_ing_key,w_best)

def disagreement(p,votes,label):
    vp=votes/votes.sum(1,keepdims=True); maj=vp.max(1)
    ent=-(vp*np.log(np.clip(vp,1e-12,1))).sum(1); unc=1-p.max(1)
    disp=(maj<0.6).astype(int); rho,pv=spearmanr(unc,ent)
    auc=roc_auc_score(disp,unc)
    k=int(round(.2*len(unc))); abst=np.argsort(-unc)[:k]; keep=np.setdiff1d(np.arange(len(unc)),abst)
    enrich=disp[abst].mean()/disp[keep].mean() if disp[keep].mean()>0 else np.nan
    rng=np.random.default_rng(11); rhos=[];aucs=[];enrs=[]
    for _ in range(2000):
        idx=rng.integers(0,len(unc),len(unc))
        if len(np.unique(disp[idx]))<2: continue
        rhos.append(spearmanr(unc[idx],ent[idx]).statistic); aucs.append(roc_auc_score(disp[idx],unc[idx]))
        kk=int(round(.2*len(idx))); a=idx[np.argsort(-unc[idx])[:kk]]; kb=np.setdiff1d(idx,a)
        if disp[kb].mean()>0: enrs.append(disp[a].mean()/disp[kb].mean())
    ci=lambda a:[float(np.quantile(a,.025)),float(np.quantile(a,.975))]
    return {"model":label,"n":len(unc),"rho":float(rho),"rho_p":float(pv),"rho_ci95":str(ci(rhos)),
      "auc_disputed":float(auc),"auc_ci95":str(ci(aucs)),"enrichment80":float(enrich),
      "enrichment_ci95":str(ci(enrs)),"majority_agreement":float((p.argmax(1)==vp.argmax(1)).mean()),
      "brier_vs_votes":float(np.mean(np.sum((p-vp)**2,1))),
      "kl_vote_to_model":float(np.mean(np.sum(vp*np.log(np.clip(vp,1e-12,1)/np.clip(p,1e-12,1)),1)))}

# ---- Braesco ----
mk=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
votes=mk[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values
match=pd.read_csv(f"{BASE}/robustness/model_families/nutrient_matches_all.csv")
mm=match[match.list=="marketed"].reset_index(drop=True)
assert (mm.food.values==mk.food.values).all(), "match order mismatch"
braesco_frame=pd.DataFrame({c:mm[f"off_{c}"].values for c in PANEL9})
# expanded Braesco nutrients unavailable (only panel9 matched): nutrient proba via panel9 model
XB9,_=nut_matrix(braesco_frame,PANEL9,eng=True)
nut_model9=load_nut(best_nut_fam,"panel9")
p_nut_b=proba_nut(nut_model9,XB9)
# temperature for panel9 nut from cal
nut_rows=pd.read_csv(f"{OUT}/nutrient_family_results.csv")
T_nut9=float(nut_rows[(nut_rows.family==best_nut_fam)&(nut_rows.panel=="panel9")&(nut_rows.seed==42)].temperature.iloc[0])
p_nut_b=apply_temp(p_nut_b,T_nut9)
ing_model=M["ing_models"][best_ing_key]
ing_rows=pd.read_csv(f"{OUT}/ingredient_family_results.csv")
T_ing=float(ing_rows[(ing_rows.model==best_ing_key)&(ing_rows.seed==42)].temperature.iloc[0])
p_ing_b=apply_temp(ing_model.predict_proba(mk.ingredients.fillna("").values),T_ing)
marker_model=M["ing_models"]["marker"]
T_mk=float(ing_rows[(ing_rows.model=="marker")&(ing_rows.seed==42)].temperature.iloc[0])
p_marker_b=apply_temp(marker_model.predict_proba(marker_feats(mk.ingredients.fillna("").values)),T_mk)
p_hyb_b=w_best*p_ing_b+(1-w_best)*p_nut_b
stack=M["stack"]
p_stack_b=stack.predict_proba(np.hstack([np.log(np.clip(p_nut_b,1e-9,1)),np.log(np.clip(p_ing_b,1e-9,1))]))
# nutrient ensemble panel9 Braesco
p_ensnut_b=np.mean([apply_temp(proba_nut(load_nut(f,"panel9"),XB9),
    float(nut_rows[(nut_rows.family==f)&(nut_rows.panel=="panel9")&(nut_rows.seed==42)].temperature.iloc[0]))
    for f in ["hgb","rf","et","lgbm","xgb","cat"]],axis=0)
brows=[]
for label,p in [(f"nutrient_best_{best_nut_fam}_panel9_proxy",p_nut_b),
                ("nutrient_ensemble_panel9_proxy",p_ensnut_b),
                (f"ingredient_best_{best_ing_key}",p_ing_b),("marker",p_marker_b),
                ("hybrid_convex_proxy",p_hyb_b),("hybrid_stacking_proxy",p_stack_b),
                ("ensemble_ing_marker",0.5*p_ing_b+0.5*p_marker_b)]:
    r=disagreement(p,votes,label); brows.append(r); log("braesco",label,round(r["rho"],3),round(r["majority_agreement"],3))
pd.DataFrame(brows).to_csv(f"{OUT}/braesco_accuracy_models.csv",index=False)
np.savez(f"{OUT}/braesco_probas.npz",p_nut=p_nut_b,p_ing=p_ing_b,p_hyb=p_hyb_b,p_marker=p_marker_b,votes=votes)

# ---- selective + RAPS for headline candidates (cal frozen) ----
def selective(cal_p,cal_y,test_p,test_y,label):
    rows=[]
    for cov in [1.0,.95,.90,.80,.70]:
        thr=0.0 if cov==1 else float(np.quantile(cal_p.max(1),1-cov))
        keep=test_p.max(1)>=thr; m=metrics(test_y[keep],test_p[keep])
        rows.append({"model":label,"coverage_target":cov,"threshold":thr,
          "coverage_actual":float(keep.mean()),"n_kept":int(keep.sum()),
          "selective_accuracy":m["accuracy"],"selective_macro_f1":m["macro_f1"],
          "selective_error":1-m["accuracy"]})
    return rows
def raps(cal_p,cal_y,test_p,test_y,label,lam=0.2):
    # randomized APS/RAPS score: cum prob before true + U*p_true + lam*max(rank-1,0)... rank penalty
    rng=np.random.default_rng(123)
    def scores(p,yy,u):
        order=np.argsort(-p,axis=1); sp=np.take_along_axis(p,order,axis=1)
        cum=np.cumsum(sp,axis=1)-sp
        pos=np.array([np.where(order[i]==yy[i])[0][0] for i in range(len(yy))])
        return cum[np.arange(len(yy)),pos]+u*p[np.arange(len(yy)),yy]+lam*np.maximum(pos,0)*0+lam*np.maximum(pos-0,0)*0+lam*np.maximum(pos,0)*0.0,order,pos
    # RAPS penalty: lam*(rank- kreg +1)+ with kreg=1 -> lam*pos ; applied in score and set construction via adjusted cum
    def adj_cum(p):
        order=np.argsort(-p,axis=1); sp=np.take_along_axis(p,order,axis=1)
        pen=lam*np.arange(4)[None,:]
        return order,sp,np.cumsum(sp+pen,axis=1)-sp  # cum before class incl penalties of earlier
    order_c,sp_c,before_c=adj_cum(cal_p)
    pos_c=np.array([np.where(order_c[i]==cal_y[i])[0][0] for i in range(len(cal_y))])
    cal_s=before_c[np.arange(len(cal_y)),pos_c]+rng.random(len(cal_y))*cal_p[np.arange(len(cal_y)),cal_y]+lam*pos_c
    rows=[]
    order,sp,before=adj_cum(test_p)
    for alpha in [.10,.05]:
        q=float(np.quantile(cal_s,min(1,np.ceil((len(cal_s)+1)*(1-alpha))/len(cal_s)),method="higher"))
        # include class j if before_j + lam*rank_j < q (deterministic set given q)
        incl=(before+lam*np.arange(4)[None,:])<q
        incl[:,0]=True
        sizes=incl.sum(1)
        covered=np.array([test_y[i] in order[i,:sizes[i]] for i in range(len(test_y))])
        rows.append({"model":label,"alpha":alpha,"lambda":lam,"qhat":q,
          "empirical_coverage":float(covered.mean()),"mean_set_size":float(sizes.mean()),
          "singleton_rate":float((sizes==1).mean())})
    return rows
cand={"nutrient_best_expanded":(store["nut_best_cal"],store["nut_best_test"]),
      "nutrient_ensemble":(store["nut_ens_cal"],store["nut_ens_test"]),
      "ingredient_best":(store["ing_best_cal"],store["ing_best_test"]),
      "hybrid_convex":(store["hyb_convex_cal"],store["hyb_convex_test"]),
      "hybrid_stacking":(store["hyb_stack_cal"],store["hyb_stack_test"]),
      "ensemble_all":(store["ens_all_cal"],store["ens_all_test"]),
      "marker":(store["marker_cal"],store["marker_test"])}
sel=[]; rap=[]
for label,(cp,tp) in cand.items():
    sel+=selective(cp,y[ca],tp,y[te],label); rap+=raps(cp,y[ca],tp,y[te],label)
pd.DataFrame(sel).to_csv(f"{OUT}/selective_best_models.csv",index=False)
pd.DataFrame(rap).to_csv(f"{OUT}/raps_best_models.csv",index=False)
log("selective\n",pd.DataFrame(sel).to_string()); log("raps\n",pd.DataFrame(rap).to_string())

# ---- subpopulations seed42 test ----
test_df=df.iloc[te].copy()
def subpop(p,label):
    pred=p.argmax(1); rows=[]
    def add(name,mask):
        if mask.sum()<50: return
        rows.append({"model":label,"subpopulation":name,"n":int(mask.sum()),
          "accuracy":float(accuracy_score(y[te][mask],pred[mask])),
          "macro_f1":float(f1_score(y[te][mask],pred[mask],average="macro",zero_division=0))})
    add("all",np.ones(len(te),bool)); add("completeness>=0.75",(test_df.completeness.values>=.75))
    add("completeness<0.75",(test_df.completeness.values<.75))
    for c in test_df.countries_tags.fillna("").str.split(",").explode().value_counts().head(5).index:
        add(f"country:{c}",test_df.countries_tags.fillna("").str.contains(c,regex=False).values)
    for c in test_df.top_category.value_counts().head(8).index:
        add(f"category:{c}",(test_df.top_category.values==c))
    for k in range(4): add(f"true_nova{k+1}",y[te]==k)
    return rows
sp=[]
for label in ["nutrient_best_expanded","ingredient_best","hybrid_convex","ensemble_all"]:
    sp+=subpop(cand[label][1],label)
pd.DataFrame(sp).to_csv(f"{OUT}/subpopulation_accuracy.csv",index=False)

# ---- FNDDS external + domain adaptation ----
f=pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv",low_memory=False)
lab=f[f.novaclass.isin([1,2,3,4])].copy().reset_index(drop=True); fy=lab.novaclass.astype(int).values-1
def inv(col):
    v=lab[col].astype(float).values; return np.where(v<=-19.9,0.0,np.exp(v))
prot,carb,fat,sug,fib,sat=inv("Protein"),inv("Carbohydrate"),inv("Total Fat"),inv("Sugars, total"),inv("Fiber, total dietary"),inv("Fatty acids, total saturated")
sod=inv("Sodium")/1000.; energy=4*prot+4*carb+9*fat+2*fib
fmap={"energy-kcal_100g":energy,"proteins_100g":prot,"carbohydrates_100g":carb,"sugars_100g":sug,
 "fat_100g":fat,"saturated-fat_100g":sat,"fiber_100g":fib,"salt_100g":sod*2.5,"sodium_100g":sod}
FX9,_=nut_matrix(pd.DataFrame(fmap),PANEL9,eng=True)
ext_rows=[]
for fam in ["hgb","rf","et","lgbm","xgb","cat"]:
    T=float(nut_rows[(nut_rows.family==fam)&(nut_rows.panel=="panel9")&(nut_rows.seed==42)].temperature.iloc[0])
    p=apply_temp(proba_nut(load_nut(fam,"panel9"),FX9),T)
    r={"model":f"nutrient_{fam}_panel9_off_trained","dataset":"FNDDS_2971_external",**metrics(fy,p)}
    ext_rows.append(r); log("fndds ext",fam,round(r["macro_f1"],4),round(r["accuracy"],4))
p_ens_f=np.mean([apply_temp(proba_nut(load_nut(fam,"panel9"),FX9),
    float(nut_rows[(nut_rows.family==fam)&(nut_rows.panel=="panel9")&(nut_rows.seed==42)].temperature.iloc[0]))
    for fam in ["hgb","rf","et","lgbm","xgb","cat"]],axis=0)
r={"model":"nutrient_ensemble_panel9_off_trained","dataset":"FNDDS_2971_external",**metrics(fy,p_ens_f)}
ext_rows.append(r); log("fndds ext ensemble",round(r["macro_f1"],4),round(r["accuracy"],4))
pd.DataFrame(ext_rows).to_csv(f"{OUT}/fndds_external_best.csv",index=False)

# domain adaptation: FNDDS profile-group split seed42; OFF train = OFF tr+ca
nut99=list(f.columns[:99]); LX=lab[nut99].astype(float).values
prof=pd.factorize(pd.Series(list(map(tuple,np.round(LX,6)))))[0]
ftr,fca,fte=group_split(prof,42)
dom_rows=[]
off_idx=np.concatenate([tr,ca])
for fam in [best_nut_fam,"hgb","rf"]:
    cfg=best_cfg[fam]
    # OFF only
    m=fit_nut(fam,cfg,X9[off_idx],y[off_idx],42); p=proba_nut(m,FX9[fte])
    dom_rows.append({"model":fam,"regime":"OFF_only_external","n_train":len(off_idx),**metrics(fy[fte],p)})
    # FNDDS only 9panel
    m=fit_nut(fam,cfg,FX9[ftr],fy[ftr],42); p=proba_nut(m,FX9[fte])
    dom_rows.append({"model":fam,"regime":"FNDDS_only_panel9","n_train":len(ftr),**metrics(fy[fte],p)})
    # OFF+FNDDS train (FNDDS upweighted x10 via repetition weights if supported: use sample_weight for hgb/lgb/xgb/cat via fit manual)
    Xall=np.vstack([X9[off_idx],FX9[ftr]]); yall=np.concatenate([y[off_idx],fy[ftr]])
    w=np.concatenate([np.ones(len(off_idx)),np.full(len(ftr),10.0)])
    mm=make_nut(fam,cfg,42)
    try:
        if fam in ("rf","et"): mm.fit(Xall,yall,randomforestclassifier__sample_weight=w) if fam=="rf" else mm.fit(Xall,yall,extratreesclassifier__sample_weight=w)
        else: mm.fit(Xall,yall,sample_weight=w)
    except Exception as e:
        log("dom weighted fit fallback",fam,repr(e)); mm=fit_nut(fam,cfg,Xall,yall,42)
    p=proba_nut(mm,FX9[fte])
    dom_rows.append({"model":fam,"regime":"OFF_plus_FNDDSx10_panel9","n_train":len(yall),**metrics(fy[fte],p)})
    # FNDDS only 99 nutrients
    m=fit_nut(fam,cfg,LX[ftr],fy[ftr],42); p=proba_nut(m,LX[fte])
    dom_rows.append({"model":fam,"regime":"FNDDS_only_99nut","n_train":len(ftr),**metrics(fy[fte],p)})
pd.DataFrame(dom_rows).to_csv(f"{OUT}/fndds_domain_adaptation.csv",index=False)
log("domain\n",pd.DataFrame(dom_rows)[["model","regime","accuracy","macro_f1"]].to_string())

# ---- HEAD-TO-HEAD A/C: FNDDS nested CV base methodology vs our methodology ----
# Base: outer StratifiedGroupKFold5 profile groups, inner 3-fold tune HGB grid, 99 nutrients.
# Deviations documented in report: 2971 not 2484 (subset unidentifiable), hyperparams/preproc unknown.
base_grid=[{"max_iter":300,"lr":.06,"leaves":31},{"max_iter":600,"lr":.04,"leaves":31},
           {"max_iter":600,"lr":.04,"leaves":63,"msl":10},{"max_iter":300,"lr":.06,"leaves":31,"class_weight":None}]
outer=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(LX,fy,prof))
oof_base=np.zeros((len(fy),4)); oof_ours=np.zeros((len(fy),4)); fold_rows=[]
# our method on FNDDS: best nutrient family tuned cfg, 99nut, inner cal for temp/threshold/RAPS
sel_f=[]; rap_f=[]
for fi,(itr,ite) in enumerate(outer):
    # inner tuning base HGB
    inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=1).split(LX[itr],fy[itr],prof[itr]))
    best=None
    for cfg in base_grid:
        sc=[]
        for jtr,jva in inner:
            m=fit_nut("hgb",cfg,LX[itr][jtr],fy[itr][jtr],42)
            sc.append(f1_score(fy[itr][jva],proba_nut(m,LX[itr][jva]).argmax(1),average="macro"))
        if best is None or np.mean(sc)>best[0]: best=(float(np.mean(sc)),cfg)
    m=fit_nut("hgb",best[1],LX[itr],fy[itr],42); oof_base[ite]=proba_nut(m,LX[ite])
    fold_rows.append({"fold":fi,"method":"base_hgb_nested","inner_macro_f1":best[0],
      "config":json.dumps(best[1]),**metrics(fy[ite],oof_base[ite])})
    # comparators RF/ET/LGB fixed best cfg (from OFF tuning, documented)
    for fam in ["rf","et","lgbm"]:
        m=fit_nut(fam,best_cfg[fam],LX[itr],fy[itr],42); p=proba_nut(m,LX[ite])
        fold_rows.append({"fold":fi,"method":f"comparator_{fam}_99nut",**metrics(fy[ite],p)})
        if fi==0: globals().setdefault("comp_oof",{})[fam]=np.zeros((len(fy),4))
        comp_oof[fam][ite]=p
    # ours: split itr into train/cal profile-grouped, temp+thresholds+RAPS from cal
    itr_tr,itr_ca,_=group_split(prof[itr],100+fi,frac_test=0.0,frac_cal=0.20)
    m=fit_nut(best_nut_fam,best_cfg[best_nut_fam],LX[itr][itr_tr],fy[itr][itr_tr],42)
    pcal=proba_nut(m,LX[itr][itr_ca]); T=temp_scale(pcal,fy[itr][itr_ca])
    oof_ours[ite]=apply_temp(proba_nut(m,LX[ite]),T)
    fold_rows.append({"fold":fi,"method":f"ours_{best_nut_fam}_calibrated","temperature":T,
                      **metrics(fy[ite],oof_ours[ite])})
    sel_f+=selective(apply_temp(pcal,T),fy[itr][itr_ca],oof_ours[ite],fy[ite],f"ours_fold{fi}")
    rap_f+=raps(apply_temp(pcal,T),fy[itr][itr_ca],oof_ours[ite],fy[ite],f"ours_fold{fi}")
    log("fndds fold",fi,"base",round(fold_rows[-5]["macro_f1"],4) if len(fold_rows)>=5 else "",
        "ours",round(metrics(fy[ite],oof_ours[ite])["macro_f1"],4))
pd.DataFrame(fold_rows).to_csv(f"{OUT}/headtohead_fndds_folds.csv",index=False)
pd.DataFrame(sel_f).to_csv(f"{OUT}/headtohead_fndds_selective_ours.csv",index=False)
pd.DataFrame(rap_f).to_csv(f"{OUT}/headtohead_fndds_raps_ours.csv",index=False)
np.savez(f"{OUT}/headtohead_fndds_oof.npz",y=fy,oof_base=oof_base,oof_ours=oof_ours,
         **{f"comp_{k}":v for k,v in comp_oof.items()})
# pooled + paired bootstrap CI ours-base
rng=np.random.default_rng(5); diffs_f1=[];diffs_acc=[]
for _ in range(2000):
    idx=rng.integers(0,len(fy),len(fy))
    diffs_f1.append(f1_score(fy[idx],oof_ours[idx].argmax(1),average="macro")-f1_score(fy[idx],oof_base[idx].argmax(1),average="macro"))
    diffs_acc.append(accuracy_score(fy[idx],oof_ours[idx].argmax(1))-accuracy_score(fy[idx],oof_base[idx].argmax(1)))
hh_f=[{"dataset":"FNDDS_2971_99nut_profile_grouped_nested","method":"base_hgb_nested_replication_attempt",**metrics(fy,oof_base)},
      {"dataset":"FNDDS_2971_99nut_profile_grouped_nested","method":f"ours_{best_nut_fam}_calibrated",**metrics(fy,oof_ours)}]
for fam,p in comp_oof.items():
    hh_f.append({"dataset":"FNDDS_2971_99nut_profile_grouped_nested","method":f"comparator_{fam}",**metrics(fy,p)})
pd.DataFrame(hh_f).to_csv(f"{OUT}/headtohead_fndds_pooled.csv",index=False)
json.dump({"ours_minus_base_macro_f1":float(hh_f[1]["macro_f1"]-hh_f[0]["macro_f1"]),
  "ci95":[float(np.quantile(diffs_f1,.025)),float(np.quantile(diffs_f1,.975))],
  "ours_minus_base_accuracy":float(hh_f[1]["accuracy"]-hh_f[0]["accuracy"]),
  "acc_ci95":[float(np.quantile(diffs_acc,.025)),float(np.quantile(diffs_acc,.975))]},
  open(f"{OUT}/headtohead_fndds_diff_ci.json","w"),indent=1)
log("HH FNDDS pooled",[(r["method"],round(r["accuracy"],4),round(r["macro_f1"],4)) for r in hh_f])

# ---- HEAD-TO-HEAD B: base methodology on OFF, random + family, panel9 + expanded ----
hh_o=[]
base_cfg={"max_iter":300,"lr":.06,"leaves":31}  # stage2 HGB config, documented assumption
for seed in [42,1,2]:
    for split_name,(tr_s,ca_s,te_s) in [("family",group_split(df.family_id.values,seed)),
                                        ("random",random_split(len(df),seed))]:
        for panel_name,X in [("panel9",X9),("expanded19",Xexp)]:
            m=fit_nut("hgb",base_cfg,X[tr_s],y[tr_s],seed)
            p=proba_nut(m,X[te_s])
            hh_o.append({"dataset":"OFF_analytic","method":"base_hgb_methodology","split":split_name,
                         "panel":panel_name,"seed":seed,**metrics(y[te_s],p)})
        # ours same split seed42 only for hybrid (models trained seed42 family; for random/seed!=42 use nutrient best refit)
        if split_name=="family" and seed==42:
            for label,tp in [("ours_nutrient_best",store["nut_best_test"]),
                             ("ours_ingredient_best",store["ing_best_test"]),
                             ("ours_hybrid_convex",store["hyb_convex_test"]),
                             ("ours_ensemble_all",store["ens_all_test"])]:
                hh_o.append({"dataset":"OFF_analytic","method":label,"split":split_name,
                             "panel":"expanded19/ingredient","seed":seed,**metrics(y[te_s],tp)})
pd.DataFrame(hh_o).to_csv(f"{OUT}/headtohead_off.csv",index=False)
log("HH OFF\n",pd.DataFrame(hh_o).groupby(["method","split","panel"])[["accuracy","macro_f1"]].mean().round(4).to_string())
log("PART2 DONE")
