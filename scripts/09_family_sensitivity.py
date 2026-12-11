#!/usr/bin/env python3
"""Family sensitivity, domain and missingness analyses. CPU, no test tuning.
Usage: 09_family_sensitivity.py t2|t3|t4a|t4b
Reuses analytic sample, loose pair scores, accuracy configs.
"""
import os, sys, json, re, time, pickle, warnings, unicodedata, collections, csv
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, roc_auc_score, precision_recall_fscore_support, log_loss
import lightgbm as lgb

BASE=os.environ.get("NOVA_PROJECT_ROOT", ".")
OUT=f"{BASE}/robustness/family_sensitivity"; os.makedirs(OUT,exist_ok=True)
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)

df=pd.read_parquet(f"{BASE}/stage1/off_analytic_sample_120k.parquet").reset_index(drop=True)
y=df.nova_group.astype(int).values-1
PANEL9=json.load(open(f"{BASE}/stage1/primary_panel.json"))["primary_panel"]
ALLNUT=[c for c in df.columns if c.endswith("_100g")]
LGB_CFG=dict(n_estimators=600,learning_rate=0.04,num_leaves=127,min_child_samples=20,
             subsample=0.9,colsample_bytree=0.9,n_jobs=2,random_state=42,verbose=-1)

def group_split(groups,seed,frac_test=.15,frac_cal=.15):
    rng=np.random.default_rng(seed); ug=np.unique(groups); rng.shuffle(ug)
    sizes=pd.Series(groups).value_counts(); n=len(groups); test=set(); cal=set(); ct=cc=0
    for g in ug:
        if ct<n*frac_test: test.add(g); ct+=sizes[g]
        elif cc<n*frac_cal: cal.add(g); cc+=sizes[g]
        else: break
    te=np.isin(groups,list(test)); ca=np.isin(groups,list(cal)); tr=~(te|ca)
    return np.where(tr)[0],np.where(ca)[0],np.where(te)[0]

def metrics(yt,p):
    pred=p.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(yt,pred,labels=[0,1,2,3],zero_division=0)
    conf=p.max(1); corr=(pred==yt).astype(float); ece=0.
    for lo in np.linspace(0,.9,10):
        m=(conf>=lo)&(conf<lo+.1 if lo<.9 else conf<=1)
        if m.sum(): ece+=m.mean()*abs(conf[m].mean()-corr[m].mean())
    return {"accuracy":float(corr.mean()),"macro_f1":float(f1_score(yt,pred,average="macro",zero_division=0)),
      "balanced_acc":float(balanced_accuracy_score(yt,pred)),"ece":float(ece),
      "brier":float(np.mean(np.sum((p-np.eye(4)[yt])**2,1))),
      **{f"f1_nova{k+1}":float(f1[k]) for k in range(4)},
      **{f"recall_nova{k+1}":float(rc[k]) for k in range(4)},
      **{f"support_nova{k+1}":int(sup[k]) for k in range(4)}}

def nut_matrix(frame,panel,eng=True):
    X=frame[panel].astype(float).values.copy(); X=np.where(np.isfinite(X),X,np.nan)
    feats=[np.log1p(np.clip(X,0,None))]; names=list(panel)
    if eng:
        d={c:frame[c].astype(float).values for c in panel}
        def ratio(a,b): return np.log1p(np.clip(d[a],0,None)/(np.clip(d[b],0,None)+1.0))
        extra=[]
        for a,b in [("sugars_100g","carbohydrates_100g"),("saturated-fat_100g","fat_100g"),
               ("fiber_100g","carbohydrates_100g"),("proteins_100g","energy-kcal_100g"),
               ("fat_100g","energy-kcal_100g"),("sugars_100g","energy-kcal_100g"),
               ("salt_100g","energy-kcal_100g")]:
            if a in d and b in d: extra.append(ratio(a,b)); names.append(f"ratio_{a}/{b}")
        if "energy-kcal_100g" in d:
            macro=4*np.clip(d.get("proteins_100g",0),0,None)+4*np.clip(d.get("carbohydrates_100g",0),0,None)+9*np.clip(d.get("fat_100g",0),0,None)
            extra.append(np.log1p(np.abs(d["energy-kcal_100g"]-macro))); names.append("atwater_resid")
        if extra: feats.append(np.column_stack(extra))
    return np.hstack(feats),names

def fit_lgbm(X,yt,w=None):
    m=lgb.LGBMClassifier(**LGB_CFG); m.fit(X,yt,sample_weight=w); return m
def proba(m,X):
    p=m.predict_proba(X); cls=list(m.classes_)
    if cls==[0,1,2,3]: return p
    full=np.zeros((len(X),4)); full[:,cls]=p; return full

# ---------------- Family grouping ----------------
class UF:
    def __init__(s,n): s.p=list(range(n)); s.sz=[1]*n
    def find(s,x):
        while s.p[x]!=x: s.p[x]=s.p[s.p[x]]; x=s.p[x]
        return x
    def union(s,a,b):
        a,b=s.find(a),s.find(b)
        if a==b: return False
        if s.sz[a]<s.sz[b]: a,b=b,a
        s.p[b]=a; s.sz[a]+=s.sz[b]; return True

def t2():
    rows=pickle.load(open(f"{BASE}/robustness/calibration/pair_scores.pkl","rb"))
    log("loose candidate pairs",len(rows))
    # nutrient log matrix panel9, robust scale
    Xn=np.log1p(np.clip(df[PANEL9].astype(float).values,0,None))
    med=np.median(Xn,axis=0); iqr=np.quantile(Xn,.75,axis=0)-np.quantile(Xn,.25,axis=0); iqr[iqr==0]=1
    Z=(Xn-med)/iqr
    pair={}  # (a,b)->[ij,nj,ic,nc]
    for a,b,ij,nj,ic,nc in rows: pair[(int(a),int(b))]=[float(ij),float(nj),int(ic),int(nc)]
    # add within brand+top_category pairs (groups<=60 all pairs; larger: nutrient rounding buckets)
    added=0; skipped_big=0
    for (brand,cat),idx in df.groupby(["brand_norm","top_category"]).indices.items():
        idx=np.asarray(idx)
        if len(idx)<2: continue
        if len(idx)>60:
            skipped_big+=1
            # bucket by rounded standardized nutrients (0.25 grid) to catch near-dups in big groups
            keys=[tuple(np.round(Z[i]/0.25).astype(int)) for i in idx]
            buckets=collections.defaultdict(list)
            for i,k in zip(idx,keys): buckets[k].append(i)
            cand=[(g[i],g[j]) for g in buckets.values() if 2<=len(g)<=60
                  for i in range(len(g)) for j in range(i+1,len(g))]
        else:
            cand=[(idx[i],idx[j]) for i in range(len(idx)) for j in range(i+1,len(idx))]
        for a,b in cand:
            a,b=int(a),int(b)
            if a>b: a,b=b,a
            if (a,b) not in pair:
                pair[(a,b)]=[0.0,0.0,0,0]; added+=1
    log("candidate pairs total",len(pair),"added brand+cat",added,"big groups bucketed",skipped_big)
    # ingredient/name jaccard for added pairs needs token sets only for those indices
    STOP=set("the and with de la le les du des en au aux et di da do das dos con para por und mit von der die das den".split())
    def toks(s):
        if pd.isna(s): return frozenset()
        s=unicodedata.normalize('NFKD',str(s).lower()); s=''.join(c for c in s if not unicodedata.combining(c))
        return frozenset(t for t in re.findall(r'[a-zа-яё0-9]{3,}',s) if t not in STOP and not t.isdigit())
    need=sorted({i for (a,b),v in pair.items() if v[2]==0 and v[3]==0 for i in (a,b)})
    log("indices needing token sets",len(need))
    ing={i:toks(df.ingredients_text.iat[i]) for i in need}
    nam={i:toks(df.name_stem.iat[i]) for i in need}
    same_cat=(df.top_category.values)
    recs=[]
    for (a,b),(ij,nj,ic,nc) in pair.items():
        if ic==0 and nc==0 and a in ing:
            ia,ib=ing[a],ing[b]; na,nb=nam[a],nam[b]
            ic=len(ia&ib); ij=ic/len(ia|ib) if ia and ib else 0.0
            nc=len(na&nb); nj=nc/len(na|nb) if na and nb else 0.0
        rms=float(np.sqrt(np.mean((Z[a]-Z[b])**2)))
        recs.append((a,b,ij,nj,ic,nc,rms,bool(same_cat[a]==same_cat[b])))
    P=pd.DataFrame(recs,columns=["a","b","ing_jac","name_jac","ing_shared","name_shared","nut_rms","same_topcat"])
    P.to_pickle(f"{OUT}/t2_candidate_pairs.pkl")
    log("pairs scored",len(P))

    def build(ij_thr,nj_thr,rms_c,ij_c,rms_d,label):
        uf=UF(len(df)); edges=collections.Counter(); edge_rows=[]
        for idx in df.groupby("family_id").indices.values():
            for j in idx[1:]: uf.union(int(idx[0]),int(j))
        # exact panel9 + brand
        d=collections.defaultdict(list)
        for i,k in enumerate(zip(df.brand_norm,*[df[c].round(6) for c in PANEL9])): d[k].append(i)
        for idx in d.values():
            for j in idx[1:]:
                if uf.union(idx[0],j): edges["exact_nutrient_brand"]+=1; edge_rows.append((idx[0],j,"exact_nutrient_brand"))
        scored=[]
        for r in P.itertuples(index=False):
            kind=None; score=0
            if r.ing_jac>=ij_thr and r.ing_shared>=3: kind="ingredient_fingerprint"; score=r.ing_jac
            elif r.name_jac>=nj_thr and r.name_shared>=2: kind="name_stem"; score=r.name_jac
            elif r.same_topcat and r.nut_rms<=rms_c and r.ing_jac>=ij_c and r.ing_shared>=2:
                kind="nutrient_neardup+ingredient"; score=1-r.nut_rms
            elif r.same_topcat and r.nut_rms<=rms_d and (r.ing_jac>=0.30 or r.name_jac>=0.34):
                kind="nutrient_verynear+text"; score=1-r.nut_rms
            if kind: scored.append((score,int(r.a),int(r.b),kind,r.ing_jac,r.name_jac,r.nut_rms))
        scored.sort(reverse=True); skipped=0
        for sc,a,b,kind,ij,nj,rms in scored:
            ra,rb=uf.find(a),uf.find(b)
            if ra==rb: continue
            if uf.sz[ra]+uf.sz[rb]>200: skipped+=1; continue
            uf.union(a,b); edges[kind]+=1
            edge_rows.append((a,b,kind,ij,nj,rms))
        codes=pd.factorize(np.array([uf.find(i) for i in range(len(df))]))[0]
        sizes=pd.Series(codes).value_counts()
        tmp=pd.DataFrame({"g":codes,"y":y}); mc=tmp.groupby("g").y.nunique(); sz=tmp.groupby("g").size()
        stats={"grouping":label,"ij_thr":ij_thr,"nj_thr":nj_thr,"rms_c":rms_c,"ij_c":ij_c,"rms_d":rms_d,
          "n_families":int(len(sizes)),"products_size_ge2":int(sizes[sizes>=2].sum()),
          "share_size_ge2":float(sizes[sizes>=2].sum()/len(df)),"max_size":int(sizes.max()),
          "families_size_ge2":int((sizes>=2).sum()),"skipped_cap":skipped,
          "multi_class_ge2":int(((mc>1)&(sz>=2)).sum()),
          "share_multi_class_ge2":float(((mc>1)&(sz>=2)).sum()/max(1,(sz>=2).sum())),
          **{f"edges_{k}":int(v) for k,v in edges.items()}}
        log(label,stats)
        return codes,stats,edge_rows

    variants=[build(0.85,0.70,0.07,0.55,0.035,"v2_strictish"),
              build(0.80,0.60,0.10,0.50,0.05,"v2_primary"),
              build(0.70,0.50,0.15,0.40,0.07,"v2_loose")]
    loose=pd.read_parquet(f"{BASE}/robustness/calibration/loose_assignment_analytic.parquet")
    assert (loose.code.values==df.code.values).all()
    # strict/loose reference stats
    def ref_stats(codes,label):
        sizes=pd.Series(codes).value_counts()
        tmp=pd.DataFrame({"g":codes,"y":y}); mc=tmp.groupby("g").y.nunique(); sz=tmp.groupby("g").size()
        return {"grouping":label,"n_families":int(len(sizes)),"products_size_ge2":int(sizes[sizes>=2].sum()),
          "share_size_ge2":float(sizes[sizes>=2].sum()/len(df)),"max_size":int(sizes.max()),
          "families_size_ge2":int((sizes>=2).sum()),"multi_class_ge2":int(((mc>1)&(sz>=2)).sum()),
          "share_multi_class_ge2":float(((mc>1)&(sz>=2)).sum()/max(1,(sz>=2).sum()))}
    stats=[ref_stats(df.family_id.values,"strict_original"),
           ref_stats(loose.loose_family_id.values,"loose_previous")]+[v[1] for v in variants]
    pd.DataFrame(stats).to_csv(f"{OUT}/t2_grouping_stats.csv",index=False)
    codes_v2,_,edge_rows=variants[1]
    np.savez(f"{OUT}/t2_v2_assignment.npz",code=df.code.values,v2_family_id=codes_v2,
             strict_family_id=df.family_id.values,loose_family_id=loose.loose_family_id.values)
    # audit sample: 80 newly merged pairs stratified by edge kind (exclude exact, include some)
    er=[e for e in edge_rows if len(e)==6]
    rng=np.random.default_rng(7); audit=[]
    byk=collections.defaultdict(list)
    for e in er: byk[e[2]].append(e)
    for kind,lst in byk.items():
        k=min(len(lst),25 if kind!="ingredient_fingerprint" else 20)
        sel=[lst[i] for i in rng.choice(len(lst),size=k,replace=False)]
        for a,b,kind,ij,nj,rms in sel:
            audit.append({"edge_kind":kind,"ing_jac":ij,"name_jac":nj,"nut_rms":rms,
              "brand":df.brand_norm.iat[a],"top_category":df.top_category.iat[a],
              "nova_a":int(y[a]+1),"nova_b":int(y[b]+1),"same_nova":bool(y[a]==y[b]),
              "name_a":df.product_name.iat[a],"name_b":df.product_name.iat[b],
              "ing_a":str(df.ingredients_text.iat[a])[:220],"ing_b":str(df.ingredients_text.iat[b])[:220],
              **{f"{c}_a":df[c].iat[a] for c in PANEL9[:4]},**{f"{c}_b":df[c].iat[b] for c in PANEL9[:4]}})
    aud=pd.DataFrame(audit); aud.to_csv(f"{OUT}/t2_audit_sample.csv",index=False)
    log("audit",len(aud),aud.groupby("edge_kind").same_nova.agg(["count","mean"]).to_dict())
    # rerun best nutrient + ingredient under strict/loose/v2, seed42
    Xexp,_=nut_matrix(df,ALLNUT,eng=True); texts=df.ingredients_text.fillna("").values
    rows_out=[]
    for label,codes in [("strict_original",df.family_id.values),
                        ("loose_previous",loose.loose_family_id.values),
                        ("v2_primary",codes_v2)]:
        tr,ca,te=group_split(codes,42)
        # leakage check: family overlap (must be 0 by construction)
        assert not (set(codes[tr])&set(codes[te]))
        m=fit_lgbm(Xexp[tr],y[tr]); p=proba(m,Xexp[te])
        r={"grouping":label,"model":"lgbm_expanded19","seed":42,"n_train":len(tr),"n_cal":len(ca),"n_test":len(te),**metrics(y[te],p)}
        rows_out.append(r); log(label,"nutrient",round(r["accuracy"],4),round(r["macro_f1"],4))
        vec=FeatureUnion([("w",TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=50000,sublinear_tf=True)),
                          ("c",TfidfVectorizer(lowercase=True,analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=50000,sublinear_tf=True))])
        pipe=make_pipeline(vec,LogisticRegression(C=10,max_iter=1000,n_jobs=2))
        pipe.fit(texts[tr],y[tr]); p=pipe.predict_proba(texts[te])
        # align classes
        full=np.zeros((len(te),4)); full[:,pipe.classes_]=p
        r={"grouping":label,"model":"tfidf_word_char_C10","seed":42,"n_train":len(tr),"n_cal":len(ca),"n_test":len(te),**metrics(y[te],full)}
        rows_out.append(r); log(label,"ingredient",round(r["accuracy"],4),round(r["macro_f1"],4))
        pd.DataFrame(rows_out).to_csv(f"{OUT}/t2_split_rerun.csv",index=False)
    log("T2 DONE")

# ---------------- FNDDS domain adaptation ----------------
def fndds_panel9():
    f=pd.read_csv(f"{BASE}/data_inspection/FNDDS_2009-10_Training_Data.csv",low_memory=False)
    lab=f[f.novaclass.isin([1,2,3,4])].copy().reset_index(drop=True); fy=lab.novaclass.astype(int).values-1
    def inv(col):
        v=lab[col].astype(float).values; return np.where(v<=-19.9,0.0,np.exp(v))
    prot,carb,fat,sug,fib,sat=inv("Protein"),inv("Carbohydrate"),inv("Total Fat"),inv("Sugars, total"),inv("Fiber, total dietary"),inv("Fatty acids, total saturated")
    sod=inv("Sodium")/1000.; energy=4*prot+4*carb+9*fat+2*fib
    fmap={"energy-kcal_100g":energy,"proteins_100g":prot,"carbohydrates_100g":carb,"sugars_100g":sug,
     "fat_100g":fat,"saturated-fat_100g":sat,"fiber_100g":fib,"salt_100g":sod*2.5,"sodium_100g":sod}
    nut99=list(f.columns[:99]); LX=lab[nut99].astype(float).values
    prof=pd.factorize(pd.Series(list(map(tuple,np.round(LX,6)))))[0]
    return lab,fy,pd.DataFrame(fmap),prof

def t3():
    lab,fy,fframe,prof=fndds_panel9()
    FX9,_=nut_matrix(fframe,PANEL9,eng=True)
    X9,_=nut_matrix(df,PANEL9,eng=True)
    tr,ca,te=group_split(df.family_id.values,42); off=np.concatenate([tr,ca])
    ftr,fca,fte=group_split(prof,42)
    log("OFF train",len(off),"FNDDS tr/ca/te",len(ftr),len(fca),len(fte),
        "fte class",np.bincount(fy[fte],minlength=4))
    rows=[]; preds={}
    def add(method,p,note=""):
        r={"method":method,"n_test":len(fte),**metrics(fy[fte],p),"note":note}
        rows.append(r); preds[method]=p; log(method,round(r["accuracy"],4),round(r["macro_f1"],4))
        pd.DataFrame(rows).to_csv(f"{OUT}/t3_domain_adaptation.csv",index=False)
    # 1 OFF only
    m=fit_lgbm(X9[off],y[off]); add("OFF_only_lgbm_panel9",proba(m,FX9[fte]),"same regime as prior OFF_only_external")
    # domain classifier + importance weights (FNDDS train only)
    Xo=X9[off][:,:9]; Xf=FX9[ftr][:,:9]
    Xall=np.vstack([Xo,Xf]); dall=np.r_[np.zeros(len(Xo)),np.ones(len(Xf))]
    # split domain data for AUC diagnostic (stratified-ish random)
    rng=np.random.default_rng(3); idx=rng.permutation(len(Xall)); cut=int(.8*len(idx))
    dc=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,class_weight="balanced"))
    dc.fit(Xall[idx[:cut]],dall[idx[:cut]])
    auc=roc_auc_score(dall[idx[cut:]],dc.predict_proba(Xall[idx[cut:]])[:,1])
    log("domain classifier AUC (held-out)",round(float(auc),4))
    dc.fit(Xall,dall); pd_off=dc.predict_proba(Xo)[:,1]
    for clip in [(0.1,10.0),(0.2,5.0)]:
        w=np.clip(pd_off/np.clip(1-pd_off,1e-6,1),*clip); w=w/w.mean()
        log("IW clip",clip,"w quantiles",np.quantile(w,[0,.25,.5,.75,.99,1]).round(3),"ESS",float(w.sum()**2/(w**2).sum()))
        m=fit_lgbm(X9[off],y[off],w=w); add(f"OFF_importance_weighted_clip{clip[0]}-{clip[1]}",proba(m,FX9[fte]),
            f"domain-clf AUC {auc:.3f}; ESS {w.sum()**2/(w**2).sum():.0f}")
    # CORAL on 9 log nutrients
    def coral(Xs,Xt,reg=1.0):
        ms,mt=Xs.mean(0),Xt.mean(0)
        Cs=np.cov(Xs,rowvar=False)+reg*np.eye(Xs.shape[1])
        Ct=np.cov(Xt,rowvar=False)+reg*np.eye(Xt.shape[1])
        def mp(C,p):
            ev,evec=np.linalg.eigh(C); return evec@np.diag(np.clip(ev,1e-8,None)**p)@evec.T
        return (Xs-ms)@mp(Cs,-0.5)@mp(Ct,0.5)+mt
    for reg in [1.0,0.1]:
        Xc=coral(Xo,Xf,reg=reg)
        m=fit_lgbm(Xc,y[off]); add(f"OFF_CORAL_reg{reg}",proba(m,FX9[fte][:,:9]),"9 log nutrients only, no ratio feats")
    # quantile harmonization OFF->FNDDS-train per feature (9 log nutrients)
    from sklearn.preprocessing import QuantileTransformer
    # map: fit QT on OFF (to uniform), inverse via FNDDS empirical quantiles
    Xq=np.empty_like(Xo)
    for j in range(9):
        qs=np.quantile(Xo[:,j],np.linspace(0,1,501)); qt=np.quantile(Xf[:,j],np.linspace(0,1,501))
        Xq[:,j]=np.interp(Xo[:,j],qs,qt)
    m=fit_lgbm(Xq,y[off]); add("OFF_quantile_harmonized_to_FNDDS_train",proba(m,FX9[fte][:,:9]),"9 log nutrients only")
    # OFF+FNDDS train weights
    for mult in [1,10,30]:
        Xa=np.vstack([X9[off],FX9[ftr]]); ya=np.concatenate([y[off],fy[ftr]])
        w=np.concatenate([np.ones(len(off)),np.full(len(ftr),float(mult))])
        m=fit_lgbm(Xa,ya,w=w); add(f"OFF_plus_FNDDS_train_x{mult}",proba(m,FX9[fte]))
    # class-balanced FNDDS x10 (balance within FNDDS part)
    cnt=np.bincount(fy[ftr],minlength=4).astype(float); cw=len(ftr)/(4*cnt)
    Xa=np.vstack([X9[off],FX9[ftr]]); ya=np.concatenate([y[off],fy[ftr]])
    w=np.concatenate([np.ones(len(off)),10*cw[fy[ftr]]])
    m=fit_lgbm(Xa,ya,w=w); add("OFF_plus_FNDDS_train_x10_classbalanced",proba(m,FX9[fte]))
    m=fit_lgbm(FX9[ftr],fy[ftr]); add("FNDDS_train_only_panel9",proba(m,FX9[fte]))
    # panel harmonization sensitivity (OFF-only, predeclared variants, fte only)
    variants={}
    variants["drop_salt_keep_sodium"]=[c for c in PANEL9 if c!="salt_100g"]
    variants["drop_sodium_keep_salt"]=[c for c in PANEL9 if c!="sodium_100g"]
    variants["drop_energy_derived"]=[c for c in PANEL9 if c!="energy-kcal_100g"]
    variants["drop_fiber"]=[c for c in PANEL9 if c!="fiber_100g"]
    variants["core6_protein_carb_sugar_fat_sat_sodium"]=["proteins_100g","carbohydrates_100g","sugars_100g","fat_100g","saturated-fat_100g","sodium_100g"]
    for name,panel in variants.items():
        Xo2,_=nut_matrix(df,panel,eng=True); Xf2,_=nut_matrix(fframe,panel,eng=True)
        m=fit_lgbm(Xo2[off],y[off]); add(f"harmonization_{name}",proba(m,Xf2[fte]),"OFF-only sensitivity")
    # OFF energy recomputed Atwater 4/4/9/2 to match FNDDS derivation
    df2=df.copy(); df2["energy-kcal_100g"]=4*df2["proteins_100g"]+4*df2["carbohydrates_100g"]+9*df2["fat_100g"]+2*df2["fiber_100g"]
    Xo2,_=nut_matrix(df2,PANEL9,eng=True)
    m=fit_lgbm(Xo2[off],y[off]); add("harmonization_OFF_energy_Atwater_recomputed",proba(m,FX9[fte]))
    # OFF salt forced =2.5*sodium
    df3=df.copy(); df3["salt_100g"]=2.5*df3["sodium_100g"]
    Xo3,_=nut_matrix(df3,PANEL9,eng=True)
    m=fit_lgbm(Xo3[off],y[off]); add("harmonization_OFF_salt_eq_2.5_sodium",proba(m,FX9[fte]))
    # paired bootstrap macro diff vs OFF only
    base=preds["OFF_only_lgbm_panel9"].argmax(1); rng=np.random.default_rng(11); brows=[]
    for name,p in preds.items():
        if name=="OFF_only_lgbm_panel9": continue
        pred=p.argmax(1); diffs=[]
        for _ in range(1000):
            ii=rng.integers(0,len(fte),len(fte))
            diffs.append(f1_score(fy[fte][ii],pred[ii],average="macro",zero_division=0)
                         -f1_score(fy[fte][ii],base[ii],average="macro",zero_division=0))
        brows.append({"method":name,"macro_diff_vs_OFF_only":float(np.mean(diffs)),
          "ci95_lo":float(np.quantile(diffs,.025)),"ci95_hi":float(np.quantile(diffs,.975))})
    pd.DataFrame(brows).to_csv(f"{OUT}/t3_paired_bootstrap_vs_offonly.csv",index=False)
    # shift diagnostics
    diag=[]
    for j,c in enumerate(PANEL9):
        diag.append({"nutrient":c,"OFF_median_raw":float(df[c].median()),"FNDDS_median_raw":float(fframe[c].median()),
          "OFF_log_mean":float(Xo[:,j].mean()),"FNDDS_log_mean":float(Xf[:,j].mean()),
          "std_mean_diff":float((Xf[:,j].mean()-Xo[:,j].mean())/Xo[:,j].std())})
    pd.DataFrame(diag).to_csv(f"{OUT}/t3_shift_diagnostics.csv",index=False)
    json.dump({"domain_auc":float(auc),"n_off_train":int(len(off)),"n_fndds_train":int(len(ftr)),
               "n_fndds_cal":int(len(fca)),"n_fndds_test":int(len(fte)),
               "fte_class_counts":np.bincount(fy[fte],minlength=4).tolist()},
              open(f"{OUT}/t3_meta.json","w"),indent=1)
    log("T3 DONE")

# ---------------- Missingness in analytic sample ----------------
def t4a():
    tr,ca,te=group_split(df.family_id.values,42)
    Xexp,names=nut_matrix(df,ALLNUT,eng=True)
    X9,_=nut_matrix(df,PANEL9,eng=True)
    miss=np.isnan(df[ALLNUT].astype(float).values).astype(float)
    rows=[]
    def add(method,Xtr,Xte,note=""):
        m=fit_lgbm(Xtr,y[tr]); p=proba(m,Xte)
        r={"method":method,"n_train":len(tr),"n_test":len(te),**metrics(y[te],p),"note":note}
        rows.append(r); log(method,round(r["accuracy"],4),round(r["macro_f1"],4))
        pd.DataFrame(rows).to_csv(f"{OUT}/t4a_missingness_analytic.csv",index=False)
    add("panel9_complete_lgbm",X9[tr],X9[te])
    add("expanded19_native_nan_lgbm",Xexp[tr],Xexp[te],"headline config")
    add("expanded19_native_nan_plus_missing_indicators",np.hstack([Xexp,miss])[tr],np.hstack([Xexp,miss])[te])
    imp=SimpleImputer(strategy="median"); Ximp=imp.fit_transform(Xexp[tr]); Ximp_te=imp.transform(Xexp[te])
    add("expanded19_median_impute_trainonly",Ximp,Ximp_te)
    add("expanded19_median_impute_plus_indicators",np.hstack([Ximp,miss[tr]]),np.hstack([Ximp_te,miss[te]]))
    # completeness of expanded panel per class + performance by completeness stratum (native model)
    comp=1-miss.mean(1)
    m=fit_lgbm(Xexp[tr],y[tr]); p=proba(m,Xexp[te]); pred=p.argmax(1)
    srows=[]
    for lab,mask in [("expanded_complete_all19",comp[te]==1),("comp>=0.75",comp[te]>=.75),
                     ("0.5<=comp<0.75",(comp[te]>=.5)&(comp[te]<.75)),("comp<0.5",comp[te]<.5)]:
        if mask.sum()>30:
            srows.append({"stratum":lab,"n_test":int(mask.sum()),
              "accuracy":float(accuracy_score(y[te][mask],pred[mask])),
              "macro_f1":float(f1_score(y[te][mask],pred[mask],average="macro",zero_division=0))})
    pd.DataFrame(srows).to_csv(f"{OUT}/t4a_performance_by_expanded_completeness.csv",index=False)
    crows=[]
    for k in range(4):
        mk=y==k
        crows.append({"nova":k+1,"n":int(mk.sum()),"expanded_mean_completeness":float(comp[mk].mean()),
          **{f"present_{c}":float(1-miss[mk,j].mean()) for j,c in enumerate(ALLNUT)}})
    pd.DataFrame(crows).to_csv(f"{OUT}/t4a_expanded_completeness_by_class.csv",index=False)
    log("T4a DONE",srows)

# ---------------- Incomplete products from raw data ----------------
def t4b():
    RAW=f"{BASE}/stage1/en.openfoodfacts.org.products.csv.gz"
    WANTED=["code","product_name","brands","categories_tags","countries_tags","ingredients_text",
            "nova_group","completeness","created_t","last_modified_t"]+ALLNUT
    chunks=[]; total=0
    for ch in pd.read_csv(RAW,sep="\t",usecols=WANTED,dtype=str,chunksize=250000,
                          low_memory=False,quoting=csv.QUOTE_NONE,on_bad_lines="skip"):
        total+=len(ch)
        ch=ch[pd.to_numeric(ch.nova_group,errors="coerce").isin([1,2,3,4])]
        def nonempty(s): return s.notna()&(s.astype(str).str.strip()!="")&(s.astype(str).str.lower()!="nan")
        ch=ch[nonempty(ch.brands)&nonempty(ch.categories_tags)&nonempty(ch.product_name)&nonempty(ch.ingredients_text)]
        chunks.append(ch); log("raw chunk total",total,"kept so far",sum(len(c) for c in chunks))
    d=pd.concat(chunks,ignore_index=True); del chunks
    for c in ["nova_group","completeness","created_t","last_modified_t"]+ALLNUT:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    log("step5 pool (brand/cat/name/ingredients)",len(d),d.nova_group.value_counts().sort_index().to_dict())
    # plausible ranges where present (same rules as stage1, applied per present value)
    mask=pd.Series(True,index=d.index)
    for c in PANEL9:
        hi=900 if c=="energy-kcal_100g" else 40 if c=="sodium_100g" else 100
        mask&=d[c].isna()|d[c].between(0,hi)
    mask&=d["sugars_100g"].isna()|d["carbohydrates_100g"].isna()|(d["sugars_100g"]<=d["carbohydrates_100g"]+1)
    mask&=d["saturated-fat_100g"].isna()|d["fat_100g"].isna()|(d["saturated-fat_100g"]<=d["fat_100g"]+1)
    d=d[mask].sort_values("last_modified_t").drop_duplicates("code",keep="last").reset_index(drop=True)
    log("after plausible+dedup",len(d))
    d["panel9_present"]=d[PANEL9].notna().sum(1)
    d["panel9_complete"]=d.panel9_present==9
    # retention table
    rrows=[]
    for k in [1,2,3,4]:
        sub=d[d.nova_group==k]
        rrows.append({"nova":k,"step5_plausible_n":len(sub),
          "panel9_complete_n":int(sub.panel9_complete.sum()),
          "retention_complete_pct":float(100*sub.panel9_complete.mean()),
          "ge5_of_panel9_n":int((sub.panel9_present>=5).sum()),
          "retention_ge5_pct":float(100*(sub.panel9_present>=5).mean()),
          "ge7_of_panel9_n":int((sub.panel9_present>=7).sum()),
          "mean_panel9_present":float(sub.panel9_present.mean()),
          **{f"present_{c}":float(sub[c].notna().mean()) for c in PANEL9}})
    pd.DataFrame(rrows).to_csv(f"{OUT}/t4b_retention_by_class.csv",index=False)
    log(pd.DataFrame(rrows)[["nova","step5_plausible_n","retention_complete_pct","retention_ge5_pct"]].to_string())
    # family key same construction (simplified name stem: reuse analytic columns logic)
    FLAVOUR=set("vanilla chocolate strawberry banana apple orange lemon lime mint coffee caramel hazelnut almond peanut coconut mango pineapple raspberry blueberry cherry peach pear grape melon cinnamon ginger honey milk cream cheese butter tomato chicken beef pork salmon tuna original classic natural bio organic light zero diet unsweetened sweetened spicy hot mild sweet sour salty smoked grilled roasted baked fried crispy crunchy smooth creamy fruity tropical berry citrus herbs garlic onion pepper chili curry bbq barbecue ketchup mustard mayo mayonnaise".split())
    VARIANT=set("mini maxi family pack multipack duo trio xl xxl small medium large new improved recipe limited edition special premium deluxe select finest quality value economy".split())
    UNITS=set("g kg mg ml l cl dl oz lb pcs pc pack packs x".split())
    def norm_text(s):
        if pd.isna(s): return ""
        s=unicodedata.normalize("NFKD",str(s)).lower()
        s="".join(c for c in s if not unicodedata.combining(c))
        s=re.sub(r"[^0-9a-z\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0e00-\u0e7f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af ]+"," ",s)
        return re.sub(r"\s+"," ",s).strip()
    d["brand_norm"]=d.brands.astype(str).str.split(",").str[0].map(norm_text)
    def stem(name,brand):
        bt=set(brand.split()); out=[]
        for t in norm_text(name).split():
            if t in bt or t in FLAVOUR or t in VARIANT or t in UNITS: continue
            if re.fullmatch(r"\d+([.,]\d+)?",t) or re.fullmatch(r"\d+(g|kg|mg|ml|l|cl|oz|lb|pcs?)",t): continue
            if len(t)<=1: continue
            out.append(t)
        return " ".join(out)
    d["name_stem"]=[stem(n,b) for n,b in zip(d.product_name,d.brand_norm)]
    d.loc[d.name_stem=="","name_stem"]=d.loc[d.name_stem=="","product_name"].map(norm_text)
    d["top_category"]=d.categories_tags.astype(str).str.split(",").str[0].str.strip()
    d["family_key"]=d.brand_norm+" | "+d.name_stem+" | "+d.top_category
    d["family_id"]=pd.factorize(d.family_key)[0]
    # expanded pool: >=5 of panel9 present
    pool=d[d.panel9_present>=5].reset_index(drop=True)
    log("expanded pool >=5/9",len(pool),pool.nova_group.value_counts().sort_index().to_dict(),
        "complete share",float(pool.panel9_complete.mean()))
    pool.to_parquet(f"{OUT}/t4b_expanded_pool_ge5.parquet")
    # stratified family sample 150k by majority nova x complete-share bucket
    fam=pool.groupby("family_id").agg(size=("code","size"),
        maj=("nova_group",lambda s:s.value_counts().idxmax()),
        comp_share=("panel9_complete","mean")).reset_index()
    fam["bucket"]=pd.cut(fam.comp_share,[-.01,.01,.99,1.01],labels=["all_incomplete","mixed","all_complete"])
    fam=fam.sample(frac=1,random_state=42); target=150000; chosen=[]
    for (nova,b),g in fam.groupby(["maj","bucket"],observed=True):
        quota=target*g["size"].sum()/len(pool); acc=0
        for _,r in g.iterrows():
            if acc>=quota: break
            chosen.append(r.family_id); acc+=r["size"]
    ana=pool[pool.family_id.isin(chosen)].reset_index(drop=True)
    log("expanded analytic sample",len(ana),ana.nova_group.value_counts().sort_index().to_dict(),
        "complete",float(ana.panel9_complete.mean()))
    ana.to_parquet(f"{OUT}/t4b_expanded_analytic_150k.parquet")
    yy=ana.nova_group.astype(int).values-1
    tr,ca,te=group_split(ana.family_id.values,42)
    X,_=nut_matrix(ana,PANEL9,eng=True)
    miss=np.isnan(ana[PANEL9].astype(float).values).astype(float)
    rows=[]; preds={}
    def add(method,Xtr,ytr,w=None,note=""):
        m=fit_lgbm(Xtr,ytr,w=w)
        # Xte aligned by method handled by caller via closure variable
        p=proba(m,add.Xte); preds[method]=p
        r={"method":method,"n_train":len(ytr),"n_test":len(te),**metrics(yy[te],p),"note":note}
        rows.append(r); log(method,round(r["accuracy"],4),round(r["macro_f1"],4))
        pd.DataFrame(rows).to_csv(f"{OUT}/t4b_expanded_sample_models.csv",index=False)
        return m
    add.Xte=X[te]; add("expanded_ge5_panel9_native_nan",X[tr],yy[tr])
    add.Xte=np.hstack([X,miss])[te]; add("expanded_ge5_plus_missing_indicators",np.hstack([X,miss])[tr],yy[tr])
    imp=SimpleImputer(strategy="median"); Ximp_tr=imp.fit_transform(X[tr]); add.Xte=imp.transform(X[te])
    add("expanded_ge5_median_impute_trainonly",Ximp_tr,yy[tr])
    add.Xte=np.hstack([imp.transform(X[te]),miss[te]])
    add("expanded_ge5_median_plus_indicators",np.hstack([Ximp_tr,miss[tr]]),yy[tr])
    # complete-case training only (within expanded sample), tested on all / incomplete
    trc=tr[ana.panel9_complete.values[tr]]
    add.Xte=X[te]; add("complete_case_train_only_test_all",X[trc],yy[trc],
                        note=f"train complete n={len(trc)}")
    # IPW: P(complete|class, completeness, n_present_expanded) fit on train pool
    ana["exp_present"]=ana[ALLNUT].notna().sum(1)
    Z=np.column_stack([np.eye(4)[yy],ana.completeness.fillna(0).values,ana.exp_present.values/19.0])
    ipc=LogisticRegression(C=1.0,max_iter=1000).fit(Z[tr],ana.panel9_complete.values[tr])
    ps=np.clip(ipc.predict_proba(Z[trc])[:,1],0.02,1)
    w=1/ps; w=w/w.mean()
    log("IPW weights quantiles",np.quantile(w,[0,.5,.99,1]).round(2),"ESS",float(w.sum()**2/(w**2).sum()))
    add.Xte=X[te]; add("complete_case_train_IPW_to_expanded_pool",X[trc],yy[trc],w=w,
                        note="IPW for completeness given class+completeness+expanded presence")
    # stratum performance for each model: complete vs incomplete test
    srows=[]
    for method,p in preds.items():
        pred=p.argmax(1)
        for lab,mask in [("test_complete",ana.panel9_complete.values[te]),
                         ("test_incomplete",~ana.panel9_complete.values[te])]:
            srows.append({"method":method,"stratum":lab,"n":int(mask.sum()),
              "accuracy":float(accuracy_score(yy[te][mask],pred[mask])),
              "macro_f1":float(f1_score(yy[te][mask],pred[mask],average="macro",zero_division=0)),
              **{f"recall_nova{k+1}":float(((pred[mask]==k)&(yy[te][mask]==k)).sum()/max(1,(yy[te][mask]==k).sum())) for k in range(4)}})
    pd.DataFrame(srows).to_csv(f"{OUT}/t4b_performance_complete_vs_incomplete.csv",index=False)
    json.dump({"step5_plausible_n":int(len(d)),"pool_ge5_n":int(len(pool)),
               "analytic_n":int(len(ana)),"analytic_complete_share":float(ana.panel9_complete.mean()),
               "pool_class_counts":pool.nova_group.value_counts().sort_index().astype(int).to_dict()},
              open(f"{OUT}/t4b_meta.json","w"),indent=1)
    log("T4b DONE")

if __name__=="__main__":
    {"t2":t2,"t3":t3,"t4a":t4a,"t4b":t4b}[sys.argv[1]]()
