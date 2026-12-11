#!/usr/bin/env python3
"""Family grouping threshold + cross-brand sensitivity, seed 42 headline configs.
Rebuilds v2 variants from saved candidate pairs; adds barcode-independent
cross-brand near-duplicate edges on top of v2 primary; reruns nutrient
LightGBM expanded19 (raw) and ingredient TF-IDF balanced C10 (raw), matching
t2_split_rerun conventions. Each grouping has its own grouped split, so values
are sensitivity values, not paired comparisons.
"""
import os, sys, json, re, time, pickle, collections, unicodedata, warnings
warnings.filterwarnings("ignore"); os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np, pandas as pd
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "09_family_sensitivity.py")).read()
exec(src.split("# ---------------- Family grouping")[0])  # df,y,PANEL9,ALLNUT,group_split,metrics,nut_matrix,fit_lgbm,proba,OUT,log
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression

ROUT=os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "appendix_analyses")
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

P=pickle.load(open(f"{OUT}/t2_candidate_pairs.pkl","rb"))
log("candidate pairs",len(P))
def build(ij_thr,nj_thr,rms_c,ij_c,rms_d,label):
    uf=UF(len(df)); edges=collections.Counter()
    for idx in df.groupby("family_id").indices.values():
        for j in idx[1:]: uf.union(int(idx[0]),int(j))
    d=collections.defaultdict(list)
    for i,k in enumerate(zip(df.brand_norm,*[df[c].round(6) for c in PANEL9])): d[k].append(i)
    for idx in d.values():
        for j in idx[1:]:
            if uf.union(idx[0],j): edges["exact_nutrient_brand"]+=1
    scored=[]
    for r in P.itertuples(index=False):
        kind=None; score=0
        if r.ing_jac>=ij_thr and r.ing_shared>=3: kind="ingredient_fingerprint"; score=r.ing_jac
        elif r.name_jac>=nj_thr and r.name_shared>=2: kind="name_stem"; score=r.name_jac
        elif r.same_topcat and r.nut_rms<=rms_c and r.ing_jac>=ij_c and r.ing_shared>=2:
            kind="nutrient_neardup+ingredient"; score=1-r.nut_rms
        elif r.same_topcat and r.nut_rms<=rms_d and (r.ing_jac>=0.30 or r.name_jac>=0.34):
            kind="nutrient_verynear+text"; score=1-r.nut_rms
        if kind: scored.append((score,int(r.a),int(r.b),kind))
    scored.sort(reverse=True); skipped=0
    for sc,a,b,kind in scored:
        ra,rb=uf.find(a),uf.find(b)
        if ra==rb: continue
        if uf.sz[ra]+uf.sz[rb]>200: skipped+=1; continue
        uf.union(a,b); edges[kind]+=1
    codes=pd.factorize(np.array([uf.find(i) for i in range(len(df))]))[0]
    return codes,edges,skipped

def stats(codes,label,extra=None):
    sizes=pd.Series(codes).value_counts()
    tmp=pd.DataFrame({"g":codes,"y":y}); mc=tmp.groupby("g").y.nunique(); sz=tmp.groupby("g").size()
    s=dict(grouping=label,n_families=int(len(sizes)),products_size_ge2=int(sizes[sizes>=2].sum()),
      share_size_ge2=float(sizes[sizes>=2].sum()/len(df)),max_size=int(sizes.max()),
      families_size_ge2=int((sizes>=2).sum()),multi_class_ge2=int(((mc>1)&(sz>=2)).sum()),
      share_multi_class_ge2=float(((mc>1)&(sz>=2)).sum()/max(1,(sz>=2).sum())))
    if extra: s.update(extra)
    log(label,{k:(round(v,4) if isinstance(v,float) else v) for k,v in s.items()})
    return s

variants={}
for args,label in [((0.85,0.70,0.07,0.55,0.035),"v2_strictish"),
                   ((0.80,0.60,0.10,0.50,0.05),"v2_primary_rebuilt"),
                   ((0.70,0.50,0.15,0.40,0.07),"v2_loose")]:
    codes,edges,sk=build(*args,label); variants[label]=codes
    log(label,"edges",dict(edges),"skipped_cap",sk)

# ---- cross-brand near-duplicate edges (barcode-independent: product code unused) ----
STOP=set("the and with de la le les du des en au aux et di da do das dos con para por und mit von der die das den".split())
def toks(s):
    if pd.isna(s): return frozenset()
    s=unicodedata.normalize('NFKD',str(s).lower()); s=''.join(c for c in s if not unicodedata.combining(c))
    return frozenset(t for t in re.findall(r'[a-zа-яё0-9]{3,}',s) if t not in STOP and not t.isdigit())
log("tokenising ingredients/names for cross-brand candidates")
ing=[toks(s) for s in df.ingredients_text.values]
nam=[toks(s) for s in df.name_stem.values]
Xn=np.log1p(np.clip(df[PANEL9].astype(float).values,0,None))
med=np.median(Xn,axis=0); iqr=np.quantile(Xn,.75,axis=0)-np.quantile(Xn,.25,axis=0); iqr[iqr==0]=1
Z=(Xn-med)/iqr
brand=df.brand_norm.fillna("").values; cat=df.top_category.fillna("").values
cand=set()
def add_groups(keys,minsize=2,maxsize=80):
    d=collections.defaultdict(list)
    for i,k in enumerate(keys):
        if k is not None: d[k].append(i)
    ng=0
    for idx in d.values():
        if minsize<=len(idx)<=maxsize:
            ng+=1
            for ii in range(len(idx)):
                for jj in range(ii+1,len(idx)):
                    a,b=idx[ii],idx[jj]
                    if brand[a]!=brand[b]: cand.add((min(a,b),max(a,b)))
    return ng
# exact ingredient token fingerprint + category
g1=add_groups([(cat[i],ing[i]) if len(ing[i])>=3 else None for i in range(len(df))])
# same name stem + category (different brand)
g2=add_groups([(cat[i],nam[i]) if len(nam[i])>=2 else None for i in range(len(df))])
# exact panel-9 profile + category (different brand)
panel_keys=list(zip(cat,*[df[c].round(6).values for c in PANEL9]))
g3=add_groups(panel_keys)
log("cross-brand candidate groups",g1,g2,g3,"pairs",len(cand))
edges_xb=[]
for a,b in cand:
    ia,ib=ing[a],ing[b]; na,nb=nam[a],nam[b]
    ij=len(ia&ib)/len(ia|ib) if ia and ib else 0.0
    nj=len(na&nb)/len(na|nb) if na and nb else 0.0
    rms=float(np.sqrt(np.mean((Z[a]-Z[b])**2)))
    kind=None; score=0
    if ij>=0.90 and len(ia&ib)>=3: kind="xb_ingredient_fingerprint"; score=ij
    elif nj>=0.80 and len(na&nb)>=2 and ij>=0.50: kind="xb_name+ingredient"; score=nj
    elif rms<=0.05 and ij>=0.50: kind="xb_nutrient_verynear+ingredient"; score=1-rms
    if kind: edges_xb.append((score,a,b,kind,ij,nj,rms))
edges_xb.sort(reverse=True)
log("cross-brand qualifying edges",len(edges_xb),collections.Counter(e[3] for e in edges_xb))
# audit sample of cross-brand edges
rng=np.random.default_rng(11); audit=[]
byk=collections.defaultdict(list)
for e in edges_xb: byk[e[3]].append(e)
for kind,lst in byk.items():
    sel=[lst[i] for i in rng.choice(len(lst),size=min(25,len(lst)),replace=False)]
    for sc,a,b,kind,ij,nj,rms in sel:
        audit.append(dict(edge_kind=kind,ing_jac=ij,name_jac=nj,nut_rms=rms,
          brand_a=brand[a],brand_b=brand[b],top_category=cat[a],
          nova_a=int(y[a]+1),nova_b=int(y[b]+1),same_nova=bool(y[a]==y[b]),
          name_a=df.product_name.iat[a],name_b=df.product_name.iat[b]))
aud=pd.DataFrame(audit); aud.to_csv(f"{ROUT}/crossbrand_audit_sample.csv",index=False)
if len(aud): log("xb audit same-NOVA by kind",aud.groupby("edge_kind").same_nova.agg(["count","mean"]).round(3).to_dict())

def add_edges(base_codes,edge_list,label):
    uf=UF(len(df))
    for idx in pd.Series(base_codes).groupby(base_codes).indices.values():
        for j in idx[1:]: uf.union(int(idx[0]),int(j))
    added=collections.Counter(); skipped=0
    for sc,a,b,kind,*_ in edge_list:
        ra,rb=uf.find(a),uf.find(b)
        if ra==rb: continue
        if uf.sz[ra]+uf.sz[rb]>200: skipped+=1; continue
        uf.union(a,b); added[kind]+=1
    codes=pd.factorize(np.array([uf.find(i) for i in range(len(df))]))[0]
    log(label,"added",dict(added),"skipped_cap",skipped)
    return codes,dict(added),skipped

z=np.load(f"{OUT}/t2_v2_assignment.npz",allow_pickle=True)
assert (z["code"]==df.code.values).all()
xb_codes,xb_added,xb_skip=add_edges(z["v2_family_id"],edges_xb,"v2_plus_crossbrand")
variants["v2_plus_crossbrand"]=xb_codes
np.savez(f"{ROUT}/family_assignments_sensitivity.npz",code=df.code.values,
         v2_strictish=variants["v2_strictish"],v2_loose=variants["v2_loose"],
         v2_plus_crossbrand=xb_codes)

stat_rows=[stats(variants["v2_strictish"],"v2_strictish"),
           stats(z["v2_family_id"],"v2_primary"),
           stats(variants["v2_loose"],"v2_loose"),
           stats(xb_codes,"v2_plus_crossbrand",dict(crossbrand_edges_added=int(sum(xb_added.values()))))]
pd.DataFrame(stat_rows).to_csv(f"{ROUT}/family_grouping_sensitivity_stats.csv",index=False)

# ---- split reruns seed 42 ----
Xexp,_=nut_matrix(df,ALLNUT,eng=True); texts=df.ingredients_text.fillna("").values
rows=[]
for label,codes in [("v2_strictish",variants["v2_strictish"]),
                    ("v2_loose",variants["v2_loose"]),
                    ("v2_plus_crossbrand",xb_codes)]:
    tr,ca,te=group_split(codes,42)
    assert not (set(codes[tr])&set(codes[te]))
    m=fit_lgbm(Xexp[tr],y[tr]); p=proba(m,Xexp[te])
    r=dict(grouping=label,model="lgbm_expanded19",seed=42,n_train=len(tr),n_cal=len(ca),n_test=len(te),**metrics(y[te],p))
    rows.append(r); log(label,"nutrient",round(r["accuracy"],4),round(r["macro_f1"],4))
    vec=FeatureUnion([("w",TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=5,max_features=50000,sublinear_tf=True)),
                      ("c",TfidfVectorizer(lowercase=True,analyzer="char_wb",ngram_range=(3,5),min_df=5,max_features=50000,sublinear_tf=True))])
    pipe=make_pipeline(vec,LogisticRegression(C=10,max_iter=1000,n_jobs=2,class_weight="balanced"))
    pipe.fit(texts[tr],y[tr]); pp=pipe.predict_proba(texts[te])
    full=np.zeros((len(te),4)); full[:,pipe.classes_]=pp
    r=dict(grouping=label,model="tfidf_word_char_C10_balanced_headline_config",seed=42,
           n_train=len(tr),n_cal=len(ca),n_test=len(te),**metrics(y[te],full))
    rows.append(r); log(label,"ingredient",round(r["accuracy"],4),round(r["macro_f1"],4))
    pd.DataFrame(rows).to_csv(f"{ROUT}/family_grouping_sensitivity_reruns.csv",index=False)
log("FAMILY SENSITIVITY DONE")
