import pandas as pd, numpy as np, re, collections, unicodedata, json, pickle, os
STOP=set("the and with de la le les du des en au aux et di da do das dos con para por und mit von der die das den".split())
def toks(s):
    if pd.isna(s): return frozenset()
    s=unicodedata.normalize('NFKD',str(s).lower()); s=''.join(c for c in s if not unicodedata.combining(c))
    return frozenset(t for t in re.findall(r'[a-zа-яё0-9]{3,}',s) if t not in STOP and not t.isdigit())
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

def prepare(df, cache="pair_scores.pkl"):
    if os.path.exists(cache):
        return pickle.load(open(cache,'rb'))
    ing=[toks(s) for s in df.ingredients_text]; nam=[toks(s) for s in df.name_stem]
    cand=set()
    for brand, idx in df.groupby('brand_norm').indices.items():
        if len(idx)<2: continue
        for sets in (ing,nam):
            inv=collections.defaultdict(list)
            for i in idx:
                for t in sets[i]: inv[t].append(i)
            for lst in inv.values():
                if 2<=len(lst)<=40:
                    for a_pos in range(len(lst)):
                        a=lst[a_pos]
                        for b in lst[a_pos+1:]: cand.add((a,b) if a<b else (b,a))
    print("candidates",len(cand),flush=True)
    rows=[]
    for a,b in cand:
        ij=len(ing[a]&ing[b])/len(ing[a]|ing[b]) if ing[a] and ing[b] else 0.0
        nj=len(nam[a]&nam[b])/len(nam[a]|nam[b]) if nam[a] and nam[b] else 0.0
        if ij>=0.5 or nj>=0.4:
            rows.append((a,b,ij,nj,len(ing[a]&ing[b]),len(nam[a]&nam[b])))
    print("scored kept",len(rows),flush=True)
    pickle.dump(rows,open(cache,'wb')); return rows

def build(df, rows, ing_thr=0.80, name_thr=0.60, cap=200):
    n=len(df); uf=UF(n); edges=collections.Counter()
    for idx in df.groupby('family_id').indices.values():
        for j in idx[1:]: uf.union(idx[0],j)
    panel=json.load(open(os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "stage1/primary_panel.json")))["primary_panel"]
    d=collections.defaultdict(list)
    for i,k in enumerate(zip(df.brand_norm,*[df[c].round(6) for c in panel])): d[k].append(i)
    for idx in d.values():
        for j in idx[1:]:
            if uf.union(idx[0],j): edges['exact_nutrient_brand']+=1
    scored=[]
    for a,b,ij,nj,ic,nc in rows:
        io=ij>=ing_thr and ic>=3; no=nj>=name_thr and nc>=2
        if io or no: scored.append((max(ij if io else 0,nj if no else 0),a,b,ij,nj,io,no))
    scored.sort(reverse=True); skipped=0
    for sc,a,b,ij,nj,io,no in scored:
        ra,rb=uf.find(a),uf.find(b)
        if ra==rb: continue
        if uf.sz[ra]+uf.sz[rb]>cap: skipped+=1; continue
        uf.union(a,b); edges['ingredient' if io and not no else 'name' if no and not io else 'both']+=1
    codes=pd.factorize(np.array([uf.find(i) for i in range(n)]))[0]
    sizes=pd.Series(codes).value_counts()
    tmp=pd.DataFrame({'g':codes,'y':df.nova_group.values}); mc=tmp.groupby('g').y.nunique(); sz=tmp.groupby('g').size()
    stats=dict(ing_thr=ing_thr,name_thr=name_thr,cap=cap,n=n,loose_families=int(len(sizes)),
      products_size_ge2=int(sizes[sizes>=2].sum()),share_size_ge2=float(sizes[sizes>=2].sum()/n),
      max_size=int(sizes.max()),families_size_ge2=int((sizes>=2).sum()),edges=dict(edges),skipped_cap=skipped,
      multi_class_families_ge2=int(((mc>1)&(sz>=2)).sum()),
      share_multi_class_ge2=float(((mc>1)&(sz>=2)).sum()/max(1,(sz>=2).sum())))
    return codes,stats

if __name__=="__main__":
    df=pd.read_parquet(os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "stage1/off_analytic_sample_120k.parquet")).reset_index(drop=True)
    rows=prepare(df)
    for it,nt in [(0.9,0.8),(0.85,0.7),(0.8,0.6),(0.7,0.5),(0.8,1.01),(1.01,0.6)]:
        print(build(df,rows,it,nt)[1],flush=True)
