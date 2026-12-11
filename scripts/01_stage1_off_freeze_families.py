#!/usr/bin/env python3
"""Stage 1 NOVA: OFF data freeze processing. No modelling."""
import gzip, csv, json, re, unicodedata, hashlib, os
import numpy as np, pandas as pd

BASE = os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "stage1")
RAW = os.path.join(BASE, "en.openfoodfacts.org.products.csv.gz")

WANTED = ["code","product_name","generic_name","brands","brand_owner","categories_tags",
"countries_tags","ingredients_text","additives_tags","nova_group","completeness",
"created_t","last_modified_t",
"energy-kcal_100g","proteins_100g","carbohydrates_100g","sugars_100g","fat_100g",
"saturated-fat_100g","fiber_100g","sodium_100g","salt_100g","calcium_100g",
"potassium_100g","cholesterol_100g","trans-fat_100g","monounsaturated-fat_100g",
"polyunsaturated-fat_100g","vitamin-c_100g","iron_100g","vitamin-a_100g","vitamin-d_100g"]
NUTRIENTS = WANTED[13:]

# header check (OFF csv is tab-separated)
with gzip.open(RAW, "rt", encoding="utf-8", errors="replace") as f:
    header = f.readline().rstrip("\n").split("\t")
print("header cols:", len(header))
missing = [c for c in WANTED if c not in header]
present = [c for c in WANTED if c in header]
print("missing wanted:", missing)
# find near matches for missing
for m in missing:
    print(m, "candidates:", [h for h in header if m.split("_")[0] in h][:10])
json.dump({"header_n": len(header), "present": present, "missing": missing,
           "all_100g": [h for h in header if h.endswith("_100g")]},
          open(os.path.join(BASE,"header_check.json"),"w"), indent=1)

# chunk read needed cols only
chunks=[]; total=0
for ch in pd.read_csv(RAW, sep="\t", usecols=present, dtype=str, chunksize=200000,
                      low_memory=False, quoting=csv.QUOTE_NONE, on_bad_lines="skip"):
    total += len(ch); chunks.append(ch)
    print("chunk rows total", total, flush=True)
df = pd.concat(chunks, ignore_index=True)
print("loaded", df.shape)
# raw needed-cols not saved; raw gz retained with sha256

for c in ["nova_group","completeness","created_t","last_modified_t"] + [n for n in NUTRIENTS if n in df]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

funnel=[]
def record(step, d):
    row={"step":step,"n":len(d)}
    for k in [1,2,3,4]:
        row[f"nova{k}"]=int((d["nova_group"]==k).sum()) if "nova_group" in d else 0
    row["nova_missing_or_other"]=int(len(d)-sum(row[f"nova{k}"] for k in [1,2,3,4]))
    funnel.append(row); print(row, flush=True)

record("0_total_rows", df)
d = df[df["nova_group"].isin([1,2,3,4])].copy()
record("1_nova_1_4", d)

# nutrient completeness audit among nova-labelled
audit=[]
for n in NUTRIENTS:
    if n in d:
        audit.append({"nutrient":n,"present":int(d[n].notna().sum()),
                      "pct":round(100*d[n].notna().mean(),2),
                      "median":float(d[n].median()) if d[n].notna().any() else None,
                      "p99":float(d[n].quantile(0.99)) if d[n].notna().any() else None,
                      "max":float(d[n].max()) if d[n].notna().any() else None})
    else:
        audit.append({"nutrient":n,"present":0,"pct":0,"median":None,"p99":None,"max":None})
aud=pd.DataFrame(audit); aud.to_csv(os.path.join(BASE,"nutrient_completeness.csv"),index=False)
print(aud.to_string())

def nonempty(s): return s.notna() & (s.astype(str).str.strip()!="") & (s.astype(str).str.lower()!="nan")
d = d[nonempty(d["brands"])]; record("2_brand_present", d)
d = d[nonempty(d["categories_tags"])]; record("3_category_present", d)
d = d[nonempty(d["product_name"])]; record("4_product_name_present", d)
d = d[nonempty(d["ingredients_text"])]; record("5_ingredients_present", d)

# Primary panel: core label panel, choose from completeness; fixed target list,
# keep those with >=70% completeness among nova-labelled, at least core 8 if present.
CORE = ["energy-kcal_100g","proteins_100g","carbohydrates_100g","sugars_100g",
        "fat_100g","saturated-fat_100g","fiber_100g","salt_100g"]
EXTRA_CAND = ["sodium_100g","calcium_100g","potassium_100g","cholesterol_100g"]
pct = dict(zip(aud.nutrient, aud.pct))
panel = [c for c in CORE if c in d]
for c in EXTRA_CAND:
    if c in d and pct.get(c,0) >= 50 and c not in panel:
        panel.append(c)
print("PRIMARY PANEL", panel, [pct.get(c) for c in panel])
json.dump({"primary_panel":panel,"completeness_pct":{c:pct.get(c) for c in panel}},
          open(os.path.join(BASE,"primary_panel.json"),"w"),indent=1)

d = d[d[panel].notna().all(axis=1)]; record("6_primary_panel_complete", d)

# plausible ranges
rules={}
def rng(col, lo, hi):
    rules[col]=[lo,hi]
    return d[col].between(lo,hi)
mask = pd.Series(True, index=d.index)
for c in panel:
    if c=="energy-kcal_100g": mask &= rng(c,0,900)
    elif c in ("salt_100g",): mask &= rng(c,0,100)
    elif c in ("sodium_100g",): mask &= rng(c,0,40)
    elif c in ("calcium_100g","potassium_100g","cholesterol_100g"): mask &= rng(c,0,100)
    else: mask &= rng(c,0,100)
# component sanity: sugars<=carbs+1, saturated<=fat+1 (tolerance for rounding)
if "sugars_100g" in panel and "carbohydrates_100g" in panel:
    mask &= d["sugars_100g"] <= d["carbohydrates_100g"]+1.0
    rules["sugars<=carbs+1"]=True
if "saturated-fat_100g" in panel and "fat_100g" in panel:
    mask &= d["saturated-fat_100g"] <= d["fat_100g"]+1.0
    rules["saturated<=fat+1"]=True
# macro sum <=105
macro=[c for c in ["proteins_100g","carbohydrates_100g","fat_100g","fiber_100g"] if c in panel]
if len(macro)>=3:
    mask &= d[macro].sum(axis=1) <= 105
    rules["macro_sum<=105"]=macro
json.dump(rules, open(os.path.join(BASE,"plausible_range_rules.json"),"w"),indent=1)
d = d[mask]; record("7_plausible_ranges", d)

# dedupe barcode latest last_modified_t
d = d.sort_values("last_modified_t").drop_duplicates("code", keep="last")
record("8_dedup_barcode_latest", d)
pd.DataFrame(funnel).to_csv(os.path.join(BASE,"exclusion_funnel.csv"),index=False)

# ---- family construction ----
FLAVOUR = set("""vanilla chocolate strawberry banana apple orange lemon lime mint coffee caramel
hazelnut almond peanut coconut mango pineapple raspberry blueberry cherry peach pear grape melon
cinnamon ginger honey milk cream cheese butter tomato chicken beef pork salmon tuna original classic
natural bio organic light zero diet sugarfree unsweetened sweetened spicy hot mild sweet sour salty
smoked grilled roasted baked fried crispy crunchy smooth creamy fruity tropical berry citrus herbs
garlic onion pepper chili curry bbq barbecue ketchup mustard mayo mayonnaise""".split())
VARIANT = set("""mini maxi family pack multipack duo trio xl xxl small medium large new improved recipe
limited edition special premium deluxe select finest quality value economy""".split())
UNITS = set("g kg mg ml l cl dl oz lb pcs pc pack packs x".split())

def norm_text(s):
    if pd.isna(s): return ""
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^0-9a-z\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0e00-\u0e7f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def name_stem(name, brand_norm):
    toks = norm_text(name).split()
    brand_toks = set(brand_norm.split())
    out=[]
    for t in toks:
        if t in brand_toks: continue
        if t in FLAVOUR or t in VARIANT or t in UNITS: continue
        if re.fullmatch(r"\d+([.,]\d+)?", t): continue
        if re.fullmatch(r"\d+(g|kg|mg|ml|l|cl|oz|lb|pcs?)", t): continue
        if len(t)<=1: continue
        out.append(t)
    return " ".join(out)

d["brand_norm"] = d["brands"].astype(str).str.split(",").str[0].map(norm_text)
d["name_stem"] = [name_stem(n,b) for n,b in zip(d["product_name"], d["brand_norm"])]
d["top_category"] = d["categories_tags"].astype(str).str.split(",").str[0].str.strip()
# if stem empty, fall back to full normalized name to avoid giant junk family
d.loc[d["name_stem"]=="","name_stem"] = d.loc[d["name_stem"]=="","product_name"].map(norm_text)
d["family_key"] = d["brand_norm"]+" | "+d["name_stem"]+" | "+d["top_category"]
d["family_id"] = pd.factorize(d["family_key"])[0]

fam = d.groupby("family_id").agg(size=("code","size"), n_classes=("nova_group","nunique"),
    majority_share=("nova_group", lambda s: s.value_counts(normalize=True).max()))
stats = {
 "products": int(len(d)), "families": int(len(fam)),
 "singleton_families": int((fam["size"]==1).sum()),
 "families_size_ge2": int((fam["size"]>=2).sum()),
 "products_in_size_ge2": int(fam.loc[fam["size"]>=2,"size"].sum()),
 "share_products_size_ge2": float(fam.loc[fam["size"]>=2,"size"].sum()/len(d)),
 "family_size_median": float(fam["size"].median()), "family_size_mean": float(fam["size"].mean()),
 "family_size_p90": float(fam["size"].quantile(.9)), "family_size_p99": float(fam["size"].quantile(.99)),
 "family_size_max": int(fam["size"].max()),
 "size_dist": {str(k):int(v) for k,v in fam["size"].value_counts().sort_index().head(15).items()},
 "families_multi_class": int((fam["n_classes"]>1).sum()),
 "share_families_multi_class_ge2": float((fam.loc[fam["size"]>=2,"n_classes"]>1).mean()),
 "mean_majority_share_ge2": float(fam.loc[fam["size"]>=2,"majority_share"].mean()),
 "products_in_multi_class_families": int(fam.loc[fam["n_classes"]>1,"size"].sum()),
}
print(json.dumps(stats,indent=1))
json.dump(stats, open(os.path.join(BASE,"family_stats.json"),"w"),indent=1)

largest = fam.sort_values("size",ascending=False).head(20).index
rows=[]
for fid in largest:
    g=d[d.family_id==fid]
    rows.append({"family_id":int(fid),"size":len(g),"family_key":g.family_key.iloc[0],
      "nova_counts":g.nova_group.value_counts().sort_index().to_dict(),
      "example_names":" ;; ".join(g.product_name.astype(str).head(8))})
pd.DataFrame(rows).to_csv(os.path.join(BASE,"largest_families.csv"),index=False)

# audit sample stratified by family size bucket
rng_np = np.random.default_rng(42)
ge2 = fam[fam["size"]>=2].copy()
ge2["bucket"]=pd.cut(ge2["size"],[1,2,3,5,10,10**9],labels=["2","3","4-5","6-10","11+"])
sample_ids=[]
for b,g in ge2.groupby("bucket",observed=True):
    k=min(len(g),20)
    sample_ids += list(rng_np.choice(g.index.values,size=k,replace=False))
audit_rows=[]
for fid in sample_ids:
    g=d[d.family_id==fid]
    audit_rows.append({"family_id":int(fid),"family_size":len(g),"family_key":g.family_key.iloc[0],
      "brand":g.brands.iloc[0],"top_category":g.top_category.iloc[0],
      "nova_groups":";".join(map(str,g.nova_group.astype(int))),
      "product_names":" ;; ".join(g.product_name.astype(str).head(10)),
      "ingredients_snippet":" ;; ".join(g.ingredients_text.astype(str).str.slice(0,120).head(3))})
pd.DataFrame(audit_rows).to_csv(os.path.join(BASE,"family_audit_sample_100.csv"),index=False)
print("audit sample families", len(audit_rows))

# country + created_t
d["countries_list"]=d["countries_tags"].fillna("").astype(str).str.split(",")
d["n_countries"]=d["countries_list"].map(lambda x: len([c for c in x if c.strip() and c.strip()!="nan"]))
single = d[d.n_countries==1].copy()
single["country"]=single["countries_list"].map(lambda x:x[0].strip())
country_stats={"single_country_n":int(len(single)),"single_country_share":float(len(single)/len(d)),
 "top_countries":single.country.value_counts().head(20).to_dict(),
 "top_countries_by_nova":{str(k):v for k,v in single.groupby("country")["nova_group"].value_counts().unstack(fill_value=0).loc[single.country.value_counts().head(10).index].to_dict("index").items()}}
ct = pd.to_datetime(d["created_t"],unit="s",errors="coerce",utc=True)
country_stats["created_t"]={"min":str(ct.min()),"max":str(ct.max()),
  "quantiles":{str(q):str(ct.quantile(q)) for q in [0.1,0.25,0.5,0.75,0.9,0.95]}}
json.dump(country_stats,open(os.path.join(BASE,"country_created_stats.json"),"w"),indent=1,default=str)
print(json.dumps(country_stats,indent=1,default=str)[:3000])

# save eligible
keep=[c for c in present if c in d]+["brand_norm","name_stem","top_category","family_key","family_id","n_countries"]
d[keep].to_parquet(os.path.join(BASE,"off_eligible.parquet"))
print("eligible saved", len(d))

# analytic sample if >150k: family-level stratified by majority nova + size bucket, target 120k
if len(d)>150000:
    fam2=d.groupby("family_id").agg(size=("code","size"),
        maj_nova=("nova_group",lambda s:s.value_counts().idxmax())).reset_index()
    fam2["bucket"]=pd.cut(fam2["size"],[0,1,2,3,5,10,10**9],labels=["1","2","3","4-5","6-10","11+"])
    fam2=fam2.sample(frac=1,random_state=42)
    # proportional allocation by stratum product count
    target=120000; chosen=[]
    total=len(d)
    for (nova,b),g in fam2.groupby(["maj_nova","bucket"],observed=True):
        quota=target*g["size"].sum()/total; acc=0
        for _,r in g.iterrows():
            if acc>=quota: break
            chosen.append(r.family_id); acc+=r["size"]
    ana=d[d.family_id.isin(chosen)].copy()
    ana["sampling_weight"]=len(d)/len(ana)
    ana[keep+["sampling_weight"]].to_parquet(os.path.join(BASE,"off_analytic_sample_120k.parquet"))
    info={"target":target,"analytic_n":int(len(ana)),"families":int(ana.family_id.nunique()),
          "seed":42,"nova_counts":ana.nova_group.value_counts().sort_index().to_dict(),
          "eligible_nova_counts":d.nova_group.value_counts().sort_index().to_dict()}
    json.dump(info,open(os.path.join(BASE,"analytic_sample_info.json"),"w"),indent=1)
    print("analytic",info)
print("DONE")
