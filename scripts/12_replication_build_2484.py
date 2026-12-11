import os, pandas as pd, numpy as np, openpyxl, json, hashlib
base=os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "replication") + "/"
wb=openpyxl.load_workbook(base+"Source Data.xlsx",read_only=True,data_only=True)
def sheet(name):
    rows=list(wb[name].iter_rows(values_only=True)); return pd.DataFrame(rows[1:],columns=rows[0])
for name in ["Supplementary Figure 2a","Supplementary Figure 2b","Supplementary Figure 2c","Figure 2a"]:
    df=sheet(name); print(name,df.shape,list(df.columns))
    lab=[c for c in df.columns if 'nova' in str(c).lower() or 'label' in str(c).lower()]
    for c in lab: print(" ",c,df[c].value_counts(dropna=False).to_dict())
manual=sheet("Supplementary Figure 2a"); manual.columns=["Food_code","manual_nova"]
manual["Food_code"]=manual["Food_code"].astype(int); manual["manual_nova"]=manual["manual_nova"].astype(int)
manual.to_csv(base+"manual_2484_codes.csv",index=False)
train=pd.read_csv(os.path.join(os.environ.get("NOVA_PROJECT_ROOT", "."), "data_inspection/FNDDS_2009-10_Training_Data.csv"),low_memory=False)
nut=list(train.columns[:99])
merged=manual.merge(train,on="Food_code",how="left",indicator=True)
print("merge",merged["_merge"].value_counts().to_dict(),"missing nutrients",int(merged[nut].isna().sum().sum()))
print("label agreement manual vs novaclass",int((merged.manual_nova==merged.novaclass).sum()),"/",len(merged))
print(merged[merged.manual_nova!=merged.novaclass][["Food_code","Main_food_description","manual_nova","novaclass"]].to_string())
g=merged.groupby(nut,dropna=False)["manual_nova"].agg(["size","nunique"])
stats={"n":len(merged),"class_counts":{str(k):int(v) for k,v in merged.manual_nova.value_counts().sort_index().items()},
"unique_profiles":int(len(g)),"repeated_groups":int((g["size"]>1).sum()),"records_repeated":int(g.loc[g["size"]>1,"size"].sum()),
"conflict_groups":int((g["nunique"]>1).sum()),"conflict_records":int(g.loc[g["nunique"]>1,"size"].sum()),
"duplicate_codes":int(merged.Food_code.duplicated().sum()),"missing_nutrient_cells":int(merged[nut].isna().sum().sum())}
print(json.dumps(stats,indent=2))
merged.to_csv(base+"analytical_2484.csv",index=False)
json.dump(stats,open(base+"analytical_2484_stats.json","w"),indent=2)
# salt check
print("salt in manual",2047 in set(manual.Food_code),"salt in train",2047 in set(train.Food_code))
fig2a=sheet("Figure 2a"); print("fig2a codes",len(fig2a),fig2a.iloc[:,0].duplicated().sum(),2047 in set(fig2a.iloc[:,0].astype(int)))
