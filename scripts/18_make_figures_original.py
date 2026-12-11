import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B=os.environ.get("NOVA_PROJECT_ROOT", ".") + "/"
r=pd.read_csv(B+"stage2/split_ladder_results.csv")
h=r[r.model=="hgb"].groupby("split").macro_f1.agg(["mean","std","count"])
order=["random","profile","family","brand","country_en:france","entry_time"]
h=h.loc[order]; h.to_csv(B+"paper/table_split_ladder_hgb.csv")
plt.figure(figsize=(7,4)); plt.bar(range(len(h)),h["mean"],yerr=h["std"].fillna(0),capsize=4)
plt.xticks(range(len(h)),["Random","Exact\nprofile","Family","Brand","France\nholdout","Entry\ntime"]); plt.ylabel("Macro-F1 (HGB)")
plt.ylim(0.6,0.78); plt.title("Validation estimand ladder"); plt.tight_layout(); plt.savefig(B+"paper/fig_split_ladder.png",dpi=200)
s=pd.read_csv(B+"stage2/selective_results.csv"); f=s[s.split=="family"].groupby("coverage_target").selective_error.mean()
plt.figure(figsize=(7,4)); plt.plot(f.index*100,f.values*100,marker="o"); plt.xlabel("Coverage (%)"); plt.ylabel("Selective error (%)")
plt.title("Family-grouped selective prediction (HGB, 5 seeds)"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(B+"paper/fig_risk_coverage.png",dpi=200)
b=pd.read_csv(B+"stage3/braesco_marketed_predictions.csv")
plt.figure(figsize=(7,4)); plt.scatter(b.vote_entropy,b.uncertainty,alpha=.7)
plt.xlabel("Expert vote entropy (159 evaluators)"); plt.ylabel("Model uncertainty (1 - max prob.)")
plt.title("Braesco marketed foods: uncertainty vs expert disagreement"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(B+"paper/fig_braesco_scatter.png",dpi=200)
print(h); print(f)
