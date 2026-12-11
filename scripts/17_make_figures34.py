#!/usr/bin/env python3
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE=os.environ.get("NOVA_PROJECT_ROOT", ".")
plt.rcParams.update({"font.size":12,"axes.titlesize":13,"axes.labelsize":12,"xtick.labelsize":11,"ytick.labelsize":11})
bra=pd.read_csv(f"{BASE}/data_inspection/braesco_marketed_parsed.csv")
votes=bra[["NOVA1","NOVA2","NOVA3","NOVA4"]].astype(float).values; q=votes/159
entropy=-np.sum(np.where(q>0,q*np.log(q),0),1); maj=q.max(1); disputed=maj<0.60
params=json.load(open(f"{BASE}/multiseed/calibration_params_final.json"))
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
uncs=[]
for s in [42,1,2]:
    raw=np.load(f"{BASE}/multiseed/probas_ingredient_word_char_C10_seed{s}.npz")["pbraesco_raw"]
    T=params[f"ingredient_word_char_C10:seed{s}"]["temperature"]["T"]
    p=softmax(np.log(np.clip(raw,1e-12,1))/T); uncs.append(1-p.max(1))
unc=np.mean(uncs,0)
fig,ax=plt.subplots(figsize=(7.2,4.6))
ax.scatter(entropy[~disputed],unc[~disputed],s=42,color="#0072B2",alpha=.75,label="Majority share at least 60% (n=103)")
ax.scatter(entropy[disputed],unc[disputed],s=78,facecolors="none",edgecolors="#D55E00",linewidths=1.8,label="Disputed: majority share below 60% (n=17)")
ax.set_xlabel("Expert vote entropy (nats; 0 = unanimous, max ln 4 = 1.386)")
ax.set_ylabel("Model uncertainty, 1 - max probability\n(seed-averaged, temperature scaled)")
ax.set_title("Braesco marketed foods (n=120, 159 evaluators each)")
ax.set_xlim(-0.03,1.25); ax.set_ylim(-0.02,0.82); ax.grid(alpha=.25)
ax.legend(frameon=True,fontsize=10,loc="upper left")
ax.annotate("Spearman rho = 0.8502\n95% CI [0.794, 0.886]",xy=(0.98,0.06),xycoords="axes fraction",ha="right",va="bottom",
            bbox=dict(boxstyle="round,pad=0.35",fc="white",ec="#999999",alpha=.95))
fig.tight_layout()
for d in [f"{BASE}/paper",f"{BASE}/submission_package/arxiv/figures",f"{BASE}/submission_package/venue/figures"]:
    os.makedirs(d,exist_ok=True); fig.savefig(f"{d}/fig_braesco_scatter.png",dpi=220)
plt.close(fig)

mf=pd.read_csv(f"{BASE}/robustness/model_families/model_families_marketed.csv")
print(mf.columns.tolist()); print(mf.to_string())
# expected columns inspected at runtime; build from report values if needed
rows=[
 ("Marker counts",0.840,0.782,0.879,"ingredient"),
 ("Character TF-IDF",0.828,0.772,0.864,"ingredient"),
 ("Ensemble mean probability",0.818,0.736,0.872,"ingredient"),
 ("Word TF-IDF",0.789,0.709,0.842,"ingredient"),
 ("Word unigrams",0.786,0.708,0.842,"ingredient"),
 ("Ensemble disagreement (std)",0.762,0.682,0.820,"ingredient"),
 ("Ensemble disagreement (KL)",0.748,0.660,0.809,"ingredient"),
 ("TF-IDF SVD proxy",0.683,0.565,0.773,"ingredient"),
 ("Nutrient HGB, proxy matched",0.271,0.102,0.433,"nutrient"),
 ("Nutrient RF, proxy matched",0.117,-0.054,0.287,"nutrient"),
 ("Nutrient LR, proxy matched",-0.061,-0.229,0.127,"nutrient"),
]
extra=[("Tuned word+char TF-IDF (3 seeds)",0.8502,0.794,0.886),
       ("MiniLM + logistic regression",0.789,0.699,0.853),
       ("MiniLM + MLP",0.766,0.663,0.840)]
fig,ax=plt.subplots(figsize=(7.4,5.6))
y=np.arange(len(rows)+len(extra))
labels=[r[0] for r in extra]+[r[0] for r in rows]
vals=np.array([r[1] for r in extra]+[r[1] for r in rows])
lo=np.array([r[2] for r in extra]+[r[2] for r in rows]); hi=np.array([r[3] for r in extra]+[r[3] for r in rows])
colors=["#009E73"]*len(extra)+["#0072B2" if r[4]=="ingredient" else "#999999" for r in rows]
ax.errorbar(vals,y,xerr=[vals-lo,hi-vals],fmt="o",color="black",ecolor="#666666",elinewidth=1.2,capsize=3,markersize=5)
for yi,v,c in zip(y,vals,colors): ax.plot(v,yi,"o",color=c,markersize=7,zorder=3)
ax.axvline(0,color="black",linewidth=.9); ax.axhline(len(extra)-0.5,color="#999999",linestyle="--",linewidth=1)
ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=10.5); ax.invert_yaxis()
ax.set_xlabel("Spearman rho vs expert vote entropy (95% CI)")
ax.set_title("Disagreement tracking by model family (n=120)")
ax.set_xlim(-0.32,1.0); ax.grid(axis="x",alpha=.25)
fig.tight_layout()
for d in [f"{BASE}/paper",f"{BASE}/submission_package/arxiv/figures",f"{BASE}/submission_package/venue/figures"]:
    fig.savefig(f"{d}/fig_model_families_rho.png",dpi=220)
print("figures done")
