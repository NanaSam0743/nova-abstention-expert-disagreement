#!/usr/bin/env python3
"""Figure A1 and Figure A2 from packaged result CSVs (no raw data)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results_map", ROOT / "figures"
OUT.mkdir(exist_ok=True)

cm = pd.read_csv(R / "figure_a1_confusion_counts.csv", index_col=0).values.astype(int)
row = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
classes = ["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"]
ax.set_xticks(range(4), classes); ax.set_yticks(range(4), classes)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i,j]:,}\n({row[i,j]*100:.1f}%)", ha="center",
                va="center", fontsize=10,
                color="white" if row[i, j] > 0.55 else "black")
fig.colorbar(im, ax=ax, label="Share of true class", shrink=0.9)
fig.tight_layout(); fig.savefig(OUT / "figure_a1_confusion_matrix.png", dpi=300)
plt.close(fig)

bins = pd.read_csv(R / "calibration_reliability_bins_seed42.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
for ax, name in zip(axes, ["nutrient", "ingredient"]):
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for method, mark in [("raw", "o"), ("dirichlet", "s")]:
        d = bins[(bins.model == name) & (bins.method == method)]
        ax.plot(d.mean_conf, d.accuracy, mark + "-", label=method)
    ax.set_title(f"{name} model, OFF test seed 42")
    ax.set_xlabel("mean confidence"); ax.legend()
axes[0].set_ylabel("accuracy"); fig.tight_layout()
fig.savefig(OUT / "figure_a2_reliability_diagrams.png", dpi=200)
plt.close(fig)
print("wrote", OUT / "figure_a1_confusion_matrix.png")
print("wrote", OUT / "figure_a2_reliability_diagrams.png")
