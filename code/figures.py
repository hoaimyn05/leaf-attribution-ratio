"""Paper figures from results/analysis/results.json and seed-0 maps. Writes paper/figs/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from common import METHODS, MODELS, RES, ROOT, SEEDS, load_data

FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(RES, "analysis", "results.json")))

# validated categorical slots (light mode), fixed order; markers = secondary encoding
COL = {"gradcam": "#257de0", "gradcampp": "#f47230", "ig": "#00b894", "occlusion": "#f2a600"}
MK = {"gradcam": "o", "gradcampp": "s", "ig": "^", "occlusion": "D"}
LAB = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "ig": "Integrated Gradients", "occlusion": "Occlusion"}
MLAB = {"mobilenet_v3_small": "MobileNetV3-Small", "resnet18": "ResNet-18"}
COND = {"base": "#257de0", "paste": "#f47230"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def per_image(cond, m, col):
    rs = [pd.read_csv(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "per_image.csv")) for s in SEEDS]
    return rs, np.nanmean(np.stack([r[col].to_numpy(float) for r in rs]), 0)


# ---- Fig: E distributions, baseline vs leaf-paste ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
for ax, m in zip(axes, MODELS):
    for j, meth in enumerate(METHODS):
        for k, cond in enumerate(["base", "paste"]):
            rs = [pd.read_csv(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "per_image.csv")) for s in SEEDS]
            vals = np.concatenate([r.loc[r.correct, f"{meth}_E"].dropna().to_numpy() for r in rs])
            pos = j + (k - 0.5) * 0.36
            bp = ax.boxplot(vals, positions=[pos], widths=0.3, patch_artist=True, showfliers=False,
                            medianprops=dict(color=TXT, linewidth=1.2), whiskerprops=dict(color=TXT2),
                            capprops=dict(color=TXT2))
            bp["boxes"][0].set(facecolor=COND[cond], edgecolor="white", linewidth=1.5, alpha=0.9)
    ax.axhline(1.0, color=TXT2, lw=0.8, ls=":")
    ax.axhline(1.5, color=TXT2, lw=0.8, ls="--")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Grad-CAM", "Grad-\nCAM++", "IG", "Occlusion"])
    ax.set_title(MLAB[m], fontsize=9, color=TXT)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Leaf enrichment E (correct test images)")
axes[1].text(3.62, 1.0, "E = 1\n(uniform)", fontsize=6.5, color=TXT2, va="center", ha="left")
axes[1].text(3.62, 1.5, "H1\nthreshold", fontsize=6.5, color=TXT2, va="center", ha="left")
h = [Rectangle((0, 0), 1, 1, fc=COND[c]) for c in ["base", "paste"]]
fig.legend(h, ["Baseline", "Leaf-paste training"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.savefig(os.path.join(FIG, "fig_E_box.pdf"))
fig.savefig(os.path.join(FIG, "fig_E_box.png"))
plt.close(fig)

# ---- Fig: accuracy by E and Enorm quartile (H4) ----
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.3), sharey=True)
la = R["H4"]["accuracy_by_leaf_area_quartile_Q1toQ4"]
for r, (key, nm) in enumerate([("acc_by_E_quartile", "E"), ("acc_by_Enorm_quartile", "E_norm")]):
    for c, m in enumerate(MODELS):
        ax = axes[r, c]
        for meth in METHODS:
            d = R["H4"][key][f"{m}/{meth}"]
            ax.plot(range(1, 5), d["mean"], color=COL[meth], marker=MK[meth], ms=5, lw=2,
                    mec="white", mew=1, label=LAB[meth])
        if r == 0:
            ax.plot(range(1, 5), la, color=TXT2, ls="--", lw=1.2, marker="x", ms=5,
                    label="Leaf-area quartile instead of E")
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(["Q1\nlowest", "Q2", "Q3", "Q4\nhighest"])
        ax.set_title(f"{MLAB[m]}: quartiles of ${'E' if nm == 'E' else 'E_{norm}'}$", fontsize=8.5, color=TXT)
    axes[r, 0].set_ylabel("Test accuracy (%)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7)
fig.subplots_adjust(hspace=0.45)
fig.savefig(os.path.join(FIG, "fig_H4.pdf"))
fig.savefig(os.path.join(FIG, "fig_H4.png"))
plt.close(fig)

# ---- Fig: ROAD curves ----
fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.0), sharey=True)
lv = [10, 30, 50, 70, 90]
for i, m in enumerate(MODELS):
    for j, kind in enumerate(["morf", "lerf"]):
        ax = axes[2 * i + j]
        for meth in METHODS:
            ax.plot(lv, R["road_curves"][f"{m}/{meth}"][kind], color=COL[meth], marker=MK[meth],
                    ms=4, lw=1.8, mec="white", mew=0.8, label=LAB[meth])
        ax.set_title(f"{MLAB[m]}\n{'MoRF (lower = better)' if kind == 'morf' else 'LeRF (higher = better)'}",
                     fontsize=7.5, color=TXT)
        ax.set_xticks(lv)
        ax.set_xlabel("Pixels removed (%)")
axes[0].set_ylabel("p(predicted class)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.14), fontsize=7)
fig.savefig(os.path.join(FIG, "fig_road.pdf"))
fig.savefig(os.path.join(FIG, "fig_road.png"))
plt.close(fig)

# ---- Fig: qualitative maps (seed 0, baseline ResNet-18 and MobileNetV3-Small) ----
df, imgs, masks, classes = load_data()
imgs, masks = np.asarray(imgs), np.asarray(masks)
mp = {m: np.load(os.path.join(RES, "runs", f"base_{m}_s0", "maps_seed0.npz")) for m in MODELS}
pr = {m: pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s0", "per_image.csv")) for m in MODELS}
both = pr[MODELS[0]].correct & pr[MODELS[1]].correct
r18 = pr["resnet18"]
cand = r18[both].copy()
# pick a low-, mid- and high-E example (Grad-CAM, ResNet-18) with mid-size leaf area
cand = cand[(cand.a > 0.25) & (cand.a < 0.6)].sort_values("gradcam_E")
pick = [cand.index[2], cand.index[-3]]  # a low- and a high-E example


def overlay(ax, im, A, M=None):
    g = im.mean(2, keepdims=True).repeat(3, 2) / 255.0
    g = 0.35 + 0.65 * g
    A = A.astype(float)
    A = A / (np.percentile(A, 99.5) + 1e-12)
    A = np.clip(A, 0, 1)[..., None]
    col = np.array([0.925, 0.275, 0.278])  # single hue
    ax.imshow(g * (1 - 0.85 * A) + col * 0.85 * A)
    if M is not None:
        ax.contour(M, levels=[0.5], colors=["#257de0"], linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


rows = [(i, "resnet18") for i in pick]  # ResNet-18 only, to save space
fig, axes = plt.subplots(len(rows), 5, figsize=(6.6, 1.38 * len(rows)))
from PIL import Image
for r, (i, m) in enumerate(rows):
    gi = int(r18.idx[i])
    im = np.asarray(Image.fromarray(imgs[gi]).resize((224, 224), Image.BILINEAR))
    M = np.asarray(Image.fromarray(masks[gi] * 255).resize((224, 224), Image.NEAREST)) > 127
    ax = axes[r, 0]
    ax.imshow(im)
    ax.contour(M, levels=[0.5], colors=["#257de0"], linewidths=1.0)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_ylabel(f"{MLAB[m]}\n{classes[int(r18.y[i])]}", fontsize=6, color=TXT)
    for c, meth in enumerate(METHODS):
        overlay(axes[r, c + 1], im, mp[m][meth][i], M)
        axes[r, c + 1].set_title(f"E = {pr[m][f'{meth}_E'][i]:.2f}", fontsize=6.5, color=TXT, pad=2)
for c, t in enumerate(["Input + leaf boxes"] + [LAB[x] for x in METHODS]):
    axes[0, c].annotate(t, (0.5, 1.28), xycoords="axes fraction", ha="center", fontsize=7.5, color=TXT)
fig.subplots_adjust(wspace=0.04, hspace=0.32)
fig.savefig(os.path.join(FIG, "fig_examples.pdf"))
fig.savefig(os.path.join(FIG, "fig_examples.png"), dpi=200)
plt.close(fig)
print("figures written", os.listdir(FIG))
