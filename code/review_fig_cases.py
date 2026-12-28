"""Reviewer request: example maps, including a prediction with high leaf enrichment that still flips
under background swaps. Baseline ResNet-18, seed 0, correctly classified PlantDoc test images.
Rows: low E_norm and swap-sensitive, high E_norm and swap-stable, high E_norm and swap-sensitive.
Columns: input with leaf boxes, Grad-CAM, Occlusion, two of the eight other-class swaps with the new
prediction. Writes paper/figs/fig_cases.pdf and .png."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import swaplib as S
from common import DEVICE, RES, ROOT, build_model, load_data, to_input

TXT = "#191919"
plt.rcParams.update({"font.family": "serif", "font.size": 6})
FIG = os.path.join(ROOT, "paper", "figs")
df, imgs, masks, classes = load_data()
run = os.path.join(RES, "runs", "base_resnet18_s0")
pi = pd.read_csv(os.path.join(run, "per_image.csv"))
pr = pd.read_csv(os.path.join(run, "probe_test.csv"))
assert (pi.idx.to_numpy() == pr.idx.to_numpy()).all()
mp = np.load(os.path.join(run, "maps_seed0.npz"))
assert (mp["idx"] == pi.idx.to_numpy()).all()
c = pr[(pr.y == pr.pred) & (pr.a > 0.3) & (pr.a < 0.65) & pr.gradcam_Enorm.notna()].copy()
low_flip = c[c.diff_flip >= 0.75].sort_values("gradcam_Enorm").index[0]
hi_stable = c[c.diff_flip == 0].sort_values("gradcam_Enorm").index[-1]
c_all = pr[(pr.y == pr.pred) & (pr.a <= 0.98) & pr.gradcam_Enorm.notna()]
hi_flip = c_all[c_all.diff_flip == 1].sort_values("gradcam_Enorm").index[-1]
rows = [(low_flip, "Low $E_\\mathrm{norm}$, swaps flip"), (hi_stable, "High $E_\\mathrm{norm}$, swaps keep"),
        (hi_flip, "High $E_\\mathrm{norm}$, swaps flip")]

net = build_model("resnet18", len(classes), pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=DEVICE))
net.eval()
crops, _, _ = S.bank()
tidx, tdiff, _ = S.tapes("test")


def overlay(ax, im, A, M):
    g = 0.35 + 0.65 * im.mean(2, keepdims=True).repeat(3, 2) / 255.0
    A = np.clip(A / (np.percentile(A, 99.5) + 1e-12), 0, 1)[..., None]
    ax.imshow(g * (1 - 0.85 * A) + np.array([0.925, 0.275, 0.278]) * 0.85 * A)
    ax.contour(M, levels=[0.5], colors=["#257de0"], linewidths=0.8)


def short(k):
    n = classes[k].replace(" leaf", "").replace("Leaf", "").replace("Bell_pepper", "Pepper").replace("Tomato", "Tom.")
    return n.replace("bacterial", "bact.").replace("Gray spot", "gray spot").replace("Early blight", "early blight").strip()


fig, axes = plt.subplots(3, 5, figsize=(4.6, 3.35))
for r, (i, lab) in enumerate(rows):
    gi = int(pr.idx[i])
    j = int(np.flatnonzero(tidx == gi)[0])
    im = np.asarray(Image.fromarray(imgs[gi]).resize((224, 224), Image.BILINEAR))
    M = np.asarray(Image.fromarray(masks[gi] * 255).resize((224, 224), Image.NEAREST)) > 127
    comp = S.composite(np.repeat(imgs[gi][None], 8, 0), np.repeat(masks[gi][None], 8, 0), crops[tdiff[j]])
    with torch.no_grad():
        p = net(to_input(comp)).argmax(1).cpu().numpy()
    flips = np.flatnonzero(p != pr.pred[i])
    print("flips recomputed", len(flips), "stored", 8 * pr.diff_flip[i])
    show = list(flips[:2]) + [k for k in range(8) if k not in flips][: max(0, 2 - len(flips))]
    axes[r, 0].imshow(im)
    axes[r, 0].contour(M, levels=[0.5], colors=["#257de0"], linewidths=0.9)
    axes[r, 0].set_ylabel(f"{lab}\n{short(int(pr.y[i]))}, $a$ = {pr.a[i]:.2f}", fontsize=5.4, color=TXT)
    for cc, meth in [(1, "gradcam"), (2, "occlusion")]:
        overlay(axes[r, cc], im, mp[meth][i], M)
        axes[r, cc].set_xlabel(f"$E$ {pr[f'{meth}_E'][i]:.2f}, $E_\\mathrm{{norm}}$ {pr[f'{meth}_Enorm'][i]:.2f}", fontsize=5.4, labelpad=1.5)
    for n, k in enumerate(show):
        ax = axes[r, 3 + n]
        ax.imshow(np.asarray(Image.fromarray(comp[k]).resize((224, 224), Image.BILINEAR)))
        ax.set_xlabel(short(int(p[k])), fontsize=5.4, labelpad=1.5)
    axes[r, 4].annotate(f"{int(round(8 * pr.diff_flip[i]))} of 8 swaps flip", (1.05, 0.5), xycoords="axes fraction",
                        rotation=90, va="center", fontsize=5.4)
for cc, t in enumerate(["Input, leaf boxes", "Grad-CAM", "Occlusion", "Swap 1", "Swap 2"]):
    axes[0, cc].set_title(t, fontsize=6, pad=2.5)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.subplots_adjust(wspace=0.05, hspace=0.32, left=0.1, right=0.96, top=0.94, bottom=0.05)
fig.savefig(os.path.join(FIG, "fig_cases.pdf"))
fig.savefig(os.path.join(FIG, "fig_cases.png"), dpi=200)
print([(int(pr.idx[i]), classes[int(pr.y[i])], round(pr.gradcam_Enorm[i], 2), pr.diff_flip[i]) for i, _ in rows])
