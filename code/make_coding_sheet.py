"""Prepare the error-cause coding sheet for two independent human coders (proposal sec. 5).
Samples 100 misclassified test predictions from the seed-0 baseline models (50 per model,
seed 20261204), renders each case (input + leaf boxes + Grad-CAM) and writes two blank
CSVs, one per coder. Coders must work independently and not see each other's file.
Run kappa.py once both files are filled in."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import MODELS, RES, ROOT, load_data

OUT = os.path.join(ROOT, "error_coding")
os.makedirs(os.path.join(OUT, "cases"), exist_ok=True)
df, imgs, masks, classes = load_data()
imgs, masks = np.asarray(imgs), np.asarray(masks)
rng = np.random.RandomState(20261204)
CATS = ["background_resembles_disease", "leaf_occluded", "classes_too_similar", "label_suspected_wrong", "other"]
rows = []
for m in MODELS:
    pr = pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s0", "per_image.csv"))
    mp = np.load(os.path.join(RES, "runs", f"base_{m}_s0", "maps_seed0.npz"))
    wrong = np.where(~pr.correct)[0]
    take = rng.choice(wrong, size=min(50, len(wrong)), replace=False)
    for i in sorted(take):
        gi = int(pr.idx[i])
        case = f"{m[:3]}_{gi:04d}"
        im = np.asarray(Image.fromarray(imgs[gi]).resize((224, 224)))
        M = np.asarray(Image.fromarray(masks[gi] * 255).resize((224, 224), Image.NEAREST)) > 127
        A = mp["gradcam"][i].astype(float)
        fig, ax = plt.subplots(1, 2, figsize=(6, 3.2))
        ax[0].imshow(im); ax[0].contour(M, levels=[0.5], colors=["#257de0"])
        ax[1].imshow(im); ax[1].imshow(A, cmap="Reds", alpha=0.55)
        for a in ax:
            a.axis("off")
        fig.suptitle(f"{case}\ntrue: {classes[int(pr.y[i])]}   predicted: {classes[int(pr.pred[i])]}", fontsize=9)
        fig.savefig(os.path.join(OUT, "cases", case + ".png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        rows.append({"case": case, "model": m, "image": df.path[gi], "true": classes[int(pr.y[i])],
                     "predicted": classes[int(pr.pred[i])], "gradcam_E": round(float(pr.gradcam_E[i]), 3),
                     "cause": "", "note": ""})
sheet = pd.DataFrame(rows)
for c in ["coder1", "coder2"]:
    sheet.to_csv(os.path.join(OUT, f"{c}.csv"), index=False)
with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
    f.write("# Error-cause coding (two independent coders)\n\n"
            f"{len(sheet)} misclassified test predictions (seed-0 baseline models). Open `cases/<case>.png`.\n"
            "Fill column `cause` in your own CSV with exactly one of:\n\n" +
            "\n".join(f"- `{c}`" for c in CATS) +
            "\n\nDo not look at the other coder's file. Then run `python code/kappa.py`.\n")
print(len(sheet), "cases written to", OUT)
