"""Addendum A: test-time ablation of trained base/paste models (no retraining).
For each run, predict on leaf-removed and background-removed test images (fp32).
Writes results/runs/<run>/ablate.csv with idx, pred_leafrm, p_leafrm, pred_bgrm, p_bgrm."""
import os
import sys

import numpy as np
import pandas as pd
import torch

from common import DEVICE, RES, ablate, build_model, load_data, to_input

models = sys.argv[1:] or ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
df, imgs, masks, classes = load_data()
te = df.index[df.role == "test"].to_numpy()
I, M = np.asarray(imgs)[te], np.asarray(masks)[te]
X = {k: ablate(I, M, k) for k in ["leafrm", "bgrm"]}
for cond in ["base", "paste"]:
    for m in models:
        for s in range(5):
            d = os.path.join(RES, "runs", f"{cond}_{m}_s{s}")
            if not os.path.exists(os.path.join(d, "best.pt")) or os.path.exists(os.path.join(d, "ablate.csv")):
                continue
            net = build_model(m, len(classes), pretrained=False).to(DEVICE)
            net.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=DEVICE))
            net.eval()
            out = {"idx": te}
            with torch.no_grad():
                for k, x in X.items():
                    p = torch.cat([net(to_input(x[i:i + 64])).float().softmax(1) for i in range(0, len(x), 64)])
                    out[f"pred_{k}"] = p.argmax(1).cpu().numpy()
                    out[f"p_{k}"] = p.max(1).values.cpu().numpy()
            pd.DataFrame(out).to_csv(os.path.join(d, "ablate.csv"), index=False)
            print("ablate", cond, m, s, flush=True)
