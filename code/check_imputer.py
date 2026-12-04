"""Check the CG imputer against the reference sparse solver of the ROAD authors
(as shipped in pytorch-grad-cam), noise switched off."""
import json
import os

import numpy as np
import torch
from pytorch_grad_cam.metrics.road import NoisyLinearImputer

from attrib_lib import impute
from common import RES, load_data, to_input

df, imgs, masks, _ = load_data()
te = df.index[df.role == "test"].to_numpy()[:4]
x = to_input(np.asarray(imgs)[te]).cpu()
g = torch.Generator().manual_seed(0)
res = []
for i in range(len(te)):
    for kind, frac in [("random", 0.5), ("random", 0.9), ("block", 0.5)]:
        if kind == "random":
            keep = (torch.rand(224, 224, generator=g) > frac).float()
        else:
            keep = torch.ones(224, 224)
            keep[40:200, 30:190] = 0
        ref = NoisyLinearImputer(noise=0.0)(x[i], keep)
        ours = impute(x[i:i + 1].cuda(), keep.view(1, 1, 224, 224).cuda(), noise=0.0).cpu()[0]
        miss = keep == 0
        diff = (ref - ours)[:, miss].abs()
        res.append({"img": int(i), "mask": kind, "removed": float(miss.float().mean()),
                    "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                    "pixel_std": float(x[i].std())})
        print(res[-1])
json.dump(res, open(os.path.join(RES, "imputer_check.json"), "w"), indent=1)
