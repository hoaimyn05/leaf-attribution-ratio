"""Protocol C, P12: ROAD sensitivity for the seed-0 baseline models (test images, descriptive).
Variants: (1) removal fill = noisy linear imputation (main) vs constant dataset-mean fill;
(2) a random map as a sanity control; (3) IG with a blurred-image baseline instead of the zero baseline;
(4) all images vs correct-only and low (10-50%) vs high (50-90%) removal levels are computed in
analyze_roadsens.py from the per-level curves. Writes results/runs/base_<model>_s0/roadsens.csv."""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients

import attrib_lib as AL
from common import DEVICE, METHODS, build_model, load_data, mask_input, run_dir, to_input

model_name = sys.argv[1]
df, imgs, masks, classes = load_data()
te = df.index[df.role == "test"].to_numpy()
out = run_dir(model_name, 0, "base")
net = build_model(model_name, len(classes), pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=DEVICE))
net.eval()
for p in net.parameters():
    p.requires_grad_(False)
orig_impute = AL.impute


def meanfill(x, keep, **kw):
    return keep * x          # removed pixels -> 0 in normalised space, i.e. the dataset mean colour


def blur(x, sigma=10.0):
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


rows = []
gen = torch.Generator().manual_seed(4242)
for k in range(0, len(te), 16):
    idx = te[k:k + 16]
    x = to_input(np.asarray(imgs)[idx])
    Mi = mask_input(np.asarray(masks)[idx]).to(DEVICE)
    with torch.no_grad():
        pred = net(x).argmax(1)
    maps = AL.attribute_all(net, model_name, x, pred)
    maps["random"] = torch.rand(maps["gradcam"].shape, generator=gen).to(DEVICE)
    ig = IntegratedGradients(net)
    maps["ig_blur"] = ig.attribute(x, baselines=blur(x), target=pred, n_steps=32, internal_batch_size=64).abs().sum(1).detach()
    rec = {"idx": idx, "pred": pred.cpu().numpy(), "y": df.y.to_numpy()[idx]}
    for name, A in maps.items():
        _, _, E, En = AL.leaf_stats(A.float(), Mi)
        rec[f"{name}_Enorm"] = En.cpu().numpy()
        for fill, fn in [("imp", orig_impute), ("mean", meanfill)]:
            if fill == "mean" and name == "ig_blur":
                continue
            AL.impute = fn
            morf, lerf, sc = AL.road_scores(net, x, A.float(), pred, gen)
            AL.impute = orig_impute
            rec[f"{name}_{fill}_road"] = sc.cpu().numpy()
            for j, lv in enumerate(AL.LEVELS):
                rec[f"{name}_{fill}_morf{int(lv * 100)}"] = morf[:, j].cpu().numpy()
                rec[f"{name}_{fill}_lerf{int(lv * 100)}"] = lerf[:, j].cpu().numpy()
    rows.append(pd.DataFrame(rec))
    print(f"roadsens {model_name}: {k + len(idx)}/{len(te)}", flush=True)
res = pd.concat(rows, ignore_index=True)
res["correct"] = res.y == res.pred
res.to_csv(os.path.join(out, "roadsens.csv"), index=False)
print(f"DONE roadsens {model_name} device {DEVICE}", flush=True)
