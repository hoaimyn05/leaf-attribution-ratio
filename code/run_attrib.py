"""Attribution maps, E and ROAD for one trained run.
Usage: python run_attrib.py <model> <seed> <cond>
Writes results/runs/<cond>_<model>_s<seed>/per_image.csv (+ maps_seed0.npz for seed 0)."""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from attrib_lib import LEVELS, attribute_all, leaf_stats, road_scores
from common import DEVICE, METHODS, build_model, load_data, mask_input, run_dir, set_seed, to_input

model_name, seed, cond = sys.argv[1], int(sys.argv[2]), sys.argv[3]
do_road = cond in ("base", "smoke")
BS = 16

df, imgs, masks, classes = load_data()
te = df.index[df.role == "test"].to_numpy()
out = run_dir(model_name, seed, cond)
model = build_model(model_name, len(classes), pretrained=False).to(DEVICE)
model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=DEVICE))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
set_seed(1000 + seed)
gen = torch.Generator().manual_seed(1000 + seed)

rows, keep_maps = [], {m: [] for m in METHODS}
t0 = time.time()
for k in range(0, len(te), BS):
    idx = te[k:k + BS]
    x = to_input(np.asarray(imgs)[idx])
    M = mask_input(np.asarray(masks)[idx]).to(DEVICE)
    with torch.no_grad():
        prob = model(x).float().softmax(1)
    pred = prob.argmax(1)
    x.requires_grad_(False)
    maps = attribute_all(model, model_name, x, pred)
    rec = {"idx": idx, "y": df.y.to_numpy()[idx], "pred": pred.cpu().numpy(),
           "p_pred": prob.max(1).values.cpu().numpy()}
    for meth in METHODS:
        A = maps[meth].float()
        m, a, E, En = leaf_stats(A, M)
        rec[f"{meth}_m"] = m.cpu().numpy()
        rec[f"{meth}_E"] = E.cpu().numpy()
        rec[f"{meth}_Enorm"] = En.cpu().numpy()
        rec["a"] = a.cpu().numpy()
        if do_road:
            morf, lerf, sc = road_scores(model, x, A, pred, gen)
            rec[f"{meth}_road"] = sc.cpu().numpy()
            for j, lv in enumerate(LEVELS):
                rec[f"{meth}_morf{int(lv * 100)}"] = morf[:, j].cpu().numpy()
                rec[f"{meth}_lerf{int(lv * 100)}"] = lerf[:, j].cpu().numpy()
        if seed == 0:
            keep_maps[meth].append(A.half().cpu().numpy())
    rows.append(pd.DataFrame(rec))
    print(f"{cond} {model_name} s{seed}: {k + len(idx)}/{len(te)} {time.time() - t0:.0f}s", flush=True)

res = pd.concat(rows, ignore_index=True)
res["correct"] = res.y == res.pred
res.to_csv(os.path.join(out, "per_image.csv"), index=False)
if seed == 0:
    np.savez_compressed(os.path.join(out, "maps_seed0.npz"),
                        idx=te, **{m: np.concatenate(v) for m, v in keep_maps.items()})
print(f"DONE attrib {cond} {model_name} s{seed} acc {res.correct.mean():.3f} "
      f"{time.time() - t0:.0f}s device {DEVICE}", flush=True)
