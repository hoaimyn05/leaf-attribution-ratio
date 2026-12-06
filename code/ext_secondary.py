"""P10 secondary endpoints on FieldPlant: accuracy of the 27-way prediction and with the argmax
restricted to the six mapped classes, LRR rate and swap flip rate per architecture (mean over seeds).
Writes results/analysis/P10_secondary.json."""
import json
import os

import numpy as np
import pandas as pd
import torch

from common import DEVICE, RES, ROOT, SEEDS, build_model, run_dir, to_input

M3 = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
df = pd.read_csv(os.path.join(RES, "data_audit_ext", "index.csv"))
imgs = np.load(os.path.join(ROOT, "data", "cache_ext", "imgs256.npy"), mmap_mode="r")
classes = json.load(open(os.path.join(RES, "data_audit", "classes.json")))
mapped = sorted(df.y.unique())
y = df.y.to_numpy()
out = {"n_images": int(len(df)), "per_class": df.label.value_counts().to_dict(), "device": DEVICE}
for m in M3:
    r = {"acc_27way": [], "acc_mapped6": [], "lrr_rate": [], "swap_flip_rate": []}
    for s in SEEDS:
        d = pd.read_csv(os.path.join(run_dir(m, s, "base"), "probe_ext.csv"))
        r["acc_27way"].append(d.correct.mean()); r["lrr_rate"].append(d.lrr.mean()); r["swap_flip_rate"].append(d.diff_flip.mean())
        net = build_model(m, len(classes), pretrained=False).to(DEVICE)
        net.load_state_dict(torch.load(os.path.join(run_dir(m, s, "base"), "best.pt"), map_location=DEVICE))
        net.eval()
        with torch.no_grad():
            L = torch.cat([net(to_input(np.asarray(imgs[k:k + 64]))).float().cpu() for k in range(0, len(imgs), 64)])
        r["acc_mapped6"].append(float((np.array(mapped)[L[:, mapped].argmax(1).numpy()] == y).mean()))
    out[m] = {k: float(np.mean(v)) for k, v in r.items()} | {"acc_27way_sd": float(np.std(r["acc_27way"]))}
json.dump(out, open(os.path.join(RES, "analysis", "P10_secondary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
