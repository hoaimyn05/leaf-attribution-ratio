"""Protocol C, P11: leaf-paste vs matched augmentation controls (test split, confirmation).
Conditions: base, paste, shapepaste, cutmix; models MobileNetV3-S and ResNet-18; seeds 0-4.
Endpoints per run: accuracy, macro-F1, leaf-only accuracy (background-removed input), LRR rate,
SWAP rate (mean diff_flip). Contrasts paste - X, averaged over the 10 (model, seed) pairs,
95% bootstrap CI over test images. Writes results/analysis/protocolC_P11.json."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import MODELS, RES, SEEDS

CONDS = ["base", "paste", "shapepaste", "cutmix"]
RNG = np.random.default_rng(20261208)
B = 2000
R = {(c, m, s): pd.read_csv(os.path.join(RES, "runs", f"{c}_{m}_s{s}", "probe_test.csv")) for c in CONDS for m in MODELS for s in SEEDS}
N = len(R["base", MODELS[0], 0])


def endpoints(d, ix):
    d = d.iloc[ix]
    return {"acc": 100 * (d.pred == d.y).mean(), "macro_f1": 100 * f1_score(d.y, d.pred, average="macro"),
            "leaf_only_acc": 100 * (d.pred_bgrm == d.y).mean(), "lrr_rate": 100 * d.lrr.mean(),
            "swap_flip": 100 * d.diff_flip.mean()}


def cond_mean(c, ix):
    v = [endpoints(R[c, m, s], ix) for m in MODELS for s in SEEDS]
    return {k: float(np.mean([x[k] for x in v])) for k in v[0]}


full = np.arange(N)
out = {"means": {c: cond_mean(c, full) for c in CONDS},
       "per_model": {c: {m: {k: float(np.mean([endpoints(R[c, m, s], full)[k] for s in SEEDS])) for k in endpoints(R[c, m, 0], full)}
                         for m in MODELS} for c in CONDS}}
bs = {c: [] for c in CONDS}
for _ in range(B):
    ix = RNG.integers(0, N, N)
    for c in CONDS:
        bs[c].append(cond_mean(c, ix))
out["contrasts"] = {}
for other in ["base", "shapepaste", "cutmix"]:
    for k in out["means"]["paste"]:
        d = [b1[k] - b0[k] for b1, b0 in zip(bs["paste"], bs[other])]
        out["contrasts"][f"paste-{other}/{k}"] = {"estimate": out["means"]["paste"][k] - out["means"][other][k],
                                                  "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
lo = lambda k, o: out["contrasts"][f"paste-{o}/{k}"]["ci95"]
out["decision"] = {
    "paste_specifically_lowers_swap_flip": all(lo("swap_flip", o)[1] < 0 for o in ["base", "shapepaste", "cutmix"]),
    "paste_specifically_raises_leaf_only_acc": all(lo("leaf_only_acc", o)[0] > 0 for o in ["base", "shapepaste", "cutmix"])}
json.dump(out, open(os.path.join(RES, "analysis", "protocolC_P11.json"), "w"), indent=1)
print(json.dumps({"means": out["means"], "decision": out["decision"]}, indent=1))
for k, v in out["contrasts"].items():
    print(k, round(v["estimate"], 2), np.round(v["ci95"], 2))
