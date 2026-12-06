"""Protocol C, P12 summary: method rankings by ROAD under each variant (descriptive).
Writes results/analysis/protocolC_P12.json."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import METHODS, RES

LO, HI = [10, 30, 50], [50, 70, 90]
out = {}
for m in ["mobilenet_v3_small", "resnet18"]:
    d = pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s0", "roadsens.csv"))
    meths = METHODS + ["random", "ig_blur"]

    def score(sub, meth, fill, levels=None):
        if levels is None:
            return float(sub[f"{meth}_{fill}_road"].mean())
        return float(np.mean([((sub[f"{meth}_{fill}_lerf{l}"] - sub[f"{meth}_{fill}_morf{l}"]) / 2).mean() for l in levels]))

    c = d[d.correct]
    var = {"main (imputation, correct)": {k: score(c, k, "imp") for k in meths},
           "imputation, all images": {k: score(d, k, "imp") for k in meths},
           "mean fill, correct": {k: score(c, k, "mean") for k in meths if k != "ig_blur"},
           "imputation, low levels 10-50%": {k: score(c, k, "imp", LO) for k in meths},
           "imputation, high levels 50-90%": {k: score(c, k, "imp", HI) for k in meths}}
    ref = [var["main (imputation, correct)"][k] for k in METHODS]
    res = {}
    for name, v in var.items():
        r = [v[k] for k in METHODS]
        res[name] = {"scores": v, "ranking": sorted(METHODS, key=lambda k: -v[k]),
                     "kendall_tau_vs_main": float(stats.kendalltau(ref, r).statistic)}
    res["ig_blur_Enorm_median_correct"] = float(c.ig_blur_Enorm.median())
    res["ig_zero_Enorm_median_correct"] = float(c.ig_Enorm.median())
    out[m] = res
json.dump(out, open(os.path.join(RES, "analysis", "protocolC_P12.json"), "w"), indent=1)
for m, r in out.items():
    print(m)
    for k, v in r.items():
        if isinstance(v, dict):
            print("  ", k, v["ranking"], "tau", round(v["kendall_tau_vs_main"], 2),
                  "random", round(v["scores"].get("random", np.nan), 3), "ig_blur", round(v["scores"].get("ig_blur", np.nan), 3))
        else:
            print("  ", k, round(v, 3))
