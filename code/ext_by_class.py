"""Exploratory (post-lock, not part of LOCK_P10): FieldPlant results without corn leaf blight.
The external set is 87% corn leaf blight. This reports, per class and for the non-blight images
together, top-1 accuracy, LRR rate, swap flip rate and median Grad-CAM E/Enorm (15 baseline runs),
and re-runs the protocol C contrasts C1 to C4 on the non-blight images with the frozen validation
fits and signs, under the locked eligibility rule and under the uniform rule (zero random map = 0).
No model is run. Writes results/analysis/P10_by_class.json."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import METHODS, RES, SEEDS

M3 = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
B = 2000
RNG = np.random.default_rng(20261208)
MAJOR = "Corn leaf blight"
SINGLE = [f"{m}_Enorm" for m in METHODS] + [f"{m}_E" for m in METHODS] + [f"{m}_m" for m in METHODS] + \
         ["a", "margin", "p_pred", "center_Enorm", "rand_Enorm"]
TARGETS = {"LRR": lambda d: d.lrr.astype(bool).to_numpy(), "SWAP": lambda d: (d.diff_flip >= 0.5).to_numpy()}
fit = json.load(open(os.path.join(RES, "analysis", "protocolC_val_fit.json")))
lab = pd.read_csv(os.path.join(RES, "data_audit_ext", "index.csv")).label.to_numpy()


def load(sens):
    R = {}
    for m in M3:
        for s in SEEDS:
            d = pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s{s}", "probe_ext.csv"))
            assert (d.idx.to_numpy() == np.arange(len(lab))).all()
            d["a2"] = d.a ** 2
            if sens:
                d.loc[d.rand_Enorm.isna() & (d.a <= 0.98), "rand_Enorm"] = 0.0
            d["elig"] = (d.a <= 0.98) & d[SINGLE].notna().all(1) & d.diff_flip.notna()
            R[m, s] = d
    return R


def auc(y, sc):
    y = np.asarray(y, bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(sc)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def combo(d, t, m, name):
    f = fit["models"][f"{t}/{m}/{name}"]
    X = (d[f["cols"]].to_numpy() - np.array(f["mean"])) / np.array(f["scale"])
    return X @ np.array(f["coef"]) + f["intercept"]


def protocol_c(R, keep):
    ELIG = np.logical_and.reduce([R[k].elig.to_numpy() for k in R]) & keep
    E_ix = np.flatnonzero(ELIG)
    S = {}
    for t in TARGETS:
        for k, d in R.items():
            for sc in ["gradcam_Enorm", "gradcam_E", "a", "margin"]:
                S[t, sc, k] = fit["sign"][f"{t}/{sc}"] * d[sc].to_numpy()
            for name in ["base", "base+En"]:
                S[t, name, k] = combo(d, t, k[0], name)

    def mm(t, sc, ix):
        return float(np.nanmean([auc(TARGETS[t](R[k])[ix], S[t, sc, k][ix]) for k in R]))

    out = {"n_eligible": int(len(E_ix)), "classes": pd.Series(lab[E_ix]).value_counts().to_dict()}
    for t in TARGETS:
        pos = [int(TARGETS[t](R[k])[E_ix].sum()) for k in R]
        res = {"positives_per_run_mean": float(np.mean(pos)), "positives_per_run_min": int(min(pos)),
               "auroc": {sc: mm(t, sc, E_ix) for sc in ["gradcam_Enorm", "gradcam_E", "a", "margin", "base", "base+En"]},
               "contrasts": {}}
        for cname, (s1, s0) in {"C1_base+En_minus_base" if t == "LRR" else "C2_base+En_minus_base": ("base+En", "base"),
                                "Enorm_minus_E_GC": ("gradcam_Enorm", "gradcam_E"),
                                "Enorm_GC_minus_area": ("gradcam_Enorm", "a")}.items():
            est = mm(t, s1, E_ix) - mm(t, s0, E_ix)
            bs = []
            for _ in range(B):
                ix = RNG.choice(E_ix, len(E_ix))
                bs.append(mm(t, s1, ix) - mm(t, s0, ix))
            res["contrasts"][cname] = {"estimate": est, "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
        out[t] = res
    return out


R = load(False)
out = {"note": "exploratory, post-lock; frozen validation fits and signs; no model run", "per_class": {}}
groups = {c: lab == c for c in pd.unique(lab)} | {"non-blight": lab != MAJOR, "all": np.ones(len(lab), bool)}
for g, keep in groups.items():
    r = {"n": int(keep.sum())}
    for m in M3:
        d = pd.concat([R[m, s][keep] for s in SEEDS])
        r[m] = {"acc": float(d.correct.mean()), "lrr_rate": float(d.lrr.mean()), "swap_flip_rate": float(d.diff_flip.mean()),
                "median_gc_E": float(d.gradcam_E.median()), "median_gc_Enorm": float(d.gradcam_Enorm.median())}
    for k in ["acc", "lrr_rate", "swap_flip_rate", "median_gc_Enorm"]:
        r[f"mean3_{k}"] = float(np.mean([r[m][k] for m in M3]))
    r["median_a"] = float(np.median(R[M3[0], 0].a.to_numpy()[keep]))
    out["per_class"][g] = r
nb = lab != MAJOR
out["protocolC_nonblight_locked"] = protocol_c(R, nb)
out["protocolC_nonblight_uniform"] = protocol_c(load(True), nb)
json.dump(out, open(os.path.join(RES, "analysis", "P10_by_class.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
