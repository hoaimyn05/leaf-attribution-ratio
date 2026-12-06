"""Protocol C analysis (P07, P08). Usage: python analyze_c.py <split: val|test>
val = pilot/development: fits the combined scores and fixes score signs; test = confirmation with the
frozen fits from protocolC_val_fit.json. Writes results/analysis/protocolC_<split>.json.

Targets (per image, per run): LRR = class retained after leaf removal; SWAP = majority of the eight
other-class background swaps change the prediction (diff_flip >= 0.5). Secondary: continuous diff_dp.
Scores: single scores and two logistic models fitted on val per architecture:
  base = [a, a^2, margin, center_Enorm, rand_Enorm];  base+En = base + [-Enorm(Grad-CAM)].
Eligibility (same for every score within a run): a <= 0.98 and every score defined."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import METHODS, RES, SEEDS

split = sys.argv[1]
OUT = os.path.join(RES, "analysis")
M3 = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
B = 2000
RNG = np.random.default_rng(20261207)
SINGLE = [f"{m}_Enorm" for m in METHODS] + [f"{m}_E" for m in METHODS] + [f"{m}_m" for m in METHODS] + \
         ["a", "margin", "p_pred", "center_Enorm", "rand_Enorm"]
BASE = ["a", "a2", "margin", "center_Enorm", "rand_Enorm"]
TARGETS = {"LRR": lambda d: d.lrr.astype(bool).to_numpy(), "SWAP": lambda d: (d.diff_flip >= 0.5).to_numpy()}

R = {}
for m in M3:
    for s in SEEDS:
        d = pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s{s}", f"probe_{split}.csv"))
        d["a2"] = d.a ** 2
        if os.environ.get("SENS") == "1":   # post-lock sensitivity: zero random-network map = uniform map
            d.loc[d.rand_Enorm.isna() & (d.a <= 0.98), "rand_Enorm"] = 0.0
        d["elig"] = (d.a <= 0.98) & d[SINGLE].notna().all(1) & d.diff_flip.notna()
        R[m, s] = d
idx0 = R[M3[0], 0].idx.to_numpy()
assert all((R[k].idx.to_numpy() == idx0).all() for k in R)
N = len(idx0)
ELIG = np.logical_and.reduce([R[k].elig.to_numpy() for k in R])   # one mask for every run and score
out = {"split": split, "n_images": int(N), "n_eligible": int(ELIG.sum())}


def auc(y, sc):
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn's roc_auc_score)."""
    y = np.asarray(y, bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(sc)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, sc):
    return np.nan if y.min() == y.max() else average_precision_score(y, sc)


assert abs(auc(np.array([0, 1, 1, 0, 1]), np.array([.1, .4, .35, .8, .4])) -
           roc_auc_score([0, 1, 1, 0, 1], [.1, .4, .35, .8, .4])) < 1e-12


# ---------- fits and signs (val only) ----------
fitf = os.path.join(OUT, "protocolC_val_fit.json")
if split == "val":
    fit = {"sign": {}, "models": {}}
    for t, tf in TARGETS.items():
        for sc in SINGLE:
            v = np.nanmean([auc(tf(R[k])[ELIG], R[k][sc].to_numpy()[ELIG]) for k in R])
            fit["sign"][f"{t}/{sc}"] = 1 if v >= 0.5 else -1
        for m in M3:
            X = pd.concat([R[m, s][ELIG] for s in SEEDS])
            y = np.concatenate([tf(R[m, s])[ELIG] for s in SEEDS])
            for name, cols in [("base", BASE), ("base+En", BASE + ["gradcam_Enorm"])]:
                sc_ = StandardScaler().fit(X[cols].to_numpy())
                lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc_.transform(X[cols].to_numpy()), y)
                fit["models"][f"{t}/{m}/{name}"] = {"cols": cols, "mean": sc_.mean_.tolist(), "scale": sc_.scale_.tolist(),
                                                    "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    json.dump(fit, open(fitf, "w"), indent=1)
fit = json.load(open(fitf))


def combo(d, t, m, name):
    f = fit["models"][f"{t}/{m}/{name}"]
    X = (d[f["cols"]].to_numpy() - np.array(f["mean"])) / np.array(f["scale"])
    return X @ np.array(f["coef"]) + f["intercept"]


# score matrix per (target, score, run) on eligible images
S = {}
for t, tf in TARGETS.items():
    for k, d in R.items():
        for sc in SINGLE:
            S[t, sc, k] = fit["sign"][f"{t}/{sc}"] * d[sc].to_numpy()
        for name in ["base", "base+En"]:
            S[t, name, k] = combo(d, t, k[0], name)
ALL = SINGLE + ["base", "base+En"]


def mean_metric(t, sc, ix, fn=auc, models=M3):
    return float(np.nanmean([fn(TARGETS[t](R[k])[ix], S[t, sc, k][ix]) for k in R if k[0] in models]))


E_ix = np.flatnonzero(ELIG)
for t in TARGETS:
    res = {"positives_per_run_mean": float(np.mean([TARGETS[t](R[k])[ELIG].sum() for k in R])),
           "auroc": {}, "auprc": {}, "auroc_per_model": {}}
    for sc in ALL:
        res["auroc"][sc] = mean_metric(t, sc, E_ix)
        res["auprc"][sc] = mean_metric(t, sc, E_ix, ap)
        res["auroc_per_model"][sc] = {m: mean_metric(t, sc, E_ix, auc, [m]) for m in M3}
    res["prevalence"] = float(np.mean([TARGETS[t](R[k])[ELIG].mean() for k in R]))
    # paired contrasts, bootstrap over images (same resample for every run, model and score)
    contrasts = {"base+En_minus_base": ("base+En", "base"), "Enorm_minus_E_GC": ("gradcam_Enorm", "gradcam_E"),
                 "Enorm_GC_minus_area": ("gradcam_Enorm", "a"), "Enorm_GC_minus_margin": ("gradcam_Enorm", "margin"),
                 "Enorm_GC_minus_center": ("gradcam_Enorm", "center_Enorm"), "Enorm_GC_minus_rand": ("gradcam_Enorm", "rand_Enorm")}
    res["contrasts"] = {}
    for cname, (s1, s0) in contrasts.items():
        for fn, lab in [(auc, "auroc"), (ap, "auprc")]:
            est = mean_metric(t, s1, E_ix, fn) - mean_metric(t, s0, E_ix, fn)
            bs = []
            for _ in range(B if fn is auc else 200):
                ix = RNG.choice(E_ix, len(E_ix))
                bs.append(mean_metric(t, s1, ix, fn) - mean_metric(t, s0, ix, fn))
            res["contrasts"][f"{cname}/{lab}"] = {"estimate": est, "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
    # area strata (tertile cut points fixed on the full image set of this split)
    a = R[M3[0], 0].a.to_numpy()
    cuts = np.nanpercentile(a[ELIG], [100 / 3, 200 / 3])
    res["area_strata"] = {}
    for j, (lo, hi) in enumerate([(-1, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 2)]):
        ix = np.flatnonzero(ELIG & (a > lo) & (a <= hi))
        res["area_strata"][f"T{j + 1}"] = {"a_range": [float(max(lo, 0)), float(min(hi, 1))], "n": int(len(ix)),
                                           **{sc: mean_metric(t, sc, ix) for sc in ["gradcam_Enorm", "gradcam_E", "a", "base", "base+En"]}}
    out[t] = res

# ---------- P08 descriptive: swap conditions ----------
desc = {}
for m in M3:
    d = pd.concat([R[m, s] for s in SEEDS])
    desc[m] = {f"{c}_{v}": float(d[f"{c}_{v}"].mean()) for c in ["diff", "same", "sham", "blur"] for v in ["flip", "dp"]}
    desc[m]["lrr_rate"] = float(d.lrr.mean())
    desc[m]["n_sham_defined"] = int(R[m, 0].sham_flip.notna().sum())
    dd = pd.concat([R[m, s][R[m, s].sham_flip.notna()] for s in SEEDS])
    desc[m]["diff_minus_sham_flip_same_images"] = float((dd.diff_flip - dd.sham_flip).mean())
    desc[m]["diff_minus_same_dp"] = float((d.diff_dp - d.same_dp).mean())
    desc[m]["spearman_Enorm_GC_vs_diff_dp"] = float(stats.spearmanr(d.gradcam_Enorm, d.diff_dp, nan_policy="omit").statistic)
    desc[m]["spearman_area_vs_diff_dp"] = float(stats.spearmanr(d.a, d.diff_dp, nan_policy="omit").statistic)
    desc[m]["partial_spearman_Enorm_diff_dp_given_area"] = float(
        pd.DataFrame({"e": d.gradcam_Enorm.rank(), "y": d.diff_dp.rank(), "a": d.a.rank()}).dropna().pipe(
            lambda z: np.corrcoef(z.e - np.polyval(np.polyfit(z.a, z.e, 1), z.a), z.y - np.polyval(np.polyfit(z.a, z.y, 1), z.a))[0, 1]))
out["P08_descriptive"] = desc
json.dump(out, open(os.path.join(OUT, f"protocolC_{split}{'_sens' if os.environ.get('SENS') == '1' else ''}.json"), "w"), indent=1)
for t in TARGETS:
    r = out[t]
    print(t, "prev", round(r["prevalence"], 3), "| AUROC En/E/a/base/base+En:",
          *[round(r["auroc"][k], 3) for k in ["gradcam_Enorm", "gradcam_E", "a", "base", "base+En"]])
    for c, v in r["contrasts"].items():
        print("   ", c, round(v["estimate"], 3), np.round(v["ci95"], 3))
print(json.dumps(desc, indent=1))
