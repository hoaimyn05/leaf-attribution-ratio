"""Revision statistics requested in P02/P05 (no new model runs). Writes results/analysis/revision_stats.json.
- H5 as an equivalence statement: bootstrap CI (over test images) of the mean |median E difference|.
- H1 multiplicity: one-sided Wilcoxon against 1.5 for all eight pairs, Holm-adjusted.
- A2 sign test with ties dropped vs counted as failures.
- E / E_norm eligibility: a > 0.98, a = 0, a = 1, zero-sum maps."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import METHODS, MODELS, RES, SEEDS, load_data

OUT = os.path.join(RES, "analysis")
RNG = np.random.default_rng(20261206)
B = 2000
df, _, _, _ = load_data()
te = df.index[df.role == "test"].to_numpy()
N = len(te)
P = {(m, s): pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s{s}", "per_image.csv")) for m in MODELS for s in SEEDS}
out = {}

# ---- H5 equivalence ----
def mean_abs_diff(ix):
    d = []
    for meth in METHODS:
        med = {}
        for m in MODELS:
            v = []
            for s in SEEDS:
                r = P[m, s].iloc[ix]
                v.append(np.nanmedian(r.loc[r.correct, f"{meth}_E"]))
            med[m] = np.mean(v)
        d.append(abs(med[MODELS[0]] - med[MODELS[1]]))
    return float(np.mean(d))

full = np.arange(N)
bs = [mean_abs_diff(RNG.integers(0, N, N)) for _ in range(B)]
out["H5_equivalence"] = {"mean_abs_diff": mean_abs_diff(full), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         "margin": 0.2, "upper_ci_below_margin": bool(np.percentile(bs, 97.5) < 0.2)}

# ---- H1: all eight pairs, Holm ----
ps = {}
for m in MODELS:
    for meth in METHODS:
        # pooled over seeds: per-image mean E over seeds where correct (as in the main analysis, seed-averaged)
        E = np.nanmean(np.stack([np.where(P[m, s].correct, P[m, s][f"{meth}_E"], np.nan) for s in SEEDS]), 0)
        E = E[~np.isnan(E)]
        ps[f"{m}/{meth}"] = float(stats.wilcoxon(E - 1.5, alternative="less").pvalue)
order = sorted(ps, key=ps.get)
holm, run = {}, 0.0
for k, key in enumerate(order):
    run = max(run, min(1.0, (len(order) - k) * ps[key]))
    holm[key] = run
out["H1_all_pairs"] = {"p_one_sided": ps, "p_holm": holm, "max_p_holm": max(holm.values())}

# ---- A2 sign test ties ----
ad = json.load(open(os.path.join(OUT, "addendum.json")))["A2"]["per_model"]
up = down = ties = 0
for m, r in ad.items():
    for b, p in zip(r["bgrm"]["base"], r["bgrm"]["paste"]):
        up += p > b
        down += p < b
        ties += p == b
out["A2_sign_test"] = {"up": int(up), "down": int(down), "ties": int(ties),
                       "p_ties_dropped": float(stats.binomtest(up, up + down, 0.5).pvalue),
                       "p_ties_as_failures": float(stats.binomtest(up, up + down + ties, 0.5).pvalue)}

# ---- eligibility of E / E_norm ----
a = df.leaf_frac.to_numpy()[te]
zero = {f"{m}/{meth}": int(sum(P[m, s][f"{meth}_m"].isna().sum() for s in SEEDS)) for m in MODELS for meth in METHODS}
pi = P[MODELS[0], 0]
out["eligibility"] = {"n_test": int(N), "a_eq_0": int((pi.a <= 0).sum()), "a_eq_1": int((pi.a >= 1).sum()),
                      "a_gt_0.98": int((pi.a > 0.98).sum()), "zero_sum_maps_over_5_seeds": zero,
                      "a_index_leaf_frac_gt_0.98": int((a > 0.98).sum())}
json.dump(out, open(os.path.join(OUT, "revision_stats.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
