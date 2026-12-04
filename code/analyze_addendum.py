"""Analyses of PREREGISTRATION_ADDENDUM.md (A1-A4). Writes results/analysis/addendum.json."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from common import METHODS, RES, SEEDS, load_data

OUT = os.path.join(RES, "analysis")
RNG = np.random.default_rng(20261205)
B = 2000
M2 = ["mobilenet_v3_small", "resnet18"]
EFF_DONE = all(os.path.exists(os.path.join(RES, "runs", f"{c}_efficientnet_b0_s{s}", "ablate.csv")) for c in ["base", "paste"] for s in range(5))
M3 = M2 + (["efficientnet_b0"] if EFF_DONE else [])
df, _, _, classes = load_data()
te = df.index[df.role == "test"].to_numpy()
Y = df.y.to_numpy()[te]
N = len(te)


def man(cond, m, s):
    return json.load(open(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "manifest.json")))


def pi(cond, m, s):
    return pd.read_csv(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "per_image.csv"))


def ab(cond, m, s):
    return pd.read_csv(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "ablate.csv"))


def preds_from_run(cond, m, s):
    return np.load(os.path.join(RES, "runs", f"{cond}_{m}_s{s}", "test_pred.npy"))


def boot(fn):
    v = [fn(RNG.integers(0, N, N)) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


out = {"chance": 1 / len(classes), "majority_test_rate": float(pd.Series(Y).value_counts().iloc[0] / N)}

# ---------------- A1: train-and-test on ablated images ----------------
a1 = {}
for m in M2:
    P = {c: np.stack([preds_from_run(c, m, s) for s in SEEDS]) for c in ["leafrm", "bgrm", "geom"]}
    P["full"] = np.stack([pi("base", m, s).pred.to_numpy() for s in SEEDS])
    acc = {c: float(100 * (P[c] == Y).mean()) for c in P}
    per_seed = {c: list(map(float, 100 * (P[c] == Y).mean(1))) for c in P}
    diff_ci = boot(lambda i: 100 * ((P["leafrm"][:, i] == Y[i]).mean() - (P["geom"][:, i] == Y[i]).mean()))
    a1[m] = {"acc": acc, "acc_per_seed": per_seed, "leafrm_minus_geom": acc["leafrm"] - acc["geom"],
             "leafrm_minus_geom_ci": diff_ci, "meets": bool(acc["leafrm"] - acc["geom"] >= 10)}
out["A1"] = {"rule": "acc(leaf-removed) - acc(geometry-only) >= 10 points, both models", "per_model": a1,
             "confirmed": all(a1[m]["meets"] for m in M2)}

# ---------------- A2: test-time leaf removal, base vs paste ----------------
a2 = {}
for m in M3:
    r = {}
    for k in ["leafrm", "bgrm"]:
        b = [float(100 * (ab("base", m, s)[f"pred_{k}"].to_numpy() == Y).mean()) for s in SEEDS]
        p = [float(100 * (ab("paste", m, s)[f"pred_{k}"].to_numpy() == Y).mean()) for s in SEEDS]
        r[k] = {"base": b, "paste": p, "base_mean": float(np.mean(b)), "paste_mean": float(np.mean(p)),
                "n_seed_pairs_paste_lower": int(sum(pp < bb for pp, bb in zip(p, b)))}
    r["meets_mean"] = bool(r["leafrm"]["paste_mean"] < r["leafrm"]["base_mean"])
    r["meets_4of5"] = bool(r["leafrm"]["n_seed_pairs_paste_lower"] >= 4)
    a2[m] = r
out["A2"] = {"rule": "leaf-removed acc lower for paste (mean) in all 3 archs, and in >=4/5 seed pairs for >=2 archs",
             "per_model": a2,
             "confirmed": all(a2[m]["meets_mean"] for m in M3) and sum(a2[m]["meets_4of5"] for m in M3) >= 2}

# ---------------- A3: does E_norm detect background-dependent predictions? ----------------
lab, sE, sEn = {}, {}, {}
for m in M2:
    for s in SEEDS:
        d, a = pi("base", m, s), ab("base", m, s)
        assert (d.idx.values == a.idx.values).all()
        lab[m, s] = (a.pred_leafrm.to_numpy() == d.pred.to_numpy())
        for meth in METHODS:
            sE[m, s, meth] = -d[f"{meth}_E"].to_numpy()
            sEn[m, s, meth] = -d[f"{meth}_Enorm"].to_numpy()


def auc(y, sc, idx=None):
    if idx is not None:
        y, sc = y[idx], sc[idx]
    ok = ~np.isnan(sc)
    y, sc = y[ok], sc[ok]
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, sc)


def mean_auc(S, idx=None):
    return float(np.nanmean([auc(lab[m, s], S[m, s, meth], idx) for m in M2 for s in SEEDS for meth in METHODS]))


per_pair = {}
for m in M2:
    for meth in METHODS:
        per_pair[f"{m}/{meth}"] = {
            "auc_Enorm": float(np.mean([auc(lab[m, s], sEn[m, s, meth]) for s in SEEDS])),
            "auc_E": float(np.mean([auc(lab[m, s], sE[m, s, meth]) for s in SEEDS]))}
a3 = {"bg_dependent_rate": {m: float(np.mean([lab[m, s].mean() for s in SEEDS])) for m in M2},
      "bg_dependent_rate_among_correct": {m: float(np.mean([lab[m, s][pi("base", m, s).correct.to_numpy()].mean() for s in SEEDS])) for m in M2},
      "mean_auc_Enorm": mean_auc(sEn), "mean_auc_E": mean_auc(sE),
      "mean_auc_Enorm_ci": boot(lambda i: mean_auc(sEn, i)), "mean_auc_E_ci": boot(lambda i: mean_auc(sE, i)),
      "per_pair": per_pair}
a3["confirmed"] = bool(a3["mean_auc_Enorm"] >= 0.60 and a3["mean_auc_Enorm"] > a3["mean_auc_E"])
out["A3"] = a3

# ---------------- A4: EfficientNet-B0 ----------------
m = "efficientnet_b0"
if not EFF_DONE:
    json.dump(out, open(os.path.join(OUT, "addendum_partial.json"), "w"), indent=1)
    print(json.dumps({k: (v if k != "A3" else {kk: vv for kk, vv in v.items() if kk != "per_pair"}) for k, v in out.items()}, indent=1)[:5000])
    raise SystemExit("EfficientNet runs incomplete: wrote partial results")
R = {(c, s): pi(c, m, s) for c in ["base", "paste"] for s in SEEDS}
a4 = {"acc": {c: [float(R[c, s].correct.mean()) for s in SEEDS] for c in ["base", "paste"]}}
for c in ["base", "paste"]:
    a4[f"median_E_{c}"] = {meth: float(np.mean([R[c, s].loc[R[c, s].correct, f"{meth}_E"].median() for s in SEEDS])) for meth in METHODS}
    a4[f"median_Enorm_{c}"] = {meth: float(np.mean([R[c, s].loc[R[c, s].correct, f"{meth}_Enorm"].median() for s in SEEDS])) for meth in METHODS}
taus, road = [], {meth: [] for meth in METHODS}
for s in SEEDS:
    c = R["base", s][R["base", s].correct]
    rd = [c[f"{meth}_road"].mean() for meth in METHODS]
    me = [c[f"{meth}_E"].median() for meth in METHODS]
    taus.append(float(stats.kendalltau(rd, me).statistic))
    for meth, v in zip(METHODS, rd):
        road[meth].append(float(v))
a4["road_mean"] = {k: float(np.mean(v)) for k, v in road.items()}
a4["taus"] = taus
a4["mean_tau"] = float(np.mean(taus))
a4["delta_E_methmean"] = float(np.mean([a4["median_E_paste"][k] - a4["median_E_base"][k] for k in METHODS]))
a4["delta_acc_points"] = float(100 * (np.mean(a4["acc"]["paste"]) - np.mean(a4["acc"]["base"])))
a4["n_params_M"] = 5.29
# exploratory: A3-style detection of background-dependent predictions on the third architecture
labE = {s: ab("base", m, s).pred_leafrm.to_numpy() == R["base", s].pred.to_numpy() for s in SEEDS}
a4["bg_dependent_rate"] = float(np.mean([labE[s].mean() for s in SEEDS]))
a4["auc_Enorm"] = {meth: float(np.mean([auc(labE[s], -R["base", s][f"{meth}_Enorm"].to_numpy()) for s in SEEDS])) for meth in METHODS}
a4["auc_E"] = {meth: float(np.mean([auc(labE[s], -R["base", s][f"{meth}_E"].to_numpy()) for s in SEEDS])) for meth in METHODS}
a4["mean_auc_Enorm"] = float(np.mean(list(a4["auc_Enorm"].values())))
a4["mean_auc_E"] = float(np.mean(list(a4["auc_E"].values())))
# H5-style comparison against the other two
mainR = json.load(open(os.path.join(OUT, "results.json")))
a4["abs_diff_vs"] = {mm: float(np.mean([abs(a4["median_E_base"][k] - mainR["E_table"][f"base/{mm}/{k}"]["median_E"]) for k in METHODS])) for mm in M2}
out["A4"] = a4

json.dump(out, open(os.path.join(OUT, "addendum.json"), "w"), indent=1)
print(json.dumps({k: (v if k != "A3" else {kk: vv for kk, vv in v.items() if kk != "per_pair"}) for k, v in out.items()}, indent=1)[:6000])
