"""Preregistered analyses (PREREGISTRATION.md). Writes results/analysis/."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import METHODS, MODELS, RES, SEEDS

OUT = os.path.join(RES, "analysis")
os.makedirs(OUT, exist_ok=True)
B = 2000
RNG = np.random.default_rng(20261204)
LEVELS = [10, 30, 50, 70, 90]


def load(cond, model, seed):
    d = os.path.join(RES, "runs", f"{cond}_{model}_s{seed}")
    return pd.read_csv(os.path.join(d, "per_image.csv")), json.load(open(os.path.join(d, "manifest.json")))


R = {}
MAN = {}
for cond in ["base", "paste"]:
    for m in MODELS:
        for s in SEEDS:
            R[cond, m, s], MAN[cond, m, s] = load(cond, m, s)
N = len(R["base", MODELS[0], 0])
for k in R:  # same image order in every run
    assert (R[k].idx.values == R["base", MODELS[0], 0].idx.values).all()


def arr(cond, m, col):
    """seeds x images array"""
    return np.stack([R[cond, m, s][col].to_numpy(dtype=float) for s in SEEDS])


def correct(cond, m):
    return arr(cond, m, "correct").astype(bool)


def seedmean_median(E, C, idx=None):
    """median over correct images per seed, mean over seeds; optional image resample idx"""
    if idx is not None:
        E, C = E[:, idx], C[:, idx]
    return float(np.mean([np.nanmedian(np.where(C[s], E[s], np.nan)) for s in range(E.shape[0])]))


def boot(fn):
    vals = [fn(RNG.integers(0, N, N)) for _ in range(B)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d) & (d != 0)]
    r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm)) if wp + wm > 0 else float("nan")


def per_image_seedmean(cond, m, col, only_correct=False):
    E = arr(cond, m, col)
    if only_correct:
        E = np.where(correct(cond, m), E, np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(E, 0)


out = {"n_test": int(N)}
pvals = {}

# ---------------- accuracy ----------------
acc = {}
for cond in ["base", "paste"]:
    for m in MODELS:
        a = [float(R[cond, m, s].correct.mean()) for s in SEEDS]  # fp32 predictions used for attribution
        v = [MAN[cond, m, s]["best_val_acc"] for s in SEEDS]
        acc[f"{cond}/{m}"] = {"test_mean": float(np.mean(a)), "test_sd": float(np.std(a, ddof=1)),
                              "test_per_seed": a, "test_fp16_per_seed": [MAN[cond, m, s]["test_acc"] for s in SEEDS], "val_mean": float(np.mean(v)),
                              "best_epochs": [MAN[cond, m, s]["best_epoch"] for s in SEEDS],
                              "train_seconds_mean": float(np.mean([MAN[cond, m, s]["train_seconds"] for s in SEEDS])),
                              "device": MAN[cond, m, 0]["device"], "gpu": MAN[cond, m, 0]["gpu"]}
out["accuracy"] = acc

# ---------------- E table (baseline, correct images) ----------------
leaf_a = R["base", MODELS[0], 0].a.to_numpy()
out["leaf_area"] = {"median": float(np.median(leaf_a)), "E_ceiling_median": float(np.median(1 / leaf_a)),
                    "share_ceiling_below_1.5": float(np.mean(1 / leaf_a < 1.5))}
Etab = {}
for cond in ["base", "paste"]:
    for m in MODELS:
        C = correct(cond, m)
        for meth in METHODS:
            E = arr(cond, m, f"{meth}_E")
            En = arr(cond, m, f"{meth}_Enorm")
            M_ = arr(cond, m, f"{meth}_m")
            Etab[f"{cond}/{m}/{meth}"] = {
                "median_E": seedmean_median(E, C),
                "median_E_ci": boot(lambda i: seedmean_median(E, C, i)),
                "median_E_per_seed": [float(np.nanmedian(E[s][C[s]])) for s in range(5)],
                "median_Enorm": seedmean_median(En, C),
                "median_Enorm_ci": boot(lambda i: seedmean_median(En, C, i)),
                "median_mass_in_leaf": seedmean_median(M_, C),
                "share_E_gt_1": float(np.mean([np.nanmean(E[s][C[s]] > 1) for s in range(5)])),
                "n_correct_mean": float(C.sum(1).mean()),
                "n_undefined_E": int(np.isnan(E).sum()),
            }
out["E_table"] = Etab

# ---------------- H1 ----------------
base_pairs = {(m, meth): Etab[f"base/{m}/{meth}"]["median_E"] for m in MODELS for meth in METHODS}
lowest = min(base_pairs, key=base_pairs.get)
e_img = per_image_seedmean("base", lowest[0], f"{lowest[1]}_E", only_correct=True)
e_img = e_img[~np.isnan(e_img)]
w = stats.wilcoxon(e_img - 1.5, alternative="less")
pvals["H1"] = float(w.pvalue)
out["H1"] = {"rule": "median E < 1.5 for at least one baseline (model, method) pair",
             "pairs_below_1.5": [f"{m}/{meth}" for (m, meth), v in base_pairs.items() if v < 1.5],
             "n_pairs_below_1.5": int(sum(v < 1.5 for v in base_pairs.values())),
             "lowest_pair": f"{lowest[0]}/{lowest[1]}", "lowest_median_E": base_pairs[lowest],
             "test": {"n_images": int(len(e_img)), "wilcoxon_p_one_sided": float(w.pvalue),
                      "rank_biserial": rank_biserial(e_img - 1.5)},
             "confirmed": bool(min(base_pairs.values()) < 1.5)}

# ---------------- H2 ----------------
h2 = {}
for m in MODELS:
    taus, detail = [], []
    for s in SEEDS:
        d = R["base", m, s]
        c = d[d.correct]
        road = [c[f"{meth}_road"].mean() for meth in METHODS]
        medE = [c[f"{meth}_E"].median() for meth in METHODS]
        t = stats.kendalltau(road, medE).statistic
        taus.append(float(t))
        detail.append({"seed": s, "road": dict(zip(METHODS, map(float, road))),
                       "medE": dict(zip(METHODS, map(float, medE))), "tau": float(t)})
    h2[m] = {"mean_tau": float(np.mean(taus)), "taus": taus, "detail": detail,
             "road_mean_over_seeds": {meth: float(np.mean([x["road"][meth] for x in detail])) for meth in METHODS},
             "road_sd_over_seeds": {meth: float(np.std([x["road"][meth] for x in detail], ddof=1)) for meth in METHODS}}
ok = [h2[m]["mean_tau"] < 0.5 for m in MODELS]
out["H2"] = {"rule": "mean Kendall tau over 5 seeds < 0.5, for both models", "per_model": h2,
             "verdict": "confirmed" if all(ok) else ("partially confirmed" if any(ok) else "not confirmed")}

# ROAD curves for figure
curves = {}
for m in MODELS:
    for meth in METHODS:
        mo = [np.mean([R["base", m, s].loc[R["base", m, s].correct, f"{meth}_morf{l}"].mean() for s in SEEDS]) for l in LEVELS]
        le = [np.mean([R["base", m, s].loc[R["base", m, s].correct, f"{meth}_lerf{l}"].mean() for s in SEEDS]) for l in LEVELS]
        curves[f"{m}/{meth}"] = {"morf": list(map(float, mo)), "lerf": list(map(float, le))}
out["road_curves"] = curves

# ---------------- H3 ----------------
h3 = {}
for m in MODELS:
    def methmean(cond, idx=None):
        C = correct(cond, m)
        return np.mean([seedmean_median(arr(cond, m, f"{meth}_E"), C, idx) for meth in METHODS])

    dE = methmean("paste") - methmean("base")
    dE_ci = boot(lambda i: methmean("paste", i) - methmean("base", i))
    dacc = 100 * (acc[f"paste/{m}"]["test_mean"] - acc[f"base/{m}"]["test_mean"])
    eb = np.nanmean(np.stack([per_image_seedmean("base", m, f"{meth}_E") for meth in METHODS]), 0)
    ep = np.nanmean(np.stack([per_image_seedmean("paste", m, f"{meth}_E") for meth in METHODS]), 0)
    ok_ = ~np.isnan(eb) & ~np.isnan(ep)
    w = stats.wilcoxon(ep[ok_], eb[ok_])
    pvals[f"H3/{m}"] = float(w.pvalue)
    # seed-level (n=5), as in the proposal
    seed_dE = [np.mean([np.nanmedian(R["paste", m, s].loc[R["paste", m, s].correct, f"{meth}_E"]) for meth in METHODS])
               - np.mean([np.nanmedian(R["base", m, s].loc[R["base", m, s].correct, f"{meth}_E"]) for meth in METHODS]) for s in SEEDS]
    seed_dacc = [100 * (R["paste", m, s].correct.mean() - R["base", m, s].correct.mean()) for s in SEEDS]
    per_method = {meth: Etab[f"paste/{m}/{meth}"]["median_E"] - Etab[f"base/{m}/{meth}"]["median_E"] for meth in METHODS}
    per_method_n = {meth: Etab[f"paste/{m}/{meth}"]["median_Enorm"] - Etab[f"base/{m}/{meth}"]["median_Enorm"] for meth in METHODS}
    h3[m] = {"delta_E": float(dE), "delta_E_ci": dE_ci, "delta_acc_points": float(dacc),
             "delta_E_per_method": per_method, "delta_Enorm_per_method": per_method_n,
             "image_level_wilcoxon_p": float(w.pvalue), "rank_biserial": rank_biserial(ep[ok_] - eb[ok_]),
             "seed_delta_E": list(map(float, seed_dE)), "seed_delta_acc": seed_dacc,
             "seed_wilcoxon_p_E": float(stats.wilcoxon(seed_dE).pvalue),
             "seed_wilcoxon_p_acc": float(stats.wilcoxon(seed_dacc).pvalue),
             "meets": bool(dE >= 0.3 and dacc >= -2.0)}
ok = [h3[m]["meets"] for m in MODELS]
out["H3"] = {"rule": "delta E >= 0.3 and delta acc >= -2 points, both models", "per_model": h3,
             "verdict": "confirmed" if all(ok) else ("partially confirmed" if any(ok) else "not confirmed")}


# ---------------- H4 ----------------
def quart_gap(col, idx=None):
    gaps, q1c, q4c = [], [0, 0], [0, 0]
    for m in MODELS:
        for meth in METHODS:
            g = []
            for s in SEEDS:
                d = R["base", m, s]
                e = d[f"{meth}_{col}"].to_numpy()
                c = d.correct.to_numpy()
                if idx is not None:
                    e, c = e[idx], c[idx]
                ok_ = ~np.isnan(e)
                e, c = e[ok_], c[ok_]
                q = pd.qcut(stats.rankdata(e, method="ordinal"), 4, labels=False)
                g.append(100 * (c[q == 3].mean() - c[q == 0].mean()))
                q1c[0] += c[q == 0].sum(); q1c[1] += (~c[q == 0]).sum()
                q4c[0] += c[q == 3].sum(); q4c[1] += (~c[q == 3]).sum()
            gaps.append(np.mean(g))
    return float(np.mean(gaps)), gaps, q1c, q4c


h4 = {}
for col in ["E", "Enorm"]:
    gap, gaps, q1c, q4c = quart_gap(col)
    odds, p = stats.fisher_exact([q4c, q1c])
    h4[col] = {"gap_points": gap, "gap_ci": boot(lambda i: quart_gap(col, i)[0]) if col == "E" else None,
               "per_pair": dict(zip([f"{m}/{meth}" for m in MODELS for meth in METHODS], gaps)),
               "pooled_Q1_correct_wrong": list(map(int, q1c)), "pooled_Q4_correct_wrong": list(map(int, q4c)),
               "fisher_odds_ratio": float(odds), "fisher_p": float(p)}
h4["Enorm"]["gap_ci"] = boot(lambda i: quart_gap("Enorm", i)[0])
pvals["H4"] = h4["E"]["fisher_p"]
# exploratory: accuracy by leaf-area quartile alone
ga = []
for m in MODELS:
    for s in SEEDS:
        d = R["base", m, s]
        q = pd.qcut(stats.rankdata(d.a, method="ordinal"), 4, labels=False)
        ga.append([100 * d.correct[q == k].mean() for k in range(4)])
h4["accuracy_by_leaf_area_quartile_Q1toQ4"] = list(map(float, np.mean(ga, 0)))
# accuracy by E quartile (for the figure)
for col in ["E", "Enorm"]:
    fig = {}
    for m in MODELS:
        for meth in METHODS:
            rows = []
            for s in SEEDS:
                d = R["base", m, s]
                d = d[d[f"{meth}_{col}"].notna()]
                q = pd.qcut(stats.rankdata(d[f"{meth}_{col}"], method="ordinal"), 4, labels=False)
                c = d.correct.to_numpy()
                rows.append([100 * c[q == k].mean() for k in range(4)])
            fig[f"{m}/{meth}"] = {"mean": list(map(float, np.mean(rows, 0))), "sd": list(map(float, np.std(rows, 0, ddof=1)))}
    h4["acc_by_E_quartile" if col == "E" else "acc_by_Enorm_quartile"] = fig
out["H4"] = {"rule": "acc(top E quartile) - acc(bottom E quartile) >= 8 points (mean over 8 pairs)",
             **h4, "confirmed": bool(h4["E"]["gap_points"] >= 8)}

# ---------------- H5 ----------------
h5 = {}
for meth in METHODS:
    dm = Etab[f"base/{MODELS[0]}/{meth}"]["median_E"] - Etab[f"base/{MODELS[1]}/{meth}"]["median_E"]
    a_ = per_image_seedmean("base", MODELS[0], f"{meth}_E")
    b_ = per_image_seedmean("base", MODELS[1], f"{meth}_E")
    ok_ = ~np.isnan(a_) & ~np.isnan(b_)
    w = stats.wilcoxon(a_[ok_], b_[ok_])
    pvals[f"H5/{meth}"] = float(w.pvalue)
    h5[meth] = {"diff_mobilenet_minus_resnet": float(dm), "abs_diff": float(abs(dm)),
                "wilcoxon_p": float(w.pvalue), "rank_biserial": rank_biserial(a_[ok_] - b_[ok_]),
                "diff_Enorm": Etab[f"base/{MODELS[0]}/{meth}"]["median_Enorm"] - Etab[f"base/{MODELS[1]}/{meth}"]["median_Enorm"]}
mean_abs = float(np.mean([h5[m]["abs_diff"] for m in METHODS]))
out["H5"] = {"rule": "mean over methods of |median E(MobileNetV3-S) - median E(ResNet-18)| < 0.2",
             "per_method": h5, "mean_abs_diff": mean_abs, "confirmed": bool(mean_abs < 0.2)}

# ---------------- Holm ----------------
keys = sorted(pvals, key=pvals.get)
k = len(keys)
adj, running = {}, 0
for i, key in enumerate(keys):
    running = max(running, min(1.0, (k - i) * pvals[key]))
    adj[key] = running
out["holm"] = {key: {"p": pvals[key], "p_holm": adj[key]} for key in pvals}

json.dump(out, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# compact console summary
print("ACC", {k_: round(v["test_mean"], 4) for k_, v in acc.items()})
for kk, v in Etab.items():
    print(kk, round(v["median_E"], 3), [round(x, 3) for x in v["median_E_ci"]], "En", round(v["median_Enorm"], 3))
print("H1", out["H1"]["confirmed"], out["H1"]["n_pairs_below_1.5"], out["H1"]["lowest_pair"], round(out["H1"]["lowest_median_E"], 3))
print("H2", out["H2"]["verdict"], {m: round(h2[m]["mean_tau"], 3) for m in MODELS})
print("H3", out["H3"]["verdict"], {m: (round(h3[m]["delta_E"], 3), round(h3[m]["delta_acc_points"], 2)) for m in MODELS})
print("H4", out["H4"]["confirmed"], round(h4["E"]["gap_points"], 2), h4["E"]["gap_ci"], "Enorm", round(h4["Enorm"]["gap_points"], 2))
print("H5", out["H5"]["confirmed"], round(mean_abs, 3), {m: round(h5[m]["diff_mobilenet_minus_resnet"], 3) for m in METHODS})
print("HOLM", {k_: round(v["p_holm"], 4) for k_, v in out["holm"].items()})

# ================= EXPLORATORY (not preregistered) =================
expl = {}
a_img = R["base", MODELS[0], 0].a.to_numpy()
rho = {}
for m in MODELS:
    for meth in METHODS:
        e = per_image_seedmean("base", m, f"{meth}_E")
        en = per_image_seedmean("base", m, f"{meth}_Enorm")
        ok_ = ~np.isnan(e)
        ok2 = ~np.isnan(en)
        rho[f"{m}/{meth}"] = {"rho_E_area": float(stats.spearmanr(e[ok_], a_img[ok_]).statistic),
                              "rho_Enorm_area": float(stats.spearmanr(en[ok2], a_img[ok2]).statistic)}
expl["spearman_with_leaf_area"] = rho
# H4 gap within leaf-area halves (stratified), raw E
strat = []
half = a_img > np.median(a_img)
for m in MODELS:
    for meth in METHODS:
        g = []
        for s in SEEDS:
            d = R["base", m, s]
            for h in [False, True]:
                dd = d[(half == h) & d[f"{meth}_E"].notna().to_numpy()]
                q = pd.qcut(stats.rankdata(dd[f"{meth}_E"], method="ordinal"), 4, labels=False)
                c = dd.correct.to_numpy()
                g.append(100 * (c[q == 3].mean() - c[q == 0].mean()))
        strat.append(float(np.mean(g)))
expl["H4_gap_E_within_leaf_area_halves"] = {"mean": float(np.mean(strat)),
                                            "per_pair": dict(zip([f"{m}/{meth}" for m in MODELS for meth in METHODS], strat))}
# logistic regression per image-run: correct ~ z(Enorm) + z(a), pooled over seeds and pairs
from sklearn.linear_model import LogisticRegression
coefs = {}
for m in MODELS:
    for meth in METHODS:
        X, Y = [], []
        for s in SEEDS:
            d = R["base", m, s]
            d = d[d[f"{meth}_Enorm"].notna()]
            X.append(np.c_[d[f"{meth}_Enorm"], d.a]); Y.append(d.correct.to_numpy())
        X, Y = np.concatenate(X), np.concatenate(Y)
        X = (X - X.mean(0)) / X.std(0)
        lr = LogisticRegression().fit(X, Y)
        coefs[f"{m}/{meth}"] = {"beta_Enorm_std": float(lr.coef_[0, 0]), "beta_area_std": float(lr.coef_[0, 1])}
expl["logit_correct_on_Enorm_and_area"] = coefs
# consistency of leaf-paste effect: share of (seed, method) cells with positive delta median E
cons = {}
for m in MODELS:
    pos = 0
    for s in SEEDS:
        for meth in METHODS:
            b = R["base", m, s]; p = R["paste", m, s]
            pos += np.nanmedian(p.loc[p.correct, f"{meth}_E"]) > np.nanmedian(b.loc[b.correct, f"{meth}_E"])
    cons[m] = f"{pos}/20"
expl["paste_positive_cells"] = cons
out["exploratory"] = expl
json.dump(out, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("EXPL", json.dumps(expl, indent=1))
