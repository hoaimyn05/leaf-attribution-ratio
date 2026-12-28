"""Analyses requested by the TAIMMA 2027 reviewers (exploratory, post-lock, no model run).
1. Exclusions under the locked protocol C rule by reason, architecture, attribution method and class.
2. C1 to C4 with a two-level bootstrap (seeds resampled within each architecture, and images),
   and with class-weighted AUROC (each class gets equal total weight).
3. Leaf removal: retention of the original prediction, confidence before and after, per architecture.
4. Per-class split counts and protocol C eligibility (dataset table).
Frozen validation fits and signs from protocolC_val_fit.json. Writes results/analysis/review_stats.json."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from common import METHODS, RES, SEEDS

M3 = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
RNG = np.random.default_rng(20261228)
SINGLE = [f"{m}_Enorm" for m in METHODS] + [f"{m}_E" for m in METHODS] + [f"{m}_m" for m in METHODS] + \
         ["a", "margin", "p_pred", "center_Enorm", "rand_Enorm"]
TARGETS = {"LRR": lambda d: d.lrr.astype(bool).to_numpy(), "SWAP": lambda d: (d.diff_flip >= 0.5).to_numpy()}
CONTR = {"C1": ("LRR", "base+En", "base"), "C2": ("SWAP", "base+En", "base"),
         "C3": ("SWAP", "gradcam_Enorm", "gradcam_E"), "C4": ("SWAP", "gradcam_Enorm", "a"),
         "C3_LRR": ("LRR", "gradcam_Enorm", "gradcam_E"), "C4_LRR": ("LRR", "gradcam_Enorm", "a")}
fit = json.load(open(os.path.join(RES, "analysis", "protocolC_val_fit.json")))
idx_pd = pd.read_csv(os.path.join(RES, "data_audit", "index.csv"))
labels = {"test": idx_pd.label.to_numpy(),
          "ext": pd.read_csv(os.path.join(RES, "data_audit_ext", "index.csv")).label.to_numpy()}


def load(split):
    R = {}
    for m in M3:
        for s in SEEDS:
            d = pd.read_csv(os.path.join(RES, "runs", f"base_{m}_s{s}", f"probe_{split}.csv"))
            d["a2"] = d.a ** 2
            d["elig"] = (d.a <= 0.98) & d[SINGLE].notna().all(1) & d.diff_flip.notna()
            R[m, s] = d
    return R


def auc(y, sc, w=None):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    if w is not None:
        return roc_auc_score(y, sc, sample_weight=w)
    n1, n0 = y.sum(), (~y).sum()
    r = stats.rankdata(sc)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def combo(d, t, m, name):
    f = fit["models"][f"{t}/{m}/{name}"]
    X = (d[f["cols"]].to_numpy() - np.array(f["mean"])) / np.array(f["scale"])
    return X @ np.array(f["coef"]) + f["intercept"]


out = {"note": "exploratory, post-lock; no model run"}
for split in ["test", "ext"]:
    R = load(split)
    lab = labels[split][R[M3[0], 0].idx.to_numpy()]
    assert all((R[k].idx.to_numpy() == R[M3[0], 0].idx.to_numpy()).all() for k in R)
    ELIG = np.logical_and.reduce([R[k].elig.to_numpy() for k in R])
    E_ix = np.flatnonzero(ELIG)
    o = {"n_images": int(len(lab)), "n_eligible": int(ELIG.sum())}
    # ---- 1. exclusions ----
    any_ = lambda f: np.logical_or.reduce([f(R[k]).to_numpy() for k in R])
    reasons = {"a_gt_0.98": lambda d: d.a > 0.98,
               "random_map_zero": lambda d: d.rand_Enorm.isna() & (d.a <= 0.98),
               "swap_undefined": lambda d: d.diff_flip.isna()}
    for m in METHODS:
        reasons[f"{m}_map_zero"] = (lambda mm: lambda d: d[f"{mm}_E"].isna())(m)
    o["excluded_any_run_by_reason"] = {r: int(any_(f).sum()) for r, f in reasons.items()}
    o["excluded_by_architecture"] = {m: int((~np.logical_and.reduce([R[m, s].elig.to_numpy() for s in SEEDS])).sum()) for m in M3}
    o["random_map_zero_by_architecture"] = {
        m: int(np.logical_or.reduce([(R[m, s].rand_Enorm.isna() & (R[m, s].a <= 0.98)).to_numpy() for s in SEEDS]).sum()) for m in M3}
    o["excluded_by_class"] = pd.Series(lab[~ELIG]).value_counts().to_dict()
    o["eligible_by_class"] = pd.Series(lab[ELIG]).value_counts().to_dict()
    # ---- 2. contrasts: two-level bootstrap and class-weighted AUROC ----
    S = {}
    for t in TARGETS:
        for k, d in R.items():
            for sc in ["gradcam_Enorm", "gradcam_E", "a"]:
                S[t, sc, k] = fit["sign"][f"{t}/{sc}"] * d[sc].to_numpy()
            for name in ["base", "base+En"]:
                S[t, name, k] = combo(d, t, k[0], name)
    cls_n = pd.Series(lab[E_ix]).value_counts()
    W = np.zeros(len(lab))
    W[E_ix] = 1.0 / cls_n[lab[E_ix]].to_numpy()

    def mm(t, sc, ix, runs, w=False):
        return float(np.nanmean([auc(TARGETS[t](R[k])[ix], S[t, sc, k][ix], W[ix] if w else None) for k in runs]))

    runs0 = list(R)
    o["contrasts"] = {}
    for c, (t, s1, s0) in CONTR.items():
        r = {}
        for w, lab_w, B in [(False, "unweighted", 2000), (True, "class_weighted", 500)]:
            est = mm(t, s1, E_ix, runs0, w) - mm(t, s0, E_ix, runs0, w)
            bi, b2 = [], []
            for _ in range(B):
                ix = RNG.choice(E_ix, len(E_ix))
                runs = [(m, s) for m in M3 for s in RNG.choice(SEEDS, len(SEEDS))]
                b2.append(mm(t, s1, ix, runs, w) - mm(t, s0, ix, runs, w))
                if not w:
                    bi.append(mm(t, s1, ix, runs0) - mm(t, s0, ix, runs0))
            r[lab_w] = {"estimate": est, "ci95_seeds_and_images": [float(np.nanpercentile(b2, 2.5)), float(np.nanpercentile(b2, 97.5))]}
            if not w:
                r[lab_w]["ci95_images_only"] = [float(np.nanpercentile(bi, 2.5)), float(np.nanpercentile(bi, 97.5))]
        o["contrasts"][c] = r
    # ---- 3. leaf removal: retention and confidence ----
    o["leaf_removal"] = {}
    for m in M3:
        d = pd.concat([R[m, s] for s in SEEDS])
        o["leaf_removal"][m] = {"retention": float(d.lrr.mean()), "p_pred_before": float(d.p_pred.mean()),
                                "p_pred_after": float(d.p_leafrm_c.mean()),
                                "retention_given_correct": float(d[d.correct].lrr.mean())}
    out[split] = o
# ---- 4. dataset table ----
tab = idx_pd[idx_pd.role.isin(["train", "val", "test"])].groupby(["label", "role"]).size().unstack(fill_value=0)
tab["test_eligible_C"] = pd.Series(out["test"]["eligible_by_class"]).reindex(tab.index).fillna(0).astype(int)
ext = pd.read_csv(os.path.join(RES, "data_audit_ext", "index.csv"))
tab["fieldplant"] = ext.groupby("label").size().reindex(tab.index).fillna(0).astype(int)
out["class_table"] = tab.reset_index().to_dict(orient="records")
out["ext_mapped_labels_missing_in_plantdoc"] = sorted(set(ext.label) - set(tab.index))
json.dump(out, open(os.path.join(RES, "analysis", "review_stats.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "class_table"}, indent=1))
print(tab)
