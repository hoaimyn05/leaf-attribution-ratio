"""Tables and macros for the reviewer revision -> paper/generated/ (tab_data, tab_summary, numbers_review)."""
import json
import os

import numpy as np
import pandas as pd

from common import RES, ROOT

A = os.path.join(RES, "analysis")
OUT = os.path.join(ROOT, "paper", "generated")
RS = json.load(open(os.path.join(A, "review_stats.json")))
PE = json.load(open(os.path.join(A, "review_paste_ext.json")))["summary_mean_sd"]
XS = json.load(open(os.path.join(RES, "data_audit_ext", "summary.json")))
N = {}

# ---- dataset table: two side-by-side blocks ----
ct = pd.DataFrame(RS["class_table"]).sort_values("label", key=lambda s: s.str.lower()).reset_index(drop=True)
def nm(s):
    s = s.replace("Bell_pepper", "Bell pepper").replace("Soyabean", "Soybean").replace("grape", "Grape")
    s = s.replace(" Leaf", "").replace(" leaf", "").replace("Scab", "scab").replace("Powdery", "powdery")
    s = s.replace("Gray", "gray").replace("Early", "early").replace("Septoria spot", "Septoria")
    return s.replace("Corn gray spot", "Corn gray leaf spot").replace("Corn blight", "Corn leaf blight")
half = (len(ct) + 1) // 2
L = [r"\setlength{\tabcolsep}{1.9pt}", r"\begin{tabular}{@{}lrrrrr@{\hspace{5pt}}lrrrrr@{}}", r"\toprule",
     r"Class & Train & Val. & Test & C & FP & Class & Train & Val. & Test & C & FP \\", r"\midrule"]
cell = lambda r: f"{nm(r.label)} & {r.train} & {r.val} & {r.test} & {r.test_eligible_C} & {format(r.fieldplant, ',').replace(',', '{,}') if r.fieldplant else ''}"
for i in range(half):
    left = cell(ct.iloc[i])
    right = cell(ct.iloc[i + half]) if i + half < len(ct) else "& & & & &"
    L.append(f"{left} & {right} \\\\")
tot = ct[["train", "val", "test", "test_eligible_C", "fieldplant"]].sum()
L += [r"\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{}} & Total & {tot.train:,} & {tot.val} & {tot.test} & {tot.test_eligible_C} & {tot.fieldplant:,} \\\\".replace(",", "{,}"),
      r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_data.tex"), "w").write("\n".join(L))

# ---- summary of all verdicts ----
rows = [
    ("H1", "confirmed", "", r"Median \E{} below 1.5 is almost automatic for large boxes"),
    ("H2", "not confirmed", "", r"ROAD and \E{} order the methods alike, Grad-CAM first"),
    ("H3", "not confirmed", "", r"Leaf-paste training raises \E{} only slightly"),
    ("H4", "not confirmed", "", r"\E{} re-ranks by leaf size, \En{} links to accuracy"),
    ("H5", "confirmed", "", r"The method changes \E{} more than the network"),
    ("A1", "confirmed", "", r"The background alone carries class information"),
    ("A2", "not confirmed", "", r"Leaf-paste does not remove the background signal"),
    ("A3", "confirmed", "", r"\En{} ranks leaf-removal retention, \E{} barely does"),
    ("A4", "consistent", "", r"EfficientNet-B0 behaves like the other networks"),
    ("C1", "supported", "supported", r"\En{} adds to baselines for leaf-removal retention"),
    ("C2", "supported", "supported", r"Its gain for background-swap flips is small"),
    ("C3", "supported", "supported", r"\En{} ranks swap flips better than \E{}"),
    ("C4", "not supported", "not supported", r"\En{} ranks swap flips no better than leaf area"),
]
L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lll>{\raggedright\arraybackslash}p{6.9cm}@{}}", r"\toprule",
     r"Test & PlantDoc & FieldPlant & Practical reading \\", r"\midrule"]
for i, (k, v, x, t) in enumerate(rows):
    if k in ("A1", "C1"):
        L.append(r"\midrule")
    L.append(f"{k} & {v} & {x if x else '--'} & {t} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_summary.tex"), "w").write("\n".join(L))

# ---- macros ----
def ci(d, key="ci95_seeds_and_images"):
    return f"${d['estimate']:+.3f}$ [${d[key][0]:+.3f}$, ${d[key][1]:+.3f}$]"


for sp, k in [("test", "t"), ("ext", "x")]:
    o = RS[sp]
    for c, w in [("C1", "COne"), ("C2", "CTwo"), ("C3", "CThree"), ("C4", "CFour")]:
        N[f"rv{k}{w}Two"] = ci(o["contrasts"][c]["unweighted"])
        N[f"rv{k}{w}Cw"] = ci(o["contrasts"][c]["class_weighted"])
    ex = o["excluded_any_run_by_reason"]
    N[f"rv{k}ExA"] = str(ex["a_gt_0.98"])
    N[f"rv{k}ExRand"] = f"{ex['random_map_zero']:,}".replace(",", "{,}")
    N[f"rv{k}ExOcc"] = str(ex["occlusion_map_zero"])
    N[f"rv{k}ExRes"] = f"{o['excluded_by_architecture']['resnet18']:,}".replace(",", "{,}")
    N[f"rv{k}ExMob"] = str(o["excluded_by_architecture"]["mobilenet_v3_small"])
    N[f"rv{k}ExEff"] = str(o["excluded_by_architecture"]["efficientnet_b0"])
    N[f"rv{k}NCls"] = str(len(o["excluded_by_class"]))
    N[f"rv{k}ExMaxCls"] = str(max(o["excluded_by_class"].values()))
lr = RS["test"]["leaf_removal"]
for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res"), ("efficientnet_b0", "Eff")]:
    N[f"rvRet{k}"] = f"{100 * lr[m]['retention']:.0f}"
    N[f"rvPb{k}"] = f"{lr[m]['p_pred_before']:.2f}"
    N[f"rvPa{k}"] = f"{lr[m]['p_pred_after']:.2f}"
for c in ["base", "paste", "shapepaste", "cutmix"]:
    for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res")]:
        s = PE[f"{c}_{m}"]
        N[f"rvX{c.capitalize()}{k}"] = f"{100 * s['ext_acc'][0]:.1f}"
        N[f"rvXmr{c.capitalize()}{k}"] = f"{100 * s['ext_macro_recall_mapped6'][0]:.1f}"
for c in ["base", "paste"]:
    s = PE[f"{c}_efficientnet_b0"]
    N[f"rvX{c.capitalize()}Eff"] = f"{100 * s['ext_acc'][0]:.1f}"
d = [abs(PE[f"paste_{m}"]["ext_acc"][0] - PE[f"base_{m}"]["ext_acc"][0]) for m in ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]]
N["rvXPasteMaxDiff"] = f"{100 * max(d):.1f}"
N["xsMulti"] = str(XS["multi_label"])
N["xsUnmapped"] = f"{XS['unmapped']:,}".replace(",", "{,}")
N["xsDupPD"] = str(XS["dup_of_plantdoc"])
N["xsDupWithin"] = str(XS["dup_within_dropped"])
N["xsMapped"] = f"{XS['mapped_images']:,}".replace(",", "{,}")
with open(os.path.join(OUT, "numbers_review.tex"), "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(os.path.join(OUT, "numbers_review.tex")).read())
print(open(os.path.join(OUT, "tab_data.tex")).read())
