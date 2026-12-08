"""LaTeX tables and number macros from results.json -> paper/generated/."""
import json
import os

from common import METHODS, MODELS, RES, ROOT

R = json.load(open(os.path.join(RES, "analysis", "results.json")))
A = json.load(open(os.path.join(RES, "data_audit", "audit.json")))
S = json.load(open(os.path.join(RES, "data_audit", "split_summary.json")))
OUT = os.path.join(ROOT, "paper", "generated")
os.makedirs(OUT, exist_ok=True)
ML = {"mobilenet_v3_small": "MobileNetV3-S", "resnet18": "ResNet-18"}
SH = {"gradcam": "GC", "gradcampp": "GC++", "ig": "IG", "occlusion": "Occ."}
MT = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "ig": "IG", "occlusion": "Occlusion"}


def f2(x):
    return f"{x:.2f}"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---- Table: accuracy ----
L = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Model & Training & Test acc. (\%) & SD & Val. acc. (\%) & Best epoch \\", r"\midrule"]
for m in MODELS:
    for cond, cl in [("base", "baseline"), ("paste", "leaf-paste")]:
        a = R["accuracy"][f"{cond}/{m}"]
        L.append(f"{ML[m]} & {cl} & {100 * a['test_mean']:.1f} & {100 * a['test_sd']:.1f} & "
                 f"{100 * a['val_mean']:.1f} & {min(a['best_epochs'])}--{max(a['best_epochs'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_acc.tex"), "w").write("\n".join(L))

# ---- Table: E per method (baseline + paste) ----
L = [r"\begin{tabular}{llcccccc}", r"\toprule",
     r" & & \multicolumn{3}{c}{Baseline} & \multicolumn{3}{c}{Leaf-paste} \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Model & Method & med.\ $E$ & 95\% CI & med.\ $E_\mathrm{norm}$ & med.\ $E$ & 95\% CI & med.\ $E_\mathrm{norm}$ \\",
     r"\midrule"]
for m in MODELS:
    for i, meth in enumerate(METHODS):
        b = R["E_table"][f"base/{m}/{meth}"]
        p = R["E_table"][f"paste/{m}/{meth}"]
        L.append(f"{ML[m] if i == 0 else ''} & {MT[meth]} & {f2(b['median_E'])} & "
                 f"[{f2(b['median_E_ci'][0])}, {f2(b['median_E_ci'][1])}] & {f2(b['median_Enorm'])} & "
                 f"{f2(p['median_E'])} & [{f2(p['median_E_ci'][0])}, {f2(p['median_E_ci'][1])}] & {f2(p['median_Enorm'])} \\\\")
    if m != MODELS[-1]:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_E.tex"), "w").write("\n".join(L))

# ---- Table: ROAD and ranks (H2) ----
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{2}{c}{MobileNetV3-S} & \multicolumn{2}{c}{ResNet-18} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"Method & ROAD & med.\ $E$ & ROAD & med.\ $E$ \\", r"\midrule"]
L[0] = r"\begin{tabular}{lcccc}"
for meth in METHODS:
    row = [MT[meth]]
    for m in MODELS:
        h = R["H2"]["per_model"][m]
        row.append(f"{h['road_mean_over_seeds'][meth]:.3f} $\\pm$ {h['road_sd_over_seeds'][meth]:.3f}")
        row.append(f2(R["E_table"][f"base/{m}/{meth}"]["median_E"]))
    L.append(" & ".join(row) + r" \\")
L.append(r"\midrule")
L.append("Kendall $\\tau$ per seed & \\multicolumn{2}{c}{" +
         ", ".join(f"{t:.2f}" for t in R["H2"]["per_model"][MODELS[0]]["taus"]) + "} & \\multicolumn{2}{c}{" +
         ", ".join(f"{t:.2f}" for t in R["H2"]["per_model"][MODELS[1]]["taus"]) + r"} \\")
L.append("Mean $\\tau$ & \\multicolumn{2}{c}{" + f2(R["H2"]["per_model"][MODELS[0]]["mean_tau"]) +
         "} & \\multicolumn{2}{c}{" + f2(R["H2"]["per_model"][MODELS[1]]["mean_tau"]) + r"} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_road.tex"), "w").write("\n".join(L))

# ---- Table: E, E_norm and ROAD in one table (baseline + paste) ----
L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llcccccc}", r"\toprule",
     r" & & \multicolumn{4}{c}{Baseline} & \multicolumn{2}{c}{Leaf-paste} \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
     r"Model & Method & med.\ $E$ & 95\% CI & med.\ $E_\mathrm{norm}$ & ROAD & med.\ $E$ & med.\ $E_\mathrm{norm}$ \\",
     r"\midrule"]
for m in MODELS:
    h = R["H2"]["per_model"][m]
    for i, meth in enumerate(METHODS):
        b = R["E_table"][f"base/{m}/{meth}"]
        p = R["E_table"][f"paste/{m}/{meth}"]
        L.append(f"{ML[m] if i == 0 else ''} & {MT[meth]} & {f2(b['median_E'])} & "
                 f"[{f2(b['median_E_ci'][0])}, {f2(b['median_E_ci'][1])}] & {f2(b['median_Enorm'])} & "
                 f"{h['road_mean_over_seeds'][meth]:.3f} $\\pm$ {h['road_sd_over_seeds'][meth]:.3f} & "
                 f"{f2(p['median_E'])} & {f2(p['median_Enorm'])} \\\\")
    if m != MODELS[-1]:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_E_road.tex"), "w").write("\n".join(L))

# ---- Table: hypothesis verdicts ----
h1, h2, h3, h4, h5 = R["H1"], R["H2"], R["H3"], R["H4"], R["H5"]
hol = R["holm"]


def gap_words(g, ci):
    """Top-minus-bottom quartile gap, written with direction words (no minus sign)."""
    lead = "top" if g >= 0 else "bottom"
    sgn = 1 if g >= 0 else -1
    lo, hi = sorted((sgn * ci[0], sgn * ci[1]))

    def side(v):
        return f"{abs(v):.1f} {'ahead' if v >= 0 else 'behind'}"
    return f"{lead} quartile ahead by {abs(g):.1f} pts (95\\% CI from {side(lo)} to {side(hi)})"


def yn(b):
    return "confirmed" if b else "not confirmed"


rows = [
    ("H1", "median $E<1.5$ for $\\geq$1 pair",
     f"{h1['n_pairs_below_1.5']}/8 pairs, lowest {f2(h1['lowest_median_E'])}",
     pv(hol['H1']['p_holm']), yn(h1["confirmed"])),
    ("H2", "mean $\\tau<0.5$ (both models)",
     f"$\\tau$ = {f2(h2['per_model'][MODELS[0]]['mean_tau'])} / {f2(h2['per_model'][MODELS[1]]['mean_tau'])}",
     "--", h2["verdict"]),
    ("H3", "$\\Delta E\\geq0.3$ and an accuracy drop of at most 2 pts, both models",
     " \\newline ".join(f"{ML[m]}: $\\Delta E$ {h3['per_model'][m]['delta_E']:+.2f}, $\\Delta$acc {h3['per_model'][m]['delta_acc_points']:+.1f}" for m in MODELS),
     " \\newline ".join(pv(hol[f'H3/{m}']['p_holm']) for m in MODELS), h3["verdict"]),
    ("H4", "top $E$ quartile more accurate than the bottom one by $\\geq$ 8 pts",
     gap_words(h4['E']['gap_points'], h4['E']['gap_ci']),
     pv(hol['H4']['p_holm']), yn(h4["confirmed"])),
    ("H5", "mean over methods of $|\\Delta E|<0.2$",
     f"{f2(h5['mean_abs_diff'])} (per method: " + ", ".join(f"{abs(h5['per_method'][m]['diff_mobilenet_minus_resnet']):.2f}" for m in METHODS) + ")",
     " \\newline ".join(f"{SH[m]} {pv(hol[f'H5/{m}']['p_holm'])}" for m in METHODS), yn(h5["confirmed"])),
]
L = [r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{l>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{1.9cm}}", r"\toprule",
     r"Hyp. & Preregistered rule & Observed & $p_\mathrm{Holm}$ & Verdict \\", r"\midrule"]
for r in rows:
    L.append(" & ".join(r) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_verdicts.tex"), "w").write("\n".join(L))

# ---- number macros ----
N = {}
N["nTrainFiles"] = A["TRAIN_image_files"]
N["nTestFiles"] = A["TEST_image_files"]
N["nAllFiles"] = A["TRAIN_image_files"] + A["TEST_image_files"]
N["nBoxClasses"] = A["box_classes_all"]
N["nBoxes"] = A["boxes_total"]
N["nUsable"] = A["usable_images"]
N["nClasses"] = A["classes_train"]
N["nMulti"] = A["problems"]["multi_label_image"]
N["nNoBox"] = A["problems"]["no_valid_box"]
N["nNoXml"] = A["problems"]["image_without_xml"]
N["nSizeMismatch"] = A["problems"]["xml_size_mismatch"] + A["problems"]["xml_size_zero"]
N["nTrain"] = S["roles"]["train"]
N["nVal"] = S["roles"]["val"]
N["nTest"] = S["roles"]["test"]
N["nDup"] = S["test_dup_of_train"]
N["leafAreaMedian"] = f"{R['leaf_area']['median']:.2f}"
N["ceilMedian"] = f"{R['leaf_area']['E_ceiling_median']:.2f}"
N["ceilShare"] = f"{100 * R['leaf_area']['share_ceiling_below_1.5']:.0f}"
N["hOneLowest"] = f2(h1["lowest_median_E"])
N["hFourGap"] = f"{h4['E']['gap_points']:.1f}"
N["hFourGapNorm"] = f"{h4['Enorm']['gap_points']:.1f}"
N["hFiveMean"] = f2(h5["mean_abs_diff"])
la = R["H4"]["accuracy_by_leaf_area_quartile_Q1toQ4"]
N["leafQOne"] = f"{la[0]:.1f}"
N["leafQFour"] = f"{la[3]:.1f}"
for m, key in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res")]:
    N[f"acc{key}"] = f"{100 * R['accuracy'][f'base/{m}']['test_mean']:.1f}"
    N[f"accSd{key}"] = f"{100 * R['accuracy'][f'base/{m}']['test_sd']:.1f}"
    N[f"accPaste{key}"] = f"{100 * R['accuracy'][f'paste/{m}']['test_mean']:.1f}"
    N[f"dE{key}"] = f"{h3['per_model'][m]['delta_E']:+.2f}"
    N[f"dAcc{key}"] = f"{h3['per_model'][m]['delta_acc_points']:+.1f}"
    N[f"tau{key}"] = f2(h2["per_model"][m]["mean_tau"])
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(os.path.join(OUT, "numbers.tex")).read())
