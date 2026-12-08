"""LaTeX table + macros for the addendum (A1-A4) -> paper/generated/."""
import json
import os

from common import METHODS, RES, ROOT

R = json.load(open(os.path.join(RES, "analysis", "addendum.json")))
OUT = os.path.join(ROOT, "paper", "generated")
ML = {"mobilenet_v3_small": "MobileNetV3-S", "resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
M2 = ["mobilenet_v3_small", "resnet18"]

# Table: accuracy when trained/tested on ablated images + test-time ablation of base / paste models
L = [r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{lcccccccc}", r"\toprule",
     r" & \multicolumn{4}{c}{Trained and tested on} & \multicolumn{4}{c}{Full-image model, tested on} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     r" & & & & & \multicolumn{2}{c}{leaf removed} & \multicolumn{2}{c}{background removed} \\",
     r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
     r"Model & full & leaf only & bg.\ only & geometry & base & paste & base & paste \\", r"\midrule"]
for m in ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]:
    a2 = R["A2"]["per_model"][m]
    if m in M2:
        a = R["A1"]["per_model"][m]["acc"]
        first = f"{a['full']:.1f} & {a['bgrm']:.1f} & {a['leafrm']:.1f} & {a['geom']:.1f}"
    else:
        full = 100 * sum(R["A4"]["acc"]["base"]) / 5
        first = f"{full:.1f} & -- & -- & --"
    L.append(f"{ML[m]} & {first} & {a2['leafrm']['base_mean']:.1f} & {a2['leafrm']['paste_mean']:.1f} & "
             f"{a2['bgrm']['base_mean']:.1f} & {a2['bgrm']['paste_mean']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_shortcut.tex"), "w").write("\n".join(L))

# Table: AUROC for detecting background-dependent predictions
MT = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "ig": "IG", "occlusion": "Occlusion"}
L = [r"\begin{tabular}{lcccc}", r"\toprule",
     r" & \multicolumn{2}{c}{MobileNetV3-S} & \multicolumn{2}{c}{ResNet-18} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"Method & $-\En$ & $-\E$ & $-\En$ & $-\E$ \\", r"\midrule"]
for meth in METHODS:
    row = [MT[meth]]
    for m in M2:
        p = R["A3"]["per_pair"][f"{m}/{meth}"]
        row += [f"{p['auc_Enorm']:.2f}", f"{p['auc_E']:.2f}"]
    L.append(" & ".join(row) + r" \\")
a3 = R["A3"]
row = ["Mean"]
for m in M2:
    pp = [R["A3"]["per_pair"][f"{m}/{meth}"] for meth in METHODS]
    row += [f"{sum(p['auc_Enorm'] for p in pp) / 4:.2f}", f"{sum(p['auc_E'] for p in pp) / 4:.2f}"]
L += [r"\midrule", " & ".join(row) + r" \\", r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_auroc.tex"), "w").write("\n".join(L))

# macros
a4 = R["A4"]
N = {}
for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res")]:
    a = R["A1"]["per_model"][m]
    N[f"bgOnly{k}"] = f"{a['acc']['leafrm']:.1f}"
    N[f"geom{k}"] = f"{a['acc']['geom']:.1f}"
    N[f"leafOnly{k}"] = f"{a['acc']['bgrm']:.1f}"
    N[f"aOneDiff{k}"] = f"{a['leafrm_minus_geom']:.1f}"
    N[f"aOneLo{k}"] = f"{a['leafrm_minus_geom_ci'][0]:.1f}"
    N[f"bgDep{k}"] = f"{100 * R['A3']['bg_dependent_rate'][m]:.0f}"
a2 = R["A2"]["per_model"]
for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res"), ("efficientnet_b0", "Eff")]:
    if m not in a2:
        continue
    N[f"aTwoLeafBase{k}"] = f"{a2[m]['leafrm']['base_mean']:.1f}"
    N[f"aTwoLeafPaste{k}"] = f"{a2[m]['leafrm']['paste_mean']:.1f}"
    N[f"aTwoNLower{k}"] = f"{a2[m]['leafrm']['n_seed_pairs_paste_lower']}"
    N[f"aTwoBgBase{k}"] = f"{a2[m]['bgrm']['base_mean']:.1f}"
    N[f"aTwoBgPaste{k}"] = f"{a2[m]['bgrm']['paste_mean']:.1f}"
up = sum(p > b for m in a2 for b, p in zip(a2[m]["bgrm"]["base"], a2[m]["bgrm"]["paste"]))
n = sum(len(a2[m]["bgrm"]["base"]) for m in a2)
N["aTwoBgUp"], N["aTwoBgN"] = str(up), str(n)
from scipy.stats import binomtest
N["aTwoBgSignP"] = f"{binomtest(up, n, 0.5).pvalue:.3f}"
N["aucEn"] = f"{a3['mean_auc_Enorm']:.2f}"
N["aucE"] = f"{a3['mean_auc_E']:.2f}"
N["aucEnCI"] = f"{a3['mean_auc_Enorm_ci'][0]:.2f} to {a3['mean_auc_Enorm_ci'][1]:.2f}"
N["aucECI"] = f"{a3['mean_auc_E_ci'][0]:.2f} to {a3['mean_auc_E_ci'][1]:.2f}"
N["aucGCMob"] = f"{a3['per_pair']['mobilenet_v3_small/gradcam']['auc_Enorm']:.2f}"
N["aucGCRes"] = f"{a3['per_pair']['resnet18/gradcam']['auc_Enorm']:.2f}"
N["effAcc"] = f"{100 * sum(a4['acc']['base']) / 5:.1f}"
N["effAccPaste"] = f"{100 * sum(a4['acc']['paste']) / 5:.1f}"
N["effTau"] = f"{a4['mean_tau']:.2f}"
N["effdE"] = f"{a4['delta_E_methmean']:+.2f}"
N["effdAcc"] = f"{a4['delta_acc_points']:+.1f}"
for meth, k in [("gradcam", "GC"), ("gradcampp", "GCpp"), ("ig", "IG"), ("occlusion", "Occ")]:
    N[f"effE{k}"] = f"{a4['median_E_base'][meth]:.2f}"
    N[f"effEn{k}"] = f"{a4['median_Enorm_base'][meth]:.2f}"
N["effBgDep"] = f"{100 * a4['bg_dependent_rate']:.0f}"
N["effAucEn"] = f"{a4['mean_auc_Enorm']:.2f}"
N["effAucE"] = f"{a4['mean_auc_E']:.2f}"
N["effAucEnGC"] = f"{a4['auc_Enorm']['gradcam']:.2f}"
N["effAucEGC"] = f"{a4['auc_E']['gradcam']:.2f}"
N["effDiffMob"] =f"{a4['abs_diff_vs']['mobilenet_v3_small']:.2f}"
N["effDiffRes"] = f"{a4['abs_diff_vs']['resnet18']:.2f}"
with open(os.path.join(OUT, "numbers_addendum.tex"), "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(os.path.join(OUT, "numbers_addendum.tex")).read())
