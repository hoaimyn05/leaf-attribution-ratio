"""LaTeX tables + macros for protocol C (P07/P08/P11/P12) -> paper/generated/."""
import json
import os

from common import RES, ROOT

A = os.path.join(RES, "analysis")
OUT = os.path.join(ROOT, "paper", "generated")
C = json.load(open(os.path.join(A, "protocolC_test.json")))
P11 = json.load(open(os.path.join(A, "protocolC_P11.json")))
P12 = json.load(open(os.path.join(A, "protocolC_P12.json")))
RV = json.load(open(os.path.join(A, "revision_stats.json")))
N = {}

# ---- Table: scores for LRR and SWAP ----
rows = [("a", "Leaf area $a$ only"), ("margin", "Logit margin"), ("center_Enorm", "Centre prior, \\En"),
        ("rand_Enorm", "Random-network Grad-CAM, \\En"), ("gradcam_E", "Grad-CAM, \\E"), ("gradcam_Enorm", "Grad-CAM, \\En"),
        ("base","Baseline model$^\\dagger$"), ("base+En", "Baseline + Grad-CAM \\En")]
L = [r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lcccc}", r"\toprule",
     r" & \multicolumn{2}{c}{LRR} & \multicolumn{2}{c}{SWAP} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"Score & AUROC & AUPRC & AUROC & AUPRC \\", r"\midrule"]
for k, lab in rows:
    if k == "base":
        L.append(r"\midrule")
    L.append(f"{lab} & {C['LRR']['auroc'][k]:.2f} & {C['LRR']['auprc'][k]:.2f} & {C['SWAP']['auroc'][k]:.2f} & {C['SWAP']['auprc'][k]:.2f} \\\\")
L += [r"\midrule", f"Prevalence & \\multicolumn{{2}}{{c}}{{{C['LRR']['prevalence']:.2f}}} & \\multicolumn{{2}}{{c}}{{{C['SWAP']['prevalence']:.2f}}} \\\\",
      r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_protC.tex"), "w").write("\n".join(L))

# ---- Table: P11 ----
lab = {"base": "Baseline", "paste": "Leaf-paste", "shapepaste": "Shape-matched paste", "cutmix": "CutMix"}
L = [r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lccccc}", r"\toprule",
     r"Training & Acc. & Macro-F1 & Leaf-only acc. & LRR & SWAP flips \\", r"\midrule"]
for c in ["base", "paste", "shapepaste", "cutmix"]:
    m = P11["means"][c]
    L.append(f"{lab[c]} & {m['acc']:.1f} & {m['macro_f1']:.1f} & {m['leaf_only_acc']:.1f} & {m['lrr_rate']:.1f} & {m['swap_flip']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_p11.tex"), "w").write("\n".join(L))

# ---- macros ----
def ci(d):
    return f"${d['estimate']:+.3f}$ [${d['ci95'][0]:+.3f}$, ${d['ci95'][1]:+.3f}$]"

for t, k in [("LRR", "L"), ("SWAP", "S")]:
    cc = C[t]["contrasts"]
    N[f"c{k}BaseEn"] = ci(cc["base+En_minus_base/auroc"])
    N[f"c{k}EnE"] = ci(cc["Enorm_minus_E_GC/auroc"])
    N[f"c{k}EnA"] = ci(cc["Enorm_GC_minus_area/auroc"])
    N[f"c{k}EnCenter"] = ci(cc["Enorm_GC_minus_center/auroc"])
    N[f"c{k}EnMargin"] = ci(cc["Enorm_GC_minus_margin/auroc"])
    N[f"c{k}EnRand"] = ci(cc["Enorm_GC_minus_rand/auroc"])
    N[f"c{k}BaseEnPR"] = ci(cc["base+En_minus_base/auprc"])
    N[f"c{k}Prev"] = f"{100 * C[t]['prevalence']:.0f}"
    N[f"c{k}AucEn"] = f"{C[t]['auroc']['gradcam_Enorm']:.2f}"
    N[f"c{k}AucA"] = f"{C[t]['auroc']['a']:.2f}"
    for j in (1, 2, 3):
        s = C[t]["area_strata"][f"T{j}"]
        N[f"c{k}T{'ABC'[j - 1]}En"] = f"{s['gradcam_Enorm']:.2f}"
        N[f"c{k}T{'ABC'[j - 1]}E"] = f"{s['gradcam_E']:.2f}"
N["cElig"] = str(C["n_eligible"])
CS = json.load(open(os.path.join(A, "protocolC_test_sens.json")))   # post-lock sensitivity (exploratory)
N["cSensN"] = str(CS["n_eligible"])
for t, k in [("LRR", "L"), ("SWAP", "S")]:
    for c, kk in [("base+En_minus_base", "BaseEn"), ("Enorm_minus_E_GC", "EnE"), ("Enorm_GC_minus_area", "EnA")]:
        N[f"cSens{k}{kk}"] = ci(CS[t]["contrasts"][f"{c}/auroc"])
D = C["P08_descriptive"]
for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res"), ("efficientnet_b0", "Eff")]:
    N[f"swDiff{k}"] = f"{100 * D[m]['diff_flip']:.0f}"
    N[f"swSame{k}"] = f"{100 * D[m]['same_flip']:.0f}"
    N[f"swBlur{k}"] = f"{100 * D[m]['blur_flip']:.0f}"
    N[f"swDiffSham{k}"] = f"{100 * D[m]['diff_minus_sham_flip_same_images']:.0f}"
    N[f"swPartial{k}"] = f"${D[m]['partial_spearman_Enorm_diff_dp_given_area']:.2f}$"
N["swNSham"] = str(D["resnet18"]["n_sham_defined"])
for o in ["base", "shapepaste", "cutmix"]:
    for e, k in [("swap_flip", "Swap"), ("leaf_only_acc", "Leaf"), ("acc", "Acc"), ("lrr_rate", "Lrr")]:
        d = P11["contrasts"][f"paste-{o}/{e}"]
        f1 = lambda x: f"{x:+.2f}" if abs(x) < 0.05 else f"{x:+.1f}"
        N[f"pEl{k}{o.capitalize()}"] = f"${f1(d['estimate'])}$ [${f1(d['ci95'][0])}$, ${f1(d['ci95'][1])}$]"
N["pElSwapOK"] = "supported" if P11["decision"]["paste_specifically_lowers_swap_flip"] else "not supported"
N["pElLeafOK"] = "supported" if P11["decision"]["paste_specifically_raises_leaf_only_acc"] else "not supported"
for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res")]:
    r = P12[m]
    N[f"rsMeanTau{k}"] = f"{r['mean fill, correct']['kendall_tau_vs_main']:.2f}"
    N[f"rsAllTau{k}"] = f"{r['imputation, all images']['kendall_tau_vs_main']:.2f}"
    N[f"rsLoTau{k}"] = f"{r['imputation, low levels 10-50%']['kendall_tau_vs_main']:.2f}"
    N[f"rsHiTau{k}"] = f"{r['imputation, high levels 50-90%']['kendall_tau_vs_main']:.2f}"
    N[f"rsRand{k}"] = f"${r['main (imputation, correct)']['scores']['random']:.3f}$"
    N[f"rsIGz{k}"] = f"{r['main (imputation, correct)']['scores']['ig']:.3f}"
    N[f"rsIGb{k}"] = f"{r['main (imputation, correct)']['scores']['ig_blur']:.3f}"
    N[f"rsIGbEn{k}"] = f"{r['ig_blur_Enorm_median_correct']:.2f}"
    N[f"rsIGzEn{k}"] = f"{r['ig_zero_Enorm_median_correct']:.2f}"
    N[f"rsGC{k}"] = f"{r['main (imputation, correct)']['scores']['gradcam']:.3f}"
# ---- P10: FieldPlant external validation ----
fe = os.path.join(A, "protocolC_ext.json")
if os.path.exists(fe):
    X = json.load(open(fe))
    XS = json.load(open(os.path.join(A, "protocolC_ext_sens.json")))
    X2 = json.load(open(os.path.join(A, "P10_secondary.json")))
    N["xN"] = f"{X2['n_images']:,}".replace(",", "{,}")
    N["xElig"] = f"{X['n_eligible']:,}".replace(",", "{,}")
    N["xSensN"] = f"{XS['n_eligible']:,}".replace(",", "{,}")
    for t, k in [("LRR", "L"), ("SWAP", "S")]:
        cc = X[t]["contrasts"]
        N[f"x{k}BaseEn"] = ci(cc["base+En_minus_base/auroc"])
        N[f"x{k}EnE"] = ci(cc["Enorm_minus_E_GC/auroc"])
        N[f"x{k}EnA"] = ci(cc["Enorm_GC_minus_area/auroc"])
        N[f"x{k}Prev"] = f"{100 * X[t]['prevalence']:.0f}"
        N[f"x{k}Pos"] = f"{X[t]['positives_per_run_mean']:.0f}"
        N[f"x{k}AucEn"] = f"{X[t]['auroc']['gradcam_Enorm']:.2f}"
        N[f"x{k}AucE"] = f"{X[t]['auroc']['gradcam_E']:.2f}"
        N[f"x{k}AucA"] = f"{X[t]['auroc']['a']:.2f}"
        N[f"x{k}AucBase"] = f"{X[t]['auroc']['base']:.2f}"
        N[f"x{k}AucBaseEn"] = f"{X[t]['auroc']['base+En']:.2f}"
        for c, kk in [("base+En_minus_base", "BaseEn"), ("Enorm_minus_E_GC", "EnE"), ("Enorm_GC_minus_area", "EnA")]:
            N[f"xSens{k}{kk}"] = ci(XS[t]["contrasts"][f"{c}/auroc"])
    for m, k in [("mobilenet_v3_small", "Mob"), ("resnet18", "Res"), ("efficientnet_b0", "Eff")]:
        N[f"xAcc{k}"] = f"{100 * X2[m]['acc_27way']:.1f}"
        N[f"xAccSix{k}"] = f"{100 * X2[m]['acc_mapped6']:.1f}"
        N[f"xLrr{k}"] = f"{100 * X2[m]['lrr_rate']:.0f}"
        N[f"xFlip{k}"] = f"{100 * X2[m]['swap_flip_rate']:.0f}"
    N["xMajority"] = f"{100 * max(X2['per_class'].values()) / X2['n_images']:.0f}"
# ---- FieldPlant without corn leaf blight (exploratory, ext_by_class.py) ----
fb = os.path.join(A, "P10_by_class.json")
if os.path.exists(fb):
    NB = json.load(open(fb))
    g = NB["per_class"]["non-blight"]
    accs = [100 * g[m]["acc"] for m in ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]]
    N["nbN"] = str(g["n"])
    N["nbAccLo"] = f"{min(accs):.0f}"
    N["nbAccHi"] = f"{max(accs):.0f}"
    lk, un = NB["protocolC_nonblight_locked"], NB["protocolC_nonblight_uniform"]
    N["nbLockN"] = str(lk["n_eligible"])
    N["nbLockLPosMin"] = str(lk["LRR"]["positives_per_run_min"])
    N["nbUniN"] = str(un["n_eligible"])
    N["nbLBaseEn"] = ci(un["LRR"]["contrasts"]["C1_base+En_minus_base"])
    N["nbSBaseEn"] = ci(un["SWAP"]["contrasts"]["C2_base+En_minus_base"])
    N["nbSEnE"] = ci(un["SWAP"]["contrasts"]["Enorm_minus_E_GC"])
    N["nbSEnA"] = ci(un["SWAP"]["contrasts"]["Enorm_GC_minus_area"])
h = RV["H5_equivalence"]["ci95"]
N["hFiveCI"] = f"{h[0]:.2f} to {h[1]:.2f}"
with open(os.path.join(OUT, "numbers_c.tex"), "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(os.path.join(OUT, "numbers_c.tex")).read())
