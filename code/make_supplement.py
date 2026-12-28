"""Writes SUPPLEMENT.md (repository root) and supplement/figS1_H4.png from the stored results."""
import json
import os
import shutil

import numpy as np
import pandas as pd

from common import RES, ROOT

A = os.path.join(RES, "analysis")
RS = json.load(open(os.path.join(A, "review_stats.json")))
PE = json.load(open(os.path.join(A, "review_paste_ext.json")))
os.makedirs(os.path.join(ROOT, "supplement"), exist_ok=True)
shutil.copy(os.path.join(ROOT, "paper", "figs", "fig_H4.png"), os.path.join(ROOT, "supplement", "figS1_H4.png"))
MOD = {"mobilenet_v3_small": "MobileNetV3-S", "resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
f3 = lambda x: f"{x:+.3f}"
L = []
w = L.append
w("# Supplement: Leaf Attribution Ratio and Background Shortcuts in Compact Plant Disease Classifiers\n")
w("Material referred to in the paper as \"the supplement\". Every number below is computed from files in "
  "`results/` by the scripts named in each section, and none of these analyses changes a preregistered or locked verdict. "
  "Analyses marked *exploratory* were added after the locks, at the reviewers' request.\n")

w("## S1. Accuracy by quartile of E and of E_norm (Fig. S1)\n")
w("![Fig. S1](supplement/figS1_H4.png)\n")
w("Test accuracy by quartile of E (top) and of E_norm (bottom), all test images, baseline models, mean over five seeds. "
  "Dashed grey lines split the same test images by leaf-area quartile instead. Source: `code/figures.py`.\n")

w("## S2. Preregistered hypotheses H1 to H5: rules, observed values and Holm-adjusted p values (Table S1)\n")
w("| Hyp. | Preregistered rule | Observed | p (Holm) | Verdict |\n|---|---|---|---|---|")
for r in [("H1", "median E < 1.5 for at least one pair", "8/8 pairs, lowest 1.05", "< 0.001", "confirmed"),
          ("H2", "mean Kendall tau < 0.5 (both models)", "tau = 0.67 / 0.60", "no test", "not confirmed"),
          ("H3", "Delta E >= 0.3 and an accuracy drop of at most 2 pts, both models",
           "MobileNetV3-S: Delta E +0.05, Delta acc +3.5; ResNet-18: Delta E +0.06, Delta acc +0.4", "< 0.001, < 0.001", "not confirmed"),
          ("H4", "top E quartile more accurate than the bottom one by >= 8 pts",
           "bottom quartile ahead by 2.7 pts (95% CI from 8.5 behind to 13.5 ahead)", "0.152", "not confirmed"),
          ("H5", "mean over methods of abs(Delta E) < 0.2", "0.12 (per method: 0.07, 0.25, 0.14, 0.01)",
           "GC < 0.001, GC++ < 0.001, IG < 0.001, Occ. 0.807", "confirmed")]:
    w("| " + " | ".join(r) + " |")
w("\nSource: `paper/generated/tab_verdicts.tex` (`code/make_tables.py`).\n")

w("## S3. Direct shortcut tests, test accuracy in % (Table S2)\n")
w("Mean over five seeds, chance 3.7%, majority class 5.5%. Left block: trained and tested on the same image type. "
  "Right block: full-image models (baseline and leaf-paste) tested on ablated images without retraining.\n")
w("| Model | full | leaf only | bg. only | geometry | leaf removed, base | leaf removed, paste | bg. removed, base | bg. removed, paste |\n|---|---|---|---|---|---|---|---|---|")
for r in [("MobileNetV3-S", 58.4, 61.8, 28.9, 13.3, 10.5, 10.1, 55.4, 59.6), ("ResNet-18", 62.8, 63.8, 26.9, 11.7, 9.5, 8.7, 59.1, 63.3),
          ("EfficientNet-B0", 66.5, "", "", "", 14.5, 12.9, 61.0, 66.2)]:
    w("| " + " | ".join(str(x) if x != "" else "n/a" for x in r) + " |")
w("\nSource: `paper/generated/tab_shortcut.tex` (`code/make_tables_addendum.py`).\n")

w("## S4. Images excluded by the locked protocol C rule (exploratory breakdown)\n")
w("An image is kept only if every score is defined in all 15 runs (3 architectures x 5 seeds) and a <= 0.98. "
  "Counts are images excluded for each reason in at least one run (the reasons overlap only where stated). Source: `code/review_stats.py`.\n")
w("| | PlantDoc test | FieldPlant |\n|---|---|---|")
for k, lab in [("n_images", "images"), ("n_eligible", "kept")]:
    w(f"| {lab} | {RS['test'][k]} | {RS['ext'][k]} |")
for k in RS["test"]["excluded_any_run_by_reason"]:
    w(f"| excluded: {k.replace('_', ' ')} | {RS['test']['excluded_any_run_by_reason'][k]} | {RS['ext']['excluded_any_run_by_reason'][k]} |")
for m in MOD:
    w(f"| not kept in every {MOD[m]} run | {RS['test']['excluded_by_architecture'][m]} | {RS['ext']['excluded_by_architecture'][m]} |")
w("\nExcluded test images by class: " + ", ".join(f"{k} {v}" for k, v in RS["test"]["excluded_by_class"].items()) + ".\n")
w("Excluded FieldPlant images by class: " + ", ".join(f"{k} {v}" for k, v in RS["ext"]["excluded_by_class"].items()) + ".\n")
w("The random-network map (Grad-CAM of a randomly initialised network, a baseline of protocol C) is zero for many ResNet-18 "
  "images, which makes its E_norm undefined. No Grad-CAM, Grad-CAM++ or Integrated Gradients map of a trained model is zero.\n")

w("## S5. Protocol C contrasts with seed-and-image bootstrap and class weighting (exploratory)\n")
w("Paired AUROC differences, mean over 15 runs, with three 95% intervals: the locked bootstrap over images, a two-level "
  "bootstrap that also resamples the five seeds within each architecture, and the two-level bootstrap of the class-weighted "
  "AUROC (each class has equal total weight). Supported if the lower bound exceeds 0. Source: `code/review_stats.py`.\n")
w("| Set | Contrast | Estimate | CI images | CI seeds and images | Class-weighted estimate | CI seeds and images |\n|---|---|---|---|---|---|---|")
name = {"C1": "C1: base+E_norm minus base, LRR", "C2": "C2: base+E_norm minus base, SWAP", "C3": "C3: E_norm minus E, SWAP",
        "C4": "C4: E_norm minus leaf area, SWAP", "C3_LRR": "E_norm minus E, LRR", "C4_LRR": "E_norm minus leaf area, LRR"}
for sp, lab in [("test", "PlantDoc"), ("ext", "FieldPlant")]:
    for c, d in RS[sp]["contrasts"].items():
        u, cw = d["unweighted"], d["class_weighted"]
        w(f"| {lab} | {name[c]} | {f3(u['estimate'])} | [{f3(u['ci95_images_only'][0])}, {f3(u['ci95_images_only'][1])}] | "
          f"[{f3(u['ci95_seeds_and_images'][0])}, {f3(u['ci95_seeds_and_images'][1])}] | {f3(cw['estimate'])} | "
          f"[{f3(cw['ci95_seeds_and_images'][0])}, {f3(cw['ci95_seeds_and_images'][1])}] |")
w("\nAUPRC and outcome prevalence for every score are in Table 6 of the paper (PlantDoc) and in "
  "`results/analysis/protocolC_ext.json` (FieldPlant).\n")

w("## S6. Leaf removal: retention, confidence and accuracy are separate quantities\n")
w("| Set | Model | Retention of the predicted class | p(predicted class) before | after leaf removal |\n|---|---|---|---|---|")
for sp, lab in [("test", "PlantDoc test"), ("ext", "FieldPlant")]:
    for m in MOD:
        r = RS[sp]["leaf_removal"][m]
        w(f"| {lab} | {MOD[m]} | {100 * r['retention']:.1f}% | {r['p_pred_before']:.2f} | {r['p_pred_after']:.2f} |")
w("\nAccuracy on leaf-removed images is in Table S2.\n")

w("## S7. Leaf-paste and matched controls on unmodified images (exploratory)\n")
w("Inference only, every trained checkpoint, mean (SD) over five seeds, in %. FieldPlant accuracy is over the 27 PlantDoc classes; "
  "'6 classes' restricts the argmax to the six mapped classes; macro recall is over those six. Source: `code/review_paste_ext.py` "
  "(device CUDA), per-run values and 27x27 PlantDoc confusion matrices in `results/analysis/review_paste_ext.json`.\n")
w("| Model | Training | PlantDoc acc. | PlantDoc macro-F1 | FieldPlant acc. | FieldPlant acc., 6 classes | FieldPlant macro recall | FieldPlant acc., non-blight |\n|---|---|---|---|---|---|---|---|")
S = PE["summary_mean_sd"]
for k, v in S.items():
    c, m = k.split("_", 1)
    cell = lambda q: f"{100 * v[q][0]:.1f} ({100 * v[q][1]:.1f})"
    w(f"| {MOD[m]} | {c} | {cell('test_acc')} | {cell('test_macro_f1')} | {cell('ext_acc')} | {cell('ext_acc_mapped6')} | "
      f"{cell('ext_macro_recall_mapped6')} | {cell('ext_acc_nonblight')} |")

w("\n### Per-class recall on the PlantDoc test split (%, mean over five seeds)\n")
runs = PE["runs"]
conds = [("base", "mobilenet_v3_small"), ("paste", "mobilenet_v3_small"), ("shapepaste", "mobilenet_v3_small"), ("cutmix", "mobilenet_v3_small"),
         ("base", "resnet18"), ("paste", "resnet18"), ("shapepaste", "resnet18"), ("cutmix", "resnet18")]
classes = list(runs["base_resnet18_s0"]["test_recall_per_class"])
w("| Class | " + " | ".join(f"{MOD[m].split('-')[0]} {c}" for c, m in conds) + " |")
w("|---" * (len(conds) + 1) + "|")
for cl in classes:
    vals = [np.nanmean([runs[f"{c}_{m}_s{s}"]["test_recall_per_class"][cl] for s in range(5)]) for c, m in conds]
    w(f"| {cl} | " + " | ".join(f"{100 * x:.0f}" for x in vals) + " |")
w("\n### Per-class recall on FieldPlant (%, 27-way prediction, mean over five seeds)\n")
xcl = list(runs["base_resnet18_s0"]["ext_recall_per_class"])
w("| Class | " + " | ".join(f"{MOD[m].split('-')[0]} {c}" for c, m in conds) + " |")
w("|---" * (len(conds) + 1) + "|")
for cl in xcl:
    vals = [np.mean([runs[f"{c}_{m}_s{s}"]["ext_recall_per_class"][cl] for s in range(5)]) for c, m in conds]
    w(f"| {cl} | " + " | ".join(f"{100 * x:.0f}" for x in vals) + " |")
w("\nTraining settings of the three variants: leaf-paste and shape-matched paste replace a training sample with probability 0.5, "
  "compositing with a hard mask onto a crop from the same background pool. CutMix mixes a batch with probability 0.5 "
  "(Beta(1,1), mixed labels). All use the main recipe (30 epochs, AdamW, cosine schedule, same augmentation) and five seeds "
  "(`code/train.py`).\n")

w("## S8. Timeline of locks and data access\n")
w("| Time (UTC+7) | Event | Record |\n|---|---|---|")
for r in [("2026-12-04 18:34", "Preregistration H1 to H5 hashed, before any training or attribution", "`PREREGISTRATION.lock`"),
          ("2026-12-04 21:16", "Addendum A1 to A4 hashed, after the main results, before any addendum run", "`PREREGISTRATION_ADDENDUM.lock`"),
          ("2026-12-05 05:03", "Protocol C locked after a validation pilot, before any protocol C quantity on the test split", "`LOCK.json`, tag `protocol-c-lock`"),
          ("2026-12-07 01:10", "FieldPlant protocol written after the download, before the archive was opened", "`PROTOCOL_P10.md`"),
          ("2026-12-07 01:13", "FieldPlant protocol locked, before any external prediction", "`LOCK_P10.json`, tag `p10-lock`"),
          ("2026-12-28/29", "Reviewer analyses (S4 to S7), exploratory, no locked file changed", "`code/review_*.py`")]:
    w("| " + " | ".join(r) + " |")
w("\nDeviations from the plan, including the preregistered mask audit and two-coder error analysis that were not run, "
  "are listed in `results/DEVIATIONS.md`.\n")

w("## S9. Where the settings live\n")
for r in ["Audited image list with boxes, split role and near-duplicate group: `results/data_audit/index.csv` (FieldPlant: `results/data_audit_ext/index.csv`); images on Hugging Face (`hoimy935/leaf-attribution-ratio-data`).",
          "Box union, E and E_norm: `leaf_stats` in `code/attrib_lib.py`; audit and box rescaling: `code/audit_data.py`; split: `code/build_splits.py`.",
          "Attribution settings: Grad-CAM and Grad-CAM++ on the last convolutional block (ResNet-18 layer4, the feature extractor output otherwise), ReLU, bilinear upsampling, no rescaling, Integrated Gradients with an all-zero normalised baseline and 32 steps, occlusion with 32x32 patches and stride 16 (`code/attrib_lib.py`).",
          "ROAD: removal levels 10, 30, 50, 70, 90%, noisy linear imputation solved by batched conjugate gradients on the GPU (`impute`, `road_scores` in `code/attrib_lib.py`); variants in `code/roadsens.py`.",
          "Protocol C frozen decisions: rules in `PROTOCOL_C.md`, fitted baselines and score signs in `results/analysis/protocolC_val_fit.json`, file hashes in `LOCK.json`.",
          "Swap backgrounds: fixed per-image tapes and the background bank (`code/swaplib.py`)."]:
    w(f"- {r}")
open(os.path.join(ROOT, "SUPPLEMENT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L)[:3000])
