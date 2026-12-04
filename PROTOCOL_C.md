# Protocol C — counterfactual validation of E_norm, matched augmentation controls, ROAD sensitivity

Written 2026-12-05 after the validation-split pilot (G1) and **before** any protocol-C quantity was
computed on the test split. Locked by `LOCK.json` (SHA-256 of this file, the scripts, the frozen fits
and the background tapes) and by a git commit/tag (`protocol-c-lock`). Implements items P07, P08,
P11 and P12 of the revision plan; P09/P10 are in `preregistration_external.md` (not run).

## Status of the data
The 220 test images were already used for H1–H5 and the addendum (A1–A4). The confirmation below is
therefore **held out from score selection and model fitting, but not fresh**: it is not independent
confirmation in the sense of new images. Fresh and external images are covered by
`preregistration_external.md`.

## Development (pilot, already run)
- `probe.py <model> <seed> base val` for MobileNetV3-S, ResNet-18 and EfficientNet-B0, seeds 0–4.
- `analyze_c.py val` fixed the sign of every single score and fitted two logistic models per
  architecture on the pooled validation images (`results/analysis/protocolC_val_fit.json`, frozen).
- Pilot results (in-sample, not evidence): `results/analysis/protocolC_val.json`.

## Targets (per test image, per run; relative to the unmodified prediction c)
- **LRR** (leaf-removal prediction retention): class c is still predicted when the box union is
  filled with the ImageNet mean colour. A proxy for the sufficiency of the image outside the boxes,
  not proof of causal background reliance (outside the boxes there can be unannotated leaves).
- **SWAP** (background-swap sensitivity): at least 4 of 8 composites with *other-class* backgrounds
  change the prediction (`diff_flip >= 0.5`). Backgrounds are the largest box-free rectangles of
  training images (same rule as leaf-paste), fixed per image in `results/probe/tapes_test.npz`;
  every composite uses the same feathered seam (Gaussian sigma 2 px at 256 px).
- Controls (descriptive): same-class backgrounds; sham (the image's own largest box-free crop,
  same pipeline; defined only where that crop is >= 15% of the image); own background blurred.

## Scores
Single: Grad-CAM, Grad-CAM++, IG, occlusion {m, E, E_norm}; leaf area a; logit margin; p_pred;
center prior (centred Gaussian map, sigma = 0.25 x side) E_norm; randomised-network Grad-CAM E_norm.
Combined (frozen val fits, per architecture): `base` = logistic on [a, a^2, margin, center_Enorm,
rand_Enorm]; `base+En` = base + Grad-CAM E_norm.
Eligibility: one mask for every score and run: a <= 0.98 and every score defined.

## Primary endpoints and decision rules (test split; mean over 3 architectures x 5 seeds)
95% CIs: bootstrap over test images (2,000 resamples; the same resample for every run and score).

| ID | Endpoint | Supported if |
|---|---|---|
| C1 | LRR: AUROC(base+En) − AUROC(base) | CI lower bound > 0 |
| C2 | SWAP: AUROC(base+En) − AUROC(base) | CI lower bound > 0 |
| C3 | SWAP: AUROC(E_norm, Grad-CAM) − AUROC(E, Grad-CAM) | CI lower bound > 0 |
| C4 | SWAP: AUROC(E_norm, Grad-CAM) − AUROC(area only) | CI lower bound > 0 |

C4 is the strict test of incremental value over region size; the pilot estimate was −0.03, so we
expect it may fail and will report it either way. Reported but not decided: AUPRC versions, the same
contrasts against margin, centre prior and randomised maps, per-architecture values, area tertiles
(cut points from the test images' a), the other three methods, and the P08 descriptive comparison
(other-class vs sham swaps on the same images; other-class vs same-class).

## P11 — matched augmentation controls (MobileNetV3-S, ResNet-18; seeds 0–4; main recipe)
New training conditions: `shapepaste` (as leaf-paste, but the kept region is the box mask of another
random training image) and `cutmix` (CutMix, p = 0.5 per batch, Beta(1,1)). Compared with the existing
`base` and `paste` runs. Endpoints on test (`analyze_p11.py`): accuracy, macro-F1, leaf-only accuracy
(background-removed input), LRR rate, SWAP flip rate. Contrasts paste − X (X = base, shapepaste,
cutmix), mean over the 10 (model, seed) pairs, bootstrap CI over images.
- "leaf-paste specifically lowers swap sensitivity" is supported only if the CI upper bound of
  paste − X for the swap flip rate is < 0 for all three X.
- "leaf-paste specifically raises leaf-only accuracy" is supported only if the CI lower bound of
  paste − X for leaf-only accuracy is > 0 for all three X.
Accuracy gains alone are not taken as evidence of reduced shortcut use.

## P12 — ROAD sensitivity (seed-0 baselines, MobileNetV3-S and ResNet-18; descriptive)
`roadsens.py`: noisy-linear imputation vs constant mean fill; a random map as sanity control; IG with
a blurred-image baseline; all images vs correct only; low (10–50%) vs high (50–90%) removal levels.
Reported: method ranking and Kendall tau with the main ranking per variant. No decision rule; no
claim that Grad-CAM is universally best.

## Rules
Every endpoint is reported whatever its outcome. No threshold, target, score or eligibility rule is
changed after the test split is opened; any deviation is logged in `results/DEVIATIONS.md`.
Device: CUDA (RTX 4060 Laptop), recorded in each manifest/log.
