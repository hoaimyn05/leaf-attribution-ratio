# Preregistration addendum A (written 2026-12-04, before any of the runs below)

Context: the main study (PREREGISTRATION.md, sha256 3bab5628…) is complete and its results are
known to the authors. This addendum adds experiments to measure background shortcuts directly and to
test whether E_norm detects them. Everything below is fixed before these runs; the hash of this file is
recorded in `PREREGISTRATION_ADDENDUM.lock`. Results of the main study are not changed by this addendum.

## Images used (same splits, same 256 cache, same training recipe as the main study)
- **leaf-removed ("background-only")**: pixels inside the leaf mask (union of boxes) replaced by the
  ImageNet mean colour (124, 116, 104).
- **background-removed ("leaf-only")**: pixels outside the leaf mask replaced by the same colour.
- **geometry-only (control)**: white inside the leaf mask, black outside; no photographic content.
  It measures how much the box layout alone reveals about the class, since the removed region's shape
  is visible in the leaf-removed images.

## New runs
- Train-and-test on each of the three image types: MobileNetV3-Small and ResNet-18, seeds 0–4
  (30 runs). Train and test images get the same treatment.
- EfficientNet-B0 (torchvision IMAGENET1K_V1, 5.3 M parameters), baseline and leaf-paste, seeds 0–4
  (10 runs), with the same attribution methods, E, E_norm and ROAD (ROAD for baseline only).
  Grad-CAM target layer: `features` (last block).
- Test-time ablation, no retraining: every baseline and leaf-paste model of the three architectures is
  evaluated on the leaf-removed and background-removed test images.

## Hypotheses (A1–A4) and decision rules
- **A1 (background carries class information beyond box geometry)**: for both models, mean test accuracy
  of the leaf-removed-trained model exceeds that of the geometry-only model by ≥ 10 points.
- **A2 (leaf-paste training reduces reliance on background)**: on leaf-removed test images, leaf-paste
  models predict the image's true class less often than baseline models; confirmed if the seed-mean is
  lower for each architecture (3) and lower in ≥ 4 of 5 seed pairs for at least 2 of the 3.
- **A3 (E_norm detects background-dependent predictions)**: for a baseline model, a prediction is
  *background-dependent* if the predicted class is unchanged when the leaf is removed. Per (model, method,
  seed), AUROC of −E_norm (and separately −E) for this label over the test images. Confirmed if the mean
  AUROC of −E_norm over all (model, method) pairs of MobileNetV3-S and ResNet-18 is ≥ 0.60 and higher than
  that of −E. 95 % bootstrap CI over images.
- **A4 (H1–H5 measures generalise to a third compact architecture)**: exploratory, no threshold. Report
  EfficientNet-B0 accuracy, median E and E_norm per method, ROAD ranking and Kendall τ, and the leaf-paste
  ΔE and Δacc, with the same definitions as H1–H5.

## Statistics
Same conventions as the main preregistration: bootstrap over images (2,000), seeds averaged inside;
five seeds reported individually; no seed-level significance claims.
