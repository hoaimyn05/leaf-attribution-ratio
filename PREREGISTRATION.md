# Preregistration: Leaf Attribution Ratio in Compact Plant Disease Classifiers (PlantDoc)

Written 2026-12-04, after the data audit and before any model was trained or any
attribution was computed. Hypotheses and thresholds are copied from the proposal
(`De_cuong_TAIMMA2027_Hoai_My_Nguyen_Plant_Attribution.docx`, section 3). This file fixes
the operational details the proposal left open. Its SHA-256 is recorded in
`PREREGISTRATION.lock` before training starts; any later change is logged as a deviation
in `results/DEVIATIONS.md`.

## Data (fixed by the audit, `results/data_audit/`)
- Source: original PlantDoc object-detection release, github.com/pratikkayal/PlantDoc-Object-Detection-Dataset,
  commit 4730a233a555b30ee98e0879c63ad25d82407455 (CC BY 4.0). Boxes are the leaf ground truth.
- Image-level label = the class of the image's boxes. Images whose boxes carry more than one
  class (19), with no valid box (11), or without an XML (11) are dropped. 2,552 images, 27 classes remain.
- Official TRAIN/TEST split is kept. 16 TEST images that are near-duplicates (64-bit dHash,
  Hamming ≤ 4) of a TRAIN image are excluded. Test set = 220 images.
- Validation = 10 % of TRAIN, stratified by class, duplicate groups kept together, seed 0,
  shared by every run (231 images). Training = 2,085 images.
- All images are resized (aspect not kept) to 256×256; boxes are scaled the same way. Models
  see 224×224 (eval: bilinear resize 256→224). Leaf mask = union of boxes at 224×224.

## Known measurement ceiling (stated before any result)
E ≤ 1 / (leaf-area fraction). The test median leaf-area fraction is 0.593, so the median
per-image ceiling of E is 1.69, and 38.6 % of test images cannot reach E = 1.5 at all.
H1's threshold (median E < 1.5) is therefore close to guaranteed by box geometry. The
threshold is kept as preregistered in the proposal and the primary verdict is reported, but the
paper will state this ceiling next to it. Secondary, ceiling-free metric, defined now:
**E_norm = (m − a) / (1 − a)**, where m = attribution mass inside the leaf mask and a = leaf-area
fraction. E_norm = 0 for a uniform map, 1 when all mass is on the leaf. Images with a > 0.98
are excluded from E_norm.

## Models and training (no tuning; fixed a priori)
- MobileNetV3-Small and ResNet-18, torchvision ImageNet-1k weights (IMAGENET1K_V1), whole network fine-tuned.
- Seeds 0–4. AdamW, lr 5e-4, weight decay 1e-4, batch 32, 30 epochs, cosine schedule with
  1 warm-up epoch, label smoothing 0.1, mixed precision, GPU (RTX 4060 Laptop).
- Augmentation: RandomResizedCrop(224, scale 0.5–1) from the 256 cache, horizontal flip,
  ColorJitter(0.2, 0.2, 0.2). Checkpoint = epoch with the best validation accuracy (earliest on ties).
- **Leaf-paste training (H3)**: identical recipe, but each training sample is, with probability
  0.5, replaced by its own leaf pixels (box union mask) composited onto a background crop.
  Background pool = for every training image, the largest box-free axis-aligned rectangle on a
  32×32 grid, kept if it covers ≥ 15 % of the image, resized to 256×256. Only training images
  are altered; validation and test are untouched.

## Attribution methods (target = predicted class)
- Grad-CAM and Grad-CAM++ on the last convolutional block (ResNet-18 `layer4`, MobileNetV3-Small
  `features`), on the logit, bilinear upsampling to 224, own implementation (no min-max shift).
- Integrated Gradients (Captum), baseline = all-zero normalised input (ImageNet mean colour),
  32 steps; map = sum over channels of |attribution|.
- Occlusion (Captum), 32×32 window, stride 16, baseline 0; map = positive part of the score drop.
- E = (Σ A·M / Σ A) / mean(M). Maps with Σ A = 0 give undefined E and are counted and excluded.

## Faithfulness: ROAD
Noisy linear imputation (Rong et al., ICML 2022, same neighbour weights and noise 0.01),
solved on GPU with conjugate gradients (checked against the reference sparse solver on a sample).
Removal levels 10, 30, 50, 70, 90 %, both MoRF and LeRF. Per image: ROAD score =
mean over levels of (p_LeRF − p_MoRF)/2, p = softmax probability of the originally predicted
class. Higher = more faithful. Computed for the baseline models on all test images.

## Hypotheses: operational definitions and decision rules
Unless stated otherwise, "median E" for a (model, method) pair = median over correctly
predicted test images within a seed, then mean over 5 seeds.

1. **H1** (explanations are not strongly leaf-focused): confirmed if median E < 1.5 for at least one
   (baseline model, method) pair. Test: for the pair with the lowest median E, one-sided Wilcoxon
   signed-rank of per-image E (mean over seeds in which the image is correct) against 1.5.
2. **H2** (ROAD ranking ≠ E ranking): for each baseline model and seed, rank the 4 methods by mean
   ROAD score and by median E (correct images); Kendall τ-b. Confirmed if the mean τ over the 5
   seeds is < 0.5 for both models (partial if for one). Descriptive only, no p-value (n = 4 items).
3. **H3** (leaf-paste raises E at nearly the same accuracy): per model, ΔE = leaf-paste − baseline
   of median E averaged over the 4 methods; Δacc = difference in mean test top-1 over seeds.
   Confirmed if ΔE ≥ 0.3 and Δacc ≥ −2.0 points for both models (partial if one). Test:
   image-level paired Wilcoxon on per-image E (method-mean, seed-mean, all test images,
   predicted-class target), per model.
4. **H4** (low-E images are wrong more often): per baseline (model, method, seed), split all 220
   test images into E quartiles; gap = acc(top quartile) − acc(bottom quartile); average over seeds
   and then over the 8 pairs. Confirmed if the gap ≥ 8 points. Test: per-image correctness pooled
   over the 8 pairs and seeds, two-sided Fisher exact test Q4 vs Q1; 95 % bootstrap CI of the gap.
   Secondary: same with E_norm (removes the leaf-area confound).
5. **H5** (model size does not decide E): per method, |median E (MobileNetV3-Small) − median E
   (ResNet-18)| for baseline models; mean over the 4 methods. Confirmed if < 0.2. Test: per
   method, image-level paired Wilcoxon on per-image seed-mean E, all test images.

## Statistics
- 95 % CIs: percentile bootstrap over images (2,000 resamples), seed-mean statistics recomputed
  inside each resample.
- Seed-level paired Wilcoxon (n = 5) is reported where the proposal asks for it, with the note that
  its smallest attainable two-sided p is 0.0625; no significance is claimed from 5 seeds unless all 5
  agree in sign, and even then it is reported as "consistent direction", not "significant".
- Holm correction over the family of primary image-level tests (H1, H3×2, H4, H5×4 methods).
- Effect sizes: matched-pairs rank-biserial r for Wilcoxon, odds ratio for Fisher, raw differences
  with CIs. All per-seed numbers are released.
- Hypotheses are reported as confirmed / not confirmed by the threshold rules above, whatever the result.

## Qualitative error analysis
100 misclassified test predictions are sampled (seed 0 baseline models, stratified by model,
seed 20261204) and exported as a coding sheet with Grad-CAM overlays and boxes. Two independent
human coders assign one cause: background resembles disease / leaf occluded / two classes too
similar / label suspected wrong / other. Cohen's κ target ≥ 0.6. This step requires two people
and is NOT performed by the analysis code; the code only prepares the sheet and computes κ.
