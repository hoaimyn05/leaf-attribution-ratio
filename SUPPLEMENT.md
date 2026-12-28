# Supplement: Leaf Attribution Ratio and Background Shortcuts in Compact Plant Disease Classifiers

Material referred to in the paper as "the supplement". Every number below is computed from files in `results/` by the scripts named in each section, and none of these analyses changes a preregistered or locked verdict. Analyses marked *exploratory* were added after the locks, at the reviewers' request.

## S1. Accuracy by quartile of E and of E_norm (Fig. S1)

![Fig. S1](supplement/figS1_H4.png)

Test accuracy by quartile of E (top) and of E_norm (bottom), all test images, baseline models, mean over five seeds. Dashed grey lines split the same test images by leaf-area quartile instead. Source: `code/figures.py`.

## S2. Preregistered hypotheses H1 to H5: rules, observed values and Holm-adjusted p values (Table S1)

| Hyp. | Preregistered rule | Observed | p (Holm) | Verdict |
|---|---|---|---|---|
| H1 | median E < 1.5 for at least one pair | 8/8 pairs, lowest 1.05 | < 0.001 | confirmed |
| H2 | mean Kendall tau < 0.5 (both models) | tau = 0.67 / 0.60 | no test | not confirmed |
| H3 | Delta E >= 0.3 and an accuracy drop of at most 2 pts, both models | MobileNetV3-S: Delta E +0.05, Delta acc +3.5; ResNet-18: Delta E +0.06, Delta acc +0.4 | < 0.001, < 0.001 | not confirmed |
| H4 | top E quartile more accurate than the bottom one by >= 8 pts | bottom quartile ahead by 2.7 pts (95% CI from 8.5 behind to 13.5 ahead) | 0.152 | not confirmed |
| H5 | mean over methods of abs(Delta E) < 0.2 | 0.12 (per method: 0.07, 0.25, 0.14, 0.01) | GC < 0.001, GC++ < 0.001, IG < 0.001, Occ. 0.807 | confirmed |

Source: `paper/generated/tab_verdicts.tex` (`code/make_tables.py`).

## S3. Direct shortcut tests, test accuracy in % (Table S2)

Mean over five seeds, chance 3.7%, majority class 5.5%. Left block: trained and tested on the same image type. Right block: full-image models (baseline and leaf-paste) tested on ablated images without retraining.

| Model | full | leaf only | bg. only | geometry | leaf removed, base | leaf removed, paste | bg. removed, base | bg. removed, paste |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3-S | 58.4 | 61.8 | 28.9 | 13.3 | 10.5 | 10.1 | 55.4 | 59.6 |
| ResNet-18 | 62.8 | 63.8 | 26.9 | 11.7 | 9.5 | 8.7 | 59.1 | 63.3 |
| EfficientNet-B0 | 66.5 | n/a | n/a | n/a | 14.5 | 12.9 | 61.0 | 66.2 |

Source: `paper/generated/tab_shortcut.tex` (`code/make_tables_addendum.py`).

## S4. Images excluded by the locked protocol C rule (exploratory breakdown)

An image is kept only if every score is defined in all 15 runs (3 architectures x 5 seeds) and a <= 0.98. Counts are images excluded for each reason in at least one run (the reasons overlap only where stated). Source: `code/review_stats.py`.

| | PlantDoc test | FieldPlant |
|---|---|---|
| images | 220 | 1213 |
| kept | 160 | 112 |
| excluded: a gt 0.98 | 4 | 29 |
| excluded: random map zero | 55 | 1072 |
| excluded: swap undefined | 0 | 0 |
| excluded: gradcam map zero | 0 | 0 |
| excluded: gradcampp map zero | 0 | 0 |
| excluded: ig map zero | 0 | 0 |
| excluded: occlusion map zero | 1 | 0 |
| not kept in every MobileNetV3-S run | 5 | 29 |
| not kept in every ResNet-18 run | 59 | 1101 |
| not kept in every EfficientNet-B0 run | 4 | 29 |

Excluded test images by class: Tomato Septoria leaf spot 8, Bell_pepper leaf 8, Corn leaf blight 6, Tomato leaf 5, Tomato leaf mosaic virus 4, Bell_pepper leaf spot 4, Tomato mold leaf 4, Tomato leaf bacterial spot 3, Corn rust leaf 3, Tomato Early blight leaf 2, Blueberry leaf 2, Apple Scab Leaf 2, Corn Gray leaf spot 2, Potato leaf late blight 1, Tomato leaf yellow virus 1, Apple rust leaf 1, Apple leaf 1, Squash Powdery mildew leaf 1, Soyabean leaf 1, Potato leaf early blight 1.

Excluded FieldPlant images by class: Corn leaf blight 989, Tomato leaf yellow virus 48, Corn Gray leaf spot 30, Corn rust leaf 20, Tomato leaf 8, Tomato leaf mosaic virus 6.

The random-network map (Grad-CAM of a randomly initialised network, a baseline of protocol C) is zero for many ResNet-18 images, which makes its E_norm undefined. No Grad-CAM, Grad-CAM++ or Integrated Gradients map of a trained model is zero.

## S5. Protocol C contrasts with seed-and-image bootstrap and class weighting (exploratory)

Paired AUROC differences, mean over 15 runs, with three 95% intervals: the locked bootstrap over images, a two-level bootstrap that also resamples the five seeds within each architecture, and the two-level bootstrap of the class-weighted AUROC (each class has equal total weight). Supported if the lower bound exceeds 0. Source: `code/review_stats.py`.

| Set | Contrast | Estimate | CI images | CI seeds and images | Class-weighted estimate | CI seeds and images |
|---|---|---|---|---|---|---|
| PlantDoc | C1: base+E_norm minus base, LRR | +0.101 | [+0.063, +0.147] | [+0.058, +0.157] | +0.080 | [+0.040, +0.124] |
| PlantDoc | C2: base+E_norm minus base, SWAP | +0.015 | [+0.005, +0.027] | [+0.001, +0.031] | +0.012 | [-0.000, +0.028] |
| PlantDoc | C3: E_norm minus E, SWAP | +0.162 | [+0.075, +0.243] | [+0.063, +0.252] | +0.161 | [+0.046, +0.291] |
| PlantDoc | C4: E_norm minus leaf area, SWAP | +0.009 | [-0.048, +0.065] | [-0.056, +0.073] | -0.009 | [-0.065, +0.049] |
| PlantDoc | E_norm minus E, LRR | +0.170 | [+0.080, +0.256] | [+0.069, +0.268] | +0.217 | [+0.100, +0.321] |
| PlantDoc | E_norm minus leaf area, LRR | +0.173 | [+0.114, +0.234] | [+0.104, +0.249] | +0.137 | [+0.078, +0.211] |
| FieldPlant | C1: base+E_norm minus base, LRR | +0.083 | [+0.042, +0.134] | [+0.032, +0.138] | +0.117 | [+0.061, +0.185] |
| FieldPlant | C2: base+E_norm minus base, SWAP | +0.021 | [+0.006, +0.036] | [+0.003, +0.039] | +0.022 | [-0.005, +0.048] |
| FieldPlant | C3: E_norm minus E, SWAP | +0.275 | [+0.169, +0.383] | [+0.160, +0.392] | +0.252 | [+0.102, +0.389] |
| FieldPlant | C4: E_norm minus leaf area, SWAP | -0.024 | [-0.082, +0.029] | [-0.090, +0.038] | -0.040 | [-0.125, +0.023] |
| FieldPlant | E_norm minus E, LRR | +0.100 | [+0.039, +0.166] | [+0.030, +0.176] | +0.059 | [-0.005, +0.123] |
| FieldPlant | E_norm minus leaf area, LRR | +0.135 | [+0.073, +0.198] | [+0.065, +0.205] | +0.153 | [+0.077, +0.251] |

AUPRC and outcome prevalence for every score are in Table 6 of the paper (PlantDoc) and in `results/analysis/protocolC_ext.json` (FieldPlant).

## S6. Leaf removal: retention, confidence and accuracy are separate quantities

| Set | Model | Retention of the predicted class | p(predicted class) before | after leaf removal |
|---|---|---|---|---|
| PlantDoc test | MobileNetV3-S | 13.1% | 0.61 | 0.09 |
| PlantDoc test | ResNet-18 | 12.5% | 0.61 | 0.08 |
| PlantDoc test | EfficientNet-B0 | 17.4% | 0.68 | 0.11 |
| FieldPlant | MobileNetV3-S | 29.5% | 0.64 | 0.15 |
| FieldPlant | ResNet-18 | 53.0% | 0.63 | 0.25 |
| FieldPlant | EfficientNet-B0 | 54.7% | 0.72 | 0.34 |

Accuracy on leaf-removed images is in Table S2.

## S7. Leaf-paste and matched controls on unmodified images (exploratory)

Inference only, every trained checkpoint, mean (SD) over five seeds, in %. FieldPlant accuracy is over the 27 PlantDoc classes; '6 classes' restricts the argmax to the six mapped classes; macro recall is over those six. Source: `code/review_paste_ext.py` (device CUDA), per-run values and 27x27 PlantDoc confusion matrices in `results/analysis/review_paste_ext.json`.

| Model | Training | PlantDoc acc. | PlantDoc macro-F1 | FieldPlant acc. | FieldPlant acc., 6 classes | FieldPlant macro recall | FieldPlant acc., non-blight |
|---|---|---|---|---|---|---|---|
| MobileNetV3-S | base | 58.4 (2.2) | 56.4 (2.6) | 76.9 (2.4) | 83.5 (1.6) | 45.5 (3.4) | 21.7 (1.7) |
| MobileNetV3-S | paste | 61.9 (1.3) | 59.6 (1.5) | 76.3 (2.3) | 82.4 (1.5) | 46.7 (1.1) | 22.5 (2.0) |
| MobileNetV3-S | shapepaste | 60.6 (1.6) | 57.8 (1.8) | 75.9 (2.7) | 82.0 (2.3) | 42.7 (2.1) | 18.6 (2.7) |
| MobileNetV3-S | cutmix | 60.1 (2.4) | 58.1 (2.9) | 81.7 (0.9) | 84.3 (1.0) | 46.1 (2.8) | 21.6 (2.9) |
| ResNet-18 | base | 62.8 (1.8) | 61.0 (1.7) | 78.6 (2.2) | 83.1 (2.9) | 42.3 (3.1) | 21.2 (1.4) |
| ResNet-18 | paste | 63.2 (1.3) | 61.3 (1.4) | 78.5 (3.0) | 84.0 (1.4) | 42.1 (1.6) | 21.0 (1.2) |
| ResNet-18 | shapepaste | 62.6 (0.9) | 61.1 (0.9) | 76.7 (1.7) | 82.1 (1.8) | 41.7 (3.2) | 20.5 (2.6) |
| ResNet-18 | cutmix | 62.2 (2.5) | 60.2 (2.4) | 78.9 (3.6) | 82.5 (3.4) | 38.6 (1.8) | 19.6 (3.2) |
| EfficientNet-B0 | base | 66.5 (3.2) | 64.6 (3.3) | 80.6 (0.6) | 85.3 (0.4) | 49.7 (2.2) | 26.0 (2.9) |
| EfficientNet-B0 | paste | 68.7 (1.8) | 66.6 (1.7) | 79.5 (2.0) | 84.3 (0.9) | 51.4 (1.0) | 26.7 (1.1) |

### Per-class recall on the PlantDoc test split (%, mean over five seeds)

| Class | MobileNetV3 base | MobileNetV3 paste | MobileNetV3 shapepaste | MobileNetV3 cutmix | ResNet base | ResNet paste | ResNet shapepaste | ResNet cutmix |
|---|---|---|---|---|---|---|---|---|
| Apple Scab Leaf | 52 | 58 | 58 | 54 | 60 | 70 | 58 | 70 |
| Apple leaf | 80 | 96 | 84 | 87 | 76 | 89 | 76 | 78 |
| Apple rust leaf | 66 | 76 | 76 | 66 | 74 | 74 | 78 | 70 |
| Bell_pepper leaf | 48 | 50 | 42 | 52 | 55 | 55 | 52 | 45 |
| Bell_pepper leaf spot | 31 | 56 | 42 | 47 | 40 | 44 | 42 | 53 |
| Blueberry leaf | 58 | 66 | 66 | 64 | 66 | 60 | 60 | 74 |
| Cherry leaf | 42 | 38 | 47 | 40 | 44 | 31 | 40 | 44 |
| Corn Gray leaf spot | 27 | 27 | 33 | 33 | 33 | 33 | 33 | 33 |
| Corn leaf blight | 52 | 46 | 46 | 52 | 50 | 44 | 44 | 42 |
| Corn rust leaf | 80 | 84 | 88 | 88 | 90 | 82 | 84 | 82 |
| Peach leaf | 69 | 58 | 76 | 73 | 78 | 76 | 78 | 76 |
| Potato leaf early blight | 47 | 47 | 47 | 47 | 50 | 57 | 60 | 43 |
| Potato leaf late blight | 48 | 48 | 48 | 60 | 64 | 52 | 56 | 52 |
| Raspberry leaf | 100 | 100 | 100 | 93 | 100 | 100 | 100 | 100 |
| Soyabean leaf | 62 | 62 | 57 | 57 | 57 | 55 | 55 | 55 |
| Squash Powdery mildew leaf | 100 | 93 | 100 | 97 | 100 | 100 | 97 | 100 |
| Strawberry leaf | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Tomato Early blight leaf | 56 | 42 | 36 | 42 | 29 | 27 | 22 | 24 |
| Tomato Septoria leaf spot | 66 | 84 | 90 | 78 | 64 | 74 | 68 | 66 |
| Tomato leaf | 40 | 50 | 45 | 38 | 48 | 42 | 45 | 48 |
| Tomato leaf bacterial spot | 29 | 17 | 20 | 20 | 23 | 26 | 29 | 26 |
| Tomato leaf late blight | 58 | 62 | 53 | 44 | 64 | 64 | 67 | 64 |
| Tomato leaf mosaic virus | 14 | 32 | 18 | 24 | 16 | 28 | 34 | 16 |
| Tomato leaf yellow virus | 68 | 64 | 64 | 60 | 80 | 84 | 80 | 84 |
| Tomato mold leaf | 50 | 40 | 40 | 50 | 47 | 47 | 43 | 37 |
| grape leaf | 83 | 92 | 83 | 93 | 95 | 98 | 95 | 95 |
| grape leaf black rot | 38 | 45 | 50 | 38 | 82 | 78 | 82 | 82 |

### Per-class recall on FieldPlant (%, 27-way prediction, mean over five seeds)

| Class | MobileNetV3 base | MobileNetV3 paste | MobileNetV3 shapepaste | MobileNetV3 cutmix | ResNet base | ResNet paste | ResNet shapepaste | ResNet cutmix |
|---|---|---|---|---|---|---|---|---|
| Corn Gray leaf spot | 3 | 1 | 0 | 0 | 0 | 0 | 3 | 1 |
| Corn leaf blight | 85 | 85 | 85 | 91 | 87 | 87 | 85 | 88 |
| Corn rust leaf | 76 | 74 | 66 | 76 | 75 | 74 | 70 | 68 |
| Tomato leaf | 22 | 40 | 23 | 20 | 20 | 14 | 22 | 17 |
| Tomato leaf mosaic virus | 8 | 6 | 6 | 8 | 2 | 9 | 11 | 6 |
| Tomato leaf yellow virus | 0 | 0 | 0 | 2 | 2 | 2 | 0 | 2 |

Training settings of the three variants: leaf-paste and shape-matched paste replace a training sample with probability 0.5, compositing with a hard mask onto a crop from the same background pool. CutMix mixes a batch with probability 0.5 (Beta(1,1), mixed labels). All use the main recipe (30 epochs, AdamW, cosine schedule, same augmentation) and five seeds (`code/train.py`).

## S8. Timeline of locks and data access

| Time (UTC+7) | Event | Record |
|---|---|---|
| 2026-12-04 18:34 | Preregistration H1 to H5 hashed, before any training or attribution | `PREREGISTRATION.lock` |
| 2026-12-04 21:16 | Addendum A1 to A4 hashed, after the main results, before any addendum run | `PREREGISTRATION_ADDENDUM.lock` |
| 2026-12-05 05:03 | Protocol C locked after a validation pilot, before any protocol C quantity on the test split | `LOCK.json`, tag `protocol-c-lock` |
| 2026-12-07 01:10 | FieldPlant protocol written after the download, before the archive was opened | `PROTOCOL_P10.md` |
| 2026-12-07 01:13 | FieldPlant protocol locked, before any external prediction | `LOCK_P10.json`, tag `p10-lock` |
| 2026-12-28/29 | Reviewer analyses (S4 to S7), exploratory, no locked file changed | `code/review_*.py` |

Deviations from the plan, including the preregistered mask audit and two-coder error analysis that were not run, are listed in `results/DEVIATIONS.md`.

## S9. Where the settings live

- Audited image list with boxes, split role and near-duplicate group: `results/data_audit/index.csv` (FieldPlant: `results/data_audit_ext/index.csv`); images on Hugging Face (`hoimy935/leaf-attribution-ratio-data`).
- Box union, E and E_norm: `leaf_stats` in `code/attrib_lib.py`; audit and box rescaling: `code/audit_data.py`; split: `code/build_splits.py`.
- Attribution settings: Grad-CAM and Grad-CAM++ on the last convolutional block (ResNet-18 layer4, the feature extractor output otherwise), ReLU, bilinear upsampling, no rescaling, Integrated Gradients with an all-zero normalised baseline and 32 steps, occlusion with 32x32 patches and stride 16 (`code/attrib_lib.py`).
- ROAD: removal levels 10, 30, 50, 70, 90%, noisy linear imputation solved by batched conjugate gradients on the GPU (`impute`, `road_scores` in `code/attrib_lib.py`); variants in `code/roadsens.py`.
- Protocol C frozen decisions: rules in `PROTOCOL_C.md`, fitted baselines and score signs in `results/analysis/protocolC_val_fit.json`, file hashes in `LOCK.json`.
- Swap backgrounds: fixed per-image tapes and the background bank (`code/swaplib.py`).
