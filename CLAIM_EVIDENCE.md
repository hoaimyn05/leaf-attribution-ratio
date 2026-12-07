# Claim–evidence matrix (PlantDoc paper, revision of 2026-12-06)

Status: **supported** = the decision rule fixed in advance is met; **failed** = it is not met;
**descriptive** = no decision rule. Test split = 220 de-duplicated PlantDoc test images, already used for
H1–H5 before the addendum and protocol C (not fresh data). CIs are 95% percentile bootstrap over images.
Sources: `results/analysis/results.json`, `revision_stats.json`, `addendum.json`, `protocolC_test.json`,
`protocolC_test_sens.json`, `protocolC_P11.json`, `protocolC_P12.json`, `protocolC_ext.json`,
`protocolC_ext_sens.json`, `P10_secondary.json`. FieldPlant = external set of 1,213 images (P10).

| # | Claim in the paper | Endpoint | Data scope | Estimate | 95% CI | Status | Section |
|---|---|---|---|---|---|---|---|
| 1 | E is capped by 1/a and decreases in a at fixed E_norm > 0 | Proposition 1 (proof) | — | — | — | proved | 4.3 |
| 2 | The ceiling binds on PlantDoc | median a; share of test images that cannot reach E = 1.5 | test, 220 | a = 0.59; 39% | — | descriptive | 4.3, 5.2 |
| 3 | H1: explanations not strongly leaf-focused (median E < 1.5 in ≥1 pair) | lowest median E (IG, MobileNetV3-S) | test, correct images, 2 models × 4 methods × 5 seeds | 1.05; 6 of 8 pairs p_Holm < 1e-5 (MobileNet CAM pairs 0.12, 0.34) | — | supported (selection-favoured test) | 5.2 |
| 4 | H2: ROAD ranking differs from E ranking (τ < 0.5) | mean Kendall τ | test, 2 models × 5 seeds | 0.67 (Mob), 0.60 (Res) | — | failed | 5.3 |
| 5 | H3: leaf-paste raises E by ≥ 0.3 | ΔE (median) | test, 2 models | +0.05 (Mob), +0.06 (Res) | [0.02, 0.08]; [0.03, 0.09] | failed | 5.4 |
| 6 | H4: top-E quartile ≥ 8 points more accurate | accuracy gap, E | test, all images, 8 pairs × 5 seeds | −2.7 points | [−13.5, +8.5] | failed | 5.5 |
| 7 | With E_norm the expected accuracy relation appears | accuracy gap, E_norm (preregistered secondary) | same | +11.6 points | [2.2, 19.9] | supported (secondary) | 5.5 |
| 8 | H5: |ΔE| between the two architectures < 0.2 | mean abs. difference in median E | test, 4 methods | 0.12 | [0.08, 0.16] | supported (equivalence of two architectures, not of size) | 5.6 |
| 9 | A1: background carries class information | leaf-removed-trained acc − geometry-only acc | test, Mob / Res, 5 seeds | +15.6 / +15.2 points | lower bounds 10.7 / 10.7 | supported | 5.7 |
| 10 | A2: leaf-paste lowers accuracy on leaf-removed images in ≥4/5 seed pairs in ≥2 architectures | seed-pair counts | test, 3 architectures | 3/5, 3/5 (Mob, Res) | — | failed | 5.7 |
| 11 | Leaf-paste raises accuracy on background-removed images | sign test over 15 seed pairs | test, 3 architectures | 13 up, 1 down, 1 tie | p = 0.007 (tie = failure), 0.002 (tie dropped) | descriptive (exploratory) | 5.7 |
| 12 | A3: −E_norm ranks leaf-removal retention better than −E | mean AUROC, 8 pairs | test | 0.72 vs 0.55 | [0.68, 0.76] vs [0.50, 0.60] | supported (not independent: reused test, post-hoc addendum) | 5.7 |
| 13 | C1: Grad-CAM E_norm adds to baselines for LRR | ΔAUROC (base+E_norm − base) | test, 160 eligible, 15 runs | +0.101 | [0.063, 0.146] | supported | 5.8 |
| 14 | C2: Grad-CAM E_norm adds to baselines for SWAP | ΔAUROC (base+E_norm − base) | same | +0.015 | [0.005, 0.026] | supported (small) | 5.8 |
| 15 | C3: E_norm beats E for SWAP | ΔAUROC (Grad-CAM) | same | +0.162 | [0.079, 0.252] | supported | 5.8 |
| 16 | C4: E_norm beats leaf area for SWAP | ΔAUROC | same | +0.009 | [−0.047, 0.063] | **failed** | 5.8 |
| 17 | Same verdicts when a zero random map counts as uniform | C1–C4 | test, 215 images (post-hoc) | C1 +0.104, C2 +0.012, C3 +0.150, C4 −0.009 | C4 [−0.050, 0.033] | descriptive (post-lock sensitivity) | 5.8 |
| 18 | Swap sensitivity is mostly not class-specific | flip rate other-class vs same-class backgrounds | test, 3 architectures × 5 seeds | 36/24/24% vs 32/22/23% | — | descriptive | 5.8 |
| 19 | Leaf-paste lowers swap flips vs base, shape-matched paste and CutMix | paste − X, flip rate (points) | test, 2 architectures × 5 seeds | −12.6, −1.6, −13.7 | upper bounds −10.3, −0.01, −11.3 | supported (locked rule); most of the effect shared with shape-matched paste | 5.8 |
| 20 | Leaf-paste raises leaf-only accuracy vs all three | paste − X (points) | same | +4.2, +3.0, +5.1 | lower bounds 1.9, 1.0, 2.8 | supported (locked rule) | 5.8 |
| 21 | Leaf-paste does not change leaf-removal retention | paste − base, LRR rate | same | −0.3 points | [−2.4, 1.8] | descriptive | 5.8 |
| 22 | The ROAD method order is robust to fill, image set and levels | Kendall τ vs main order | seed-0 Mob/Res | τ = 1 except 0.67 (Res, high levels) | — | descriptive | 5.8, 6 |
| 23 | IG's low rank is a property of its baseline | ROAD and median E_norm, blurred vs mean baseline | seed-0 Mob/Res | ROAD 0.027→0.136, 0.088→0.168 | — | descriptive | 5.8 |
| 24 | C1 replicates on external field data | ΔAUROC LRR (base+E_norm − base) | FieldPlant, 112 eligible, 15 runs | +0.083 | [0.041, 0.133] | supported (P10, locked) | 5.8 |
| 25 | C2 replicates | ΔAUROC SWAP (base+E_norm − base) | same | +0.021 | [0.006, 0.036] | supported (small) | 5.8 |
| 26 | C3 replicates | ΔAUROC SWAP (E_norm − E) | same | +0.275 | [0.171, 0.377] | supported | 5.8 |
| 27 | C4 on external data | ΔAUROC SWAP (E_norm − area) | same | −0.024 | [−0.082, 0.031] | **failed** | 5.8 |
| 28 | Same verdicts when a zero random map counts as uniform | C1–C4 | FieldPlant, 1,184 | C1 +0.073, C2 +0.014, C3 +0.254, C4 −0.017 | C4 [−0.036, 0.003] | descriptive (preregistered secondary) | 5.8 |
| 29 | Accuracy under domain shift | top-1, 27-way / six mapped classes | FieldPlant, 1,213 | 76.9/78.6/80.6% ; 83.1–85.3% | — | descriptive (majority rate 87%) | 5.8 |

## Claims removed in this revision
- "E_norm detects background-dependent predictions" (C4 failed; the LRR target measures retention, not reliance).
- "Leaf-paste is a free and safe change" (replaced by the observed endpoints above).
- "Grad-CAM is the best detector / most faithful method" in general (scoped to three compact CNNs and this ROAD setup).
- Any claim that E or E_norm is a new metric (prior art: Kohlbrenner et al. 2020, Quantus, Jaheen et al. 2026).
- Leaf/box focus is not described as lesion focus.

## Not run
- P09 independent mask audit: protocol in `preregistration_external.md`; not needed for this submission (authors' decision, 2026-12-07).
- Two-coder error analysis from the proposal (sheet and κ script in `error_coding/`, `code/kappa.py`).
