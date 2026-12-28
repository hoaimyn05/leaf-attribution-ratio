# Revision change log (PlantDoc paper)

Follows the revision plan for this paper, items P01–P12.
Status: **done** = carried out and in the manuscript; **not run** = protocol written, not carried out. Every endpoint is reported whatever its outcome; deviations are in
`results/DEVIATIONS.md` (items 10–16 belong to this revision).

| ID | Plan item | What was done | Where | Status |
|---|---|---|---|---|
| P01 | Prior art for E / E_norm | E identified as the weighted localisation ratio μ_w of Kohlbrenner et al. (2020), implemented in Quantus; E_norm presented as the standard chance correction (κ-style); log-ratio form of Jaheen et al. (2026) cited. "New metric" claims removed from abstract, intro and conclusion. | Sect. 2, 4.3 | done |
| P02 | Scope of the Proposition | Proposition restated with exact bounds (E ≤ 1/a; E_norm ∈ [−a/(1−a), 1]); monotonicity in a stated only for E_norm > 0 (constant at 0, increasing below 0); added that E_norm is not area-invariant (lower bound depends on a, variance grows as a → 1). Exclusions counted (a > 0.98: 4 of 220 test images; one zero-sum occlusion map of 8,800). | Sect. 4.3 | done |
| P03 | Rename the A3 target | "Background-dependent prediction" renamed **leaf-removal prediction retention (LRR)**, with its limits (sufficiency of the outside-box region, which may contain unannotated leaves; not evidence that the original prediction used the background). | Sect. 5.7 | done |
| P04 | Confounding baselines | Area a, a², logit margin, predicted probability, centre-prior map E_norm, random-initialisation-network Grad-CAM E_norm (model randomisation); logistic baseline with and without Grad-CAM E_norm, fitted on validation and frozen. | Sect. 5.8, Table 5 | done |
| P05 | Statistics fixes | H1 for all eight pairs with Holm (six of eight p_Holm < 1e-5; MobileNet CAM pairs 0.12, 0.34) and the note that the preregistered lowest-pair test favours passing; H5 bootstrap CI 0.08–0.16 vs margin 0.2 (equivalence of two architectures, not of size); H4 pooled Fisher test flagged as anti-conservative; A2 sign test with ties dropped (p = 0.0018) and ties as failures (p = 0.0074); rank-based AUROC; paired bootstrap with one resample across runs. | Sect. 5.2, 5.5, 5.6, 5.7 | done |
| P06 | Manuscript fixes | "Safe change" and "best detector of background-dependent predictions" removed; Grad-CAM recommendation scoped to three compact CNNs and this ROAD setup; leaf/box focus distinguished from lesion focus; error-analysis section removed (two-coder study not performed); limitations rewritten. | Abstract, Sect. 1, 6, 7 | done |
| P07 | Incremental value | Protocol C, C1–C4 (locked before the test split was used). C1 LRR ΔAUROC +0.101 [0.063, 0.146] supported; C2 SWAP +0.015 [0.005, 0.026] supported (small); C3 SWAP E_norm − E +0.162 [0.079, 0.252] supported; **C4 SWAP E_norm − area +0.009 [−0.047, 0.063] not supported**. | Sect. 5.8, Table 5 | done |
| P08 | Background-swap counterfactuals | 8 other-class backgrounds per image (fixed tapes), same-class, sham (own background crop) and blur controls; feathered seam. Descriptive comparison and partial Spearman given area reported. | Sect. 5.8 | done |
| P09 | Independent mask audit set | Protocol in `preregistration_external.md`; needs two human annotators. Not carried out: the authors decided on 2026-12-07 that it is not needed for this submission. | Limitations | not run |
| P10 | External dataset | FieldPlant (Moupojou et al. 2023, Roboflow v11, CC BY 4.0). `PROTOCOL_P10.md` written before the data were opened, one amendment (label names) before any prediction, locked in `LOCK_P10.json` (tag `p10-lock`). 1,213 images, 6 mapped classes, 87% corn leaf blight. 15 frozen checkpoints probed on CUDA. Locked rule: 112 eligible images (37 LRR / 46 SWAP positives per run, above the minimum of 10). C1 +0.083 [0.041, 0.133] replicated; C2 +0.021 [0.006, 0.036] replicated; C3 +0.275 [0.171, 0.377] replicated; **C4 −0.024 [−0.082, 0.031] fails again**. Zero random map as uniform (n = 1,184): same verdicts (C4 −0.017 [−0.036, 0.003]). Accuracy 76.9/78.6/80.6% (below the 87% majority rate), 83.1–85.3% over the six mapped classes. | Abstract, Sect. 5.8, 6, 7 | done |
| P11 | Leaf-paste vs matched augmentation | Shape-matched paste and CutMix trained (2 architectures × 5 seeds each). Both locked rules met: swap flips paste − base −12.6 [−14.6, −10.3], − shape-matched −1.6 [−3.2, −0.01], − CutMix −13.7 [−15.9, −11.3] points; leaf-only accuracy +4.2 [1.9, 6.6], +3.0 [1.0, 5.3], +5.1 [2.8, 7.5]. Reported caveat: the shape-matched paste removes most of the swap advantage (it comes from training on composites), accuracy differences are within CIs, LRR unchanged vs base (−0.3 [−2.4, 1.8]). | Sect. 5.8, Table 6 | done |
| P12 | ROAD sensitivity | Seed-0 MobileNetV3-S and ResNet-18: method order unchanged (τ = 1) for mean fill, all images, low levels; τ = 0.67 at high levels on ResNet-18 (IG/occlusion swap). Random map ≈ 0. IG with a blurred baseline: ROAD 0.027→0.136 and 0.088→0.168, median E_norm 0.10→0.44 and 0.28→0.55, so the low rank of IG is a baseline property. Grad-CAM claim scoped to these models and setup. | Sect. 5.8, 6 | done |

## Process evidence
- `PROTOCOL_C.md`, frozen fits, background bank and tapes hashed in `LOCK.json`
  (locked_at 2026-12-05T05:03:43+07:00); git tag `protocol-c-lock` (commit of 2026-12-05 05:03), made before any
  protocol-C quantity was computed on the test split.
- The test split had been used for H1–H5 and A1–A4, so protocol C is held out from fitting but not
  fresh data. This is stated in the paper.
- Deviation 14: under the locked eligibility rule protocol C uses 160 of 220 test images (random-network
  Grad-CAM undefined for some ResNet-18 images). A post-lock sensitivity analysis (215 images) gives the
  same four verdicts and is labelled exploratory.
- P10: `PROTOCOL_P10.md` (commit of 2026-12-07 01:10), amendment 1 (01:12), lock (01:13, tag `p10-lock`,
  locked_at 2026-12-07T01:13:51+07:00), all before the first FieldPlant prediction. Results:
  `results/analysis/protocolC_ext.json`, `protocolC_ext_sens.json`, `P10_secondary.json`.
- Layout for P10 (15-page limit): Table 1 moved to Sect. 4.5, Figs. 1–2 reduced, text tightened and
  venue names abbreviated in the references; no result was removed.
- All training and probing ran on CUDA (RTX 4060 Laptop); device recorded in every manifest/log.

## Second revision: lecturer feedback (2026-12-08)
Feedback file: `Cac_diem_can_sua_bai_Leaf_Attribution_Ratio.docx` (21 points, 4 suggested experiments).

| Point | Change |
|---|---|
| 1, 2 | Abstract: no confidence intervals or negative numbers, fewer figures |
| 3 | Keywords separated by commas |
| 4, 21 | No semicolons and no dash ranges in prose ("62 to 69%"); generators changed (`make_tables*.py`) |
| 5 | Contributions as Table 1 plus an explanatory paragraph |
| 6, 7, 11, 19 | Preprints removed: Noyan and Hughes (PlantVillage now cited via Mohanty), Jaheen, Captum (named with version 0.9.0 in the text) |
| 8 | Related Work without run-in headers, comparison table (Table 2) |
| 9 | Data: year and reason for PlantDoc, FieldPlant description (5,170 images, 8,629 boxes, 27 classes) |
| 10 | Pipeline figure (Fig. 1, TikZ, after the lecturer's draft) at the start of Method |
| 12 | Results opens with a lead sentence, verdict table, and a paragraph under it |
| 13 | Short subsection titles without questions, no run-in headers anywhere |
| 14 | Figures and tables are not grammatical subjects |
| 15, 16 | Verdict table without negative numbers (direction words), caption of 2 lines, abbreviations moved to the text |
| 17 | Discussion in four paragraphs: main result, implications for practice, robustness checks, threats to validity and limitations |
| 18 | Data availability added with the GitHub and Hugging Face links. Funding line not added (authors' decision, 2026-12-08) |
| 20 | Volume numbers in plain type (`splncs04nb.bst`, a copy of splncs04 with `embolden` disabled) |

Layout (15 pages): ROAD scores merged into the E table, the matched-control table (former Table 6) removed (its contrasts stay in the text), the three non-Grad-CAM E_norm rows removed from the protocol C table, ROAD sensitivity moved into the Discussion, figures reduced. No result changed.

### Lecturer's extra experiments (2026-12-08)

| # | Experiment | Status |
|---|---|---|
| 1 | Two-coder error analysis and mask audit | Not run (needs human coders). Stated as not run in the threats paragraph |
| 2 | Five-fold cross-validation on PlantDoc | Not run |
| 3 | FieldPlant without corn leaf blight | Done, exploratory (`code/ext_by_class.py`, `results/analysis/P10_by_class.json`), no model run. 161 images, accuracy 21 to 26%. Locked rule leaves 49 images with too few positives. With a zero random map counted as uniform (156 images): C1 and C3 hold, C4 fails again, C2 no longer supported. One sentence added to the robustness paragraph of the Discussion |
| 4 | Lesion masks for about 100 images | Not run (needs manual drawing) |

Layout: the E/ROAD table is scaled to the text width (it was 41 pt too wide), one overfull line in A4 reworded, the leaf-paste sentence in the robustness paragraph shortened. Still 15 pages.

## Camera-ready revision after acceptance (reviewers' minor revision, 2026-12-28/29)

Point-by-point answers are in `paper/RESPONSE_TO_REVIEWERS.md`. The supplement is `SUPPLEMENT.md` (built by `code/make_supplement.py`). The new analyses are exploratory (`results/DEVIATIONS.md` item 18).

| Request | What was done | Where |
|---|---|---|
| Full definition of E and E_norm | Domain, uniform map, union of overlapping boxes, full-frame and zero maps, worked example at a = 0.59 | Sect. 4.3 |
| Exclusions by class, model and method | 60 of 220 test and 1,101 of 1,213 FieldPlant images, by reason, architecture and class | Sect. 5.7, Table 3, Supplement S4 |
| Timeline, grouped split, FieldPlant audit | Lock dates; near-duplicate grouping; FieldPlant filtering counts and class table | Sect. 3, 4.5, Table 3, Supplement S8 |
| Causal isolation and retention against accuracy | Box composites named as a limit; retention, confidence and accuracy reported separately; no lesion-localisation reading | Sect. 5.6, 6, Supplement S6 |
| Robust statistics | Two-level bootstrap and class-weighted AUROC | Sect. 6, Supplement S5 |
| Leaf-paste ablation | Matched settings; leaf skill separated from background reliance; unmodified FieldPlant accuracy; per-class recall and confusion | Sect. 5.7, Supplement S7 |
| Reproducibility and figures | Pointers to identifiers and settings; deviations named; new Fig. 2 with a high-E_norm image that flips | Sect. 5, 6, Supplement S9 |
| Modest analytical contribution; H3 threshold | Stated in Sect. 1; reason for keeping 0.3 in Sect. 5.3 | Sect. 1, 5.3 |
| Summary table of verdicts | Table 4 with all 13 verdicts and a practical reading; H1 to H5 details moved to Supplement Table S1 | Sect. 5 |
| Data counts, data table, Fig. 1, notation, conclusion | 2,552 against 2,536 in the abstract; Table 3; larger Fig. 1 font; abbreviations defined at first use; practical implications without deployment claims | Abstract, Sect. 3, 4, 7 |
| Page limit | Fig. H4, the shortcut table and the verdict-rule table moved to the supplement; still 15 pages | |
