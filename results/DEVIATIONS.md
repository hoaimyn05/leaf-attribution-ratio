# Deviations from PREREGISTRATION.md (sha256 3bab5628…)

1. **Accuracy source.** Test accuracy in the analysis is computed from the fp32 forward pass used for
   attribution (`per_image.csv`), not from the fp16 (autocast) evaluation at the end of training
   (`manifest.json`). The two differ by at most one test image per run (e.g. base MobileNetV3-S seed 0:
   0.555 vs 0.559). fp32 is used everywhere so that "correct" in the E analyses and in the accuracy
   table refer to the same predictions. Both are released.
2. **Undefined E.** One occlusion map (one image, one run) had zero positive mass, so E is undefined;
   it is excluded as the preregistration specifies. No Grad-CAM, Grad-CAM++ or IG map was undefined.
3. **Implementation fixes, no change in definition.** Quartiles use ordinal ranks (scipy's
   `method="ordinal"`; ties broken by order) because `"first"` does not exist in scipy; images with
   undefined E or E_norm are dropped before forming quartiles.
4. **H4 Fisher test.** Pooling correctness over 8 pairs × 5 seeds counts each image 40 times, so the
   pooled Fisher p-value treats dependent observations as independent and is anti-conservative.
   It is reported as preregistered; the bootstrap CI over images is the better uncertainty estimate.
5. **Exploratory analyses added after seeing results** (labelled as such in the paper): Spearman
   correlation of E and E_norm with leaf area; H4 gap within leaf-area halves; logistic regression of
   correctness on standardised E_norm and leaf area; count of seed×method cells where leaf-paste raised E.
6. **Compute.** The proposal planned Kaggle/Colab; all runs used the local RTX 4060 Laptop GPU
   (device recorded in every manifest).
7. **Error-cause coding by two human coders was not carried out by the analysis.** The sheet
   (`error_coding/`) and the kappa script are ready; the paper marks this part as pending.
8. **Addendum (A1-A4) written after the main results were known.** `PREREGISTRATION_ADDENDUM.md`
   was written and hashed (`.lock`) after H1-H5 had been analysed but before any addendum run was
   trained or evaluated. It is reported as a separate, labelled section of the paper. Its design
   choices (ImageNet-mean fill colour for removed pixels; white-on-black boxes as the geometry
   control; "background-dependent" = predicted class unchanged when the box union is filled) were
   fixed in the addendum before the runs.
9. **EfficientNet-B0 attribution rerun.** The first attribution job for EfficientNet-B0 ran while
   three training jobs filled GPU memory and made no visible progress after 47 minutes; it was
   stopped and restarted once memory was free (`code/attrib_queue3.sh`). No output had been written,
   so nothing was discarded. Device unchanged (cuda).
10. **Revision (2026-12-05), protocol C.** Following the revision plan (items P01–P12), `PROTOCOL_C.md`
    was written after a validation-split pilot and locked (`LOCK.json`, git tag `protocol-c-lock`)
    before any protocol-C quantity was computed on the test split. The test images were already used
    for H1–H5 and A1–A4, so protocol C is held out from fitting but is not fresh-data confirmation.
11. **Protocol C run order.** The first test-split probe of EfficientNet-B0 ran while GPU memory was
    full (two training jobs plus an unrelated process) and was stopped before writing output; it was
    rerun after training (`code/chainC.sh`). No output was discarded and nothing in the analysis changed.
12. **Reporting changes from the revision plan (no threshold changed).** H1 is additionally reported
    for all eight pairs with Holm correction; H5 is additionally reported with a bootstrap CI against
    the 0.2 margin; the H4 pooled Fisher test is flagged as anti-conservative; the A2 sign test is
    reported with ties dropped and with ties counted as failures; the A3 target is renamed
    "leaf-removal prediction retention" and its interpretation narrowed. The proposal's two-coder
    error analysis was not performed; the paper no longer has a section on it.
13. **Session interruption (2026-12-05/06).** The machine session ended while P11 training and the
    protocol-C probes were running. `cutmix_resnet18_s3` (partial checkpoint, no manifest) and
    `cutmix_resnet18_s4` (not started) were retrained from scratch with the same seeds and recipe; the
    remaining probes and ROAD-sensitivity runs were started afresh. Completed runs were kept as they were.
14. **Protocol C eligibility smaller than expected (found after unblinding the test split).** The locked
    rule drops an image from every run if any score is undefined in any run. The random-initialisation
    Grad-CAM baseline (`rand_Enorm`) gives an all-zero map for 38–44 test images in each ResNet-18 run
    (zero map after ReLU, so `E_norm` is undefined), which the pilot on the validation split did not
    reveal as a large loss. The confirmatory analysis therefore uses 160 of 220 test images, as locked.
    A post-lock sensitivity analysis (`SENS=1 python analyze_c.py test`, output
    `protocolC_test_sens.json`) sets an all-zero random map to `E_norm = 0` (a uniform map, which has
    `E_norm = 0` by definition), leaving 216 eligible images; it is labelled exploratory in the paper.
    The confirmatory verdicts are taken only from the locked analysis.
15. **P10 external validation (2026-12-07): class-mapping amendment before prediction.** `PROTOCOL_P10.md`
    was committed (2026-12-07 01:10) before the FieldPlant archive was opened. Its class mapping was keyed on the
    class names shown on the Roboflow page, but the exported XML files use PlantDoc-style names, so it
    matched only 13 images. After seeing the per-label image counts (no image viewed, no prediction),
    the mapping was re-keyed on the export's names with the same one-to-one rule (Amendment 1,
    committed 01:12); `tomato_blight_leaf` was dropped as ambiguous. P10 was then locked (`LOCK_P10.json`, tag
    `p10-lock`, 01:13) before any FieldPlant image was passed to a model. Final set: 1,213 images in
    6 classes, 87% corn leaf blight.
16. **P10 run order.** The 15 FieldPlant probes were run by one queue (`ext_queue.sh`) plus, for a
    time, a second worker on EfficientNet-B0 in reverse order; the second worker was stopped after its
    first run (s4) because parallel runs on the shared GPU were slower than serial ones. The main
    queue then stopped when Windows could not start new processes (`fork: Resource temporarily
    unavailable`) before EfficientNet-B0 s2 and s3; these two were run when the queue was restarted.
    No run was repeated or discarded, and no code or setting changed. Device: CUDA throughout.
17. **FieldPlant without corn leaf blight (exploratory, post-lock).** At the lecturer's request the
    protocol C contrasts were recomputed on the 161 FieldPlant images outside corn leaf blight with
    the frozen validation fits and signs (`code/ext_by_class.py`). Not part of `LOCK_P10.json`; no
    model was run and no locked file changed. Under the locked eligibility rule only 49 images remain
    (as few as 4 LRR positives in a run, below the locked minimum of 10), so the uniform rule is
    reported (156 images).
18. **Reviewer analyses for the camera-ready version (exploratory, post-lock, 2026-12-28/29).** After
    acceptance with minor revision, the following were added at the reviewers' request. No locked file,
    rule, threshold or verdict changed.
    - `code/review_stats.py`: exclusion counts by reason, architecture and class; the C1 to C4
      contrasts with a two-level bootstrap (seeds within architecture, then images, B = 2000) and
      with a class-weighted AUROC (weight 1/n_class, B = 500); leaf-removal retention reported
      separately from confidence. With class weighting, C2 loses support on both data sets
      (PlantDoc +0.012 [−0.000, +0.028], FieldPlant +0.022 [−0.005, +0.048]); all other verdicts are unchanged.
    - `code/review_paste_ext.py`: inference only, on CUDA, of every leaf-paste, shape-matched paste
      and CutMix checkpoint on the PlantDoc test split and on unmodified FieldPlant images
      (accuracy, macro-F1, per-class recall, confusion matrices). Leaf-paste changes FieldPlant
      accuracy by at most 1.1 points.
    - `code/review_fig_cases.py`: Fig. 2 of the paper (three ResNet-18 seed-0 examples); the
      recomputed swap flips match the stored values.
    - The preregistered mask audit (item P09) and the two-coder error analysis (item 7) remain not
      run and are now named as deviations in the paper itself.
