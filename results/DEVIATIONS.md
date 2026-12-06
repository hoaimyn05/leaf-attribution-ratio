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
