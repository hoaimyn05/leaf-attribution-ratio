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
