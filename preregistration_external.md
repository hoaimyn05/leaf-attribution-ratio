# Preregistration — fresh and external validation (P09, P10). NOT YET RUN.

Status 2026-12-05: written and locked with protocol C, but it needs new human annotation and an
external dataset, which this study has not acquired. Nothing here is a result.

## P09 — independent audit set with masks
- 100–200 field images not in the PlantDoc release (or, failing that, PlantDoc images never used in
  this study), de-duplicated against PlantDoc by perceptual hash (Hamming distance <= 4) and by source.
- Two annotators draw leaf masks and, for diseased images only, lesion masks; unannotated leaves are
  marked. Agreement: mask IoU and Cohen's kappa for the "unannotated leaf present" flag.
- Endpoints: box-based vs mask-based E and E_norm (Spearman, and change in LRR/SWAP AUROC);
  lesion-mass share for diseased images. Healthy images get no lesion mask.

## P10 — external field dataset
- A field dataset with documented provenance and licence, with a class mapping to PlantDoc fixed
  before any prediction is made; classes without a counterpart are dropped, not merged.
- Frozen: checkpoints (protocol C runs), score definitions, frozen val fits, eligibility rule and
  background-tape rule. Leaf boxes or masks are required for E/E_norm; if only image labels exist,
  only accuracy endpoints are evaluated.
- Endpoints: C1–C4 of protocol C on the new domain, with paired bootstrap CIs over images.
  New seeds on old images are not external validation.

## Decision
If P09/P10 are not completed, the paper's claims stay limited to the audited PlantDoc split.
