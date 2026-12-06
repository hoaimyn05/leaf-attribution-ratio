# Protocol P10 — external validation on FieldPlant (written before the data were opened)

Written 2026-12-07, after downloading the FieldPlant archive and before opening any image or
annotation file, and before any model has seen a FieldPlant image. It implements P10 of
`preregistration_external.md`. It is locked (hashes in `LOCK_P10.json`, git tag `p10-lock`) before the
first prediction.

## Data
FieldPlant (Moupojou et al., IEEE Access 11:35398–35410, 2023), Roboflow Universe export
`plant-disease-detection/fieldplant`, version 11, Pascal VOC, CC BY 4.0. Field photographs from
plantations, one box per annotated leaf. All of its splits (train/valid/test) are used, because none
was used by any of our models.

## Class mapping (fixed now from the class names alone; no merging of different diseases)
| FieldPlant label | PlantDoc class |
|---|---|
| Corn_Blight | Corn leaf blight |
| Corn_Rust | Corn rust leaf |
| Corn_Cercosporiose (Cercospora leaf spot = gray leaf spot) | Corn Gray leaf spot |
| Tomato_healthy | Tomato leaf |
| Tomato_Mosaic | Tomato leaf mosaic virus |
| Tomato_Mildiou (French "mildiou" of tomato = late blight) | Tomato leaf late blight |

Dropped (no unambiguous PlantDoc counterpart): all cassava/manioc classes; corn healthy (PlantDoc has
no healthy-corn class), smut, streak, stripe, brown spots, chlorotic leaf spot, yellow spots,
yellowing, purple/violet discoloration, insect damage, mildiou (downy mildew); tomato bacterial wilt,
brown spots, leaf curling (could be yellow-leaf-curl virus but is not named as such).

## Image inclusion (same rules as the PlantDoc audit)
- The image label is the label of its boxes; images whose boxes carry more than one FieldPlant label
  are dropped, as are images with no box and images whose label is not in the mapping.
- Near-duplicates (64-bit dHash, Hamming ≤ 4): an image that is a near-duplicate of any PlantDoc image
  (any split) is dropped; within FieldPlant, of a near-duplicate group only the first file in sorted
  path order is kept (removes Roboflow augmentation copies, if any).
- Images and boxes are resized together to 256×256 (aspect not kept), exactly as for PlantDoc.

## Frozen elements
Checkpoints of the 15 baseline runs (MobileNetV3-S, ResNet-18, EfficientNet-B0; seeds 0–4), the
probe code (`probe.py`, run through `probe_ext.py`, which only redirects the data loader), score
definitions, score signs and logistic fits (`protocolC_val_fit.json`), the eligibility rule (a ≤ 0.98
and every score defined in every run), the swap rule (8 other-class background crops from the
PlantDoc training bank, tapes drawn with seed 20261205 per image index; "other class" = any PlantDoc
class other than the mapped label), feathering and blur settings. (Inherited detail: the same-class pool excludes the bank crop whose
PlantDoc index equals the external image's index; it affects only the same-class control.)
Preparation: `code/ext_prep.py` (mapping and inclusion rules above); probing: `code/probe_ext.py`.

## Endpoints
- **Confirmatory:** C1–C4 of protocol C on the FieldPlant set (`analyze_c.py ext`), paired AUROC
  differences averaged over the 15 runs, 95% bootstrap CI over images (2,000 resamples).
  A contrast replicates when its CI lower bound is above 0. Verdicts use the locked eligibility rule.
- **Secondary (reported whatever the outcome):** the same contrasts with an all-zero random-network
  map counted as uniform (deviation 14 sensitivity rule); top-1 accuracy of the 27-way prediction and
  accuracy with the argmax restricted to the mapped classes; LRR rate and mean swap flip rate per
  architecture; AUROC of each single score.
- If a target has fewer than 10 positives per run on average, its contrasts are reported but marked
  underpowered and no verdict is drawn.

## Interpretation fixed in advance
Low accuracy under domain shift is expected and is not a failure of C1–C4: LRR and SWAP are defined
relative to the model's own prediction. A replication of C1 on FieldPlant would support the claim on a
second field dataset; a failure would limit it to PlantDoc. C4 decides, as before, whether E_norm adds
anything to leaf area for background swaps.

## Amendment 1 (2026-12-07, after reading the label strings, before any image was shown to a model)
The class names in the exported XML files differ from the class list shown on the Roboflow page: the
export uses PlantDoc-style names. Applying the mapping above matched only 13 images, all
`tomato_healthy`. What was seen before this amendment: the per-label image counts printed by
`ext_prep.py` (`results/data_audit_ext/summary.json`, first run); no image was viewed and no
prediction was made. The mapping is re-keyed on the export's names with the same rule (only
unambiguous one-to-one counterparts):

| Export label | PlantDoc class |
|---|---|
| corn_leaf_blight | Corn leaf blight |
| corn_rust_leaf | Corn rust leaf |
| corn_gray_leaf_spot | Corn Gray leaf spot |
| tomato_healthy | Tomato leaf |
| tomato_leaf_mosaic_virus | Tomato leaf mosaic virus |
| tomato_leaf_yellow_virus | Tomato leaf yellow virus |

Dropped: `tomato_blight_leaf` (does not say early or late blight; PlantDoc has both), `corn_healthy`
(no PlantDoc counterpart) and every other label. Everything else in this protocol is unchanged. The
class balance is now dominated by corn leaf blight; per-class counts are reported.
