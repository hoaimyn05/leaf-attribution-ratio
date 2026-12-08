# Leaf Attribution Ratio and Background Shortcuts in Compact Plant Disease Classifiers

Code, preregistration files, locked protocols and per-image results for the paper
*Leaf Attribution Ratio and Background Shortcuts in Compact Plant Disease Classifiers Trained on Field Images*
(Hoai My Nguyen, Thu Le; FPT University).

| Resource | Link |
|---|---|
| Code and results (this repository) | https://github.com/hoaimyn05/leaf-attribution-ratio |
| Audited images, leaf boxes and splits | https://huggingface.co/datasets/hoimy935/leaf-attribution-ratio-data |
| Trained checkpoints (80 runs) | https://huggingface.co/hoimy935/leaf-attribution-ratio-models |

## What was frozen, and when

The analyses were fixed before the data they test were opened. Each lock file stores the SHA-256 hash of every file it covers, and a git tag marks the commit.

| Stage | Files | Lock | Git tag |
|---|---|---|---|
| Hypotheses H1 to H5 | `PREREGISTRATION.md` | `PREREGISTRATION.lock` | |
| Shortcut tests A1 to A4 | `PREREGISTRATION_ADDENDUM.md` | `PREREGISTRATION_ADDENDUM.lock` | |
| Protocol C (counterfactual validation, augmentation controls, ROAD sensitivity) | `PROTOCOL_C.md` and the scripts listed in the lock | `LOCK.json` | `protocol-c-lock` |
| External validation on FieldPlant | `PROTOCOL_P10.md`, `preregistration_external.md` and the scripts listed in the lock | `LOCK_P10.json` | `p10-lock` |

To check a lock, recompute the hashes:

```
python -c "import json,hashlib; d=json.load(open('LOCK_P10.json')); [print(hashlib.sha256(open(f,'rb').read()).hexdigest()==h, f) for f,h in d['sha256'].items()]"
```

All files in `LOCK_P10.json` match. In `LOCK.json`, one file differs: `code/analyze_c.py`, to which an opt-in switch was added after the test split was opened (`SENS=1`, the post-lock sensitivity analysis of deviation 14). With the switch unset the code path is the locked one. The locked version is at tag `protocol-c-lock` (`git diff protocol-c-lock HEAD -- code/analyze_c.py`).

Departures from the preregistered plans are listed in `results/DEVIATIONS.md` and `REVISION_CHANGELOG.md`. `CLAIM_EVIDENCE.md` maps each claim in the paper to the file that supports it.

## Layout

| Path | Content |
|---|---|
| `code/` | All scripts (run from `code/`) |
| `results/data_audit/` | PlantDoc audit: counts, duplicate checks, per-image index with leaf boxes and the train/val/test split |
| `results/data_audit_ext/` | FieldPlant index: class mapping, boxes and the 1,213 images used |
| `results/runs/<condition>_<model>_s<seed>/` | Manifest (device, accuracy, training log) and per-image results. Checkpoints (`best.pt`) are on Hugging Face |
| `results/analysis/` | All statistics reported in the paper (`results.json`, `addendum.json`, `protocolC_*.json`, `P10_secondary.json`) |
| `results/DEVIATIONS.md` | Deviations from the preregistration |
| `error_coding/` | Coding sheet for the preregistered two-coder error analysis (not run) |

## Data

PlantDoc: original object-detection release by Singh et al. (2020),
https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset, commit `4730a23`, CC BY 4.0.
FieldPlant: Moupojou et al. (2023), Roboflow export v11, CC BY 4.0.
Copies of the images used, with the audit metadata, are in the Hugging Face dataset above.
Both datasets keep their CC BY 4.0 licence. Cite the original papers when you use them.

## Reproduce (Python 3.10, CUDA GPU)

```
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install captum grad-cam pandas scipy matplotlib scikit-learn lxml pillow tqdm
cd data; git clone --no-checkout https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git det; cd ..
.venv\Scripts\python code\extract_repo.py data\det data\plantdoc_det
cd code
..\.venv\Scripts\python audit_data.py
..\.venv\Scripts\python build_splits.py
# for cond in base paste, model in mobilenet_v3_small resnet18, seed in 0..4:
..\.venv\Scripts\python train.py <model> <seed> <cond>
..\.venv\Scripts\python run_attrib.py <model> <seed> <cond>
..\.venv\Scripts\python check_imputer.py
..\.venv\Scripts\python analyze.py
..\.venv\Scripts\python figures.py
..\.venv\Scripts\python make_tables.py
# addendum: train <model> <seed> {leafrm,bgrm,geom} for mobilenet_v3_small and resnet18,
# and base/paste for efficientnet_b0 (+ run_attrib.py); then for every model:
..\.venv\Scripts\python eval_ablate.py <model>
..\.venv\Scripts\python analyze_addendum.py
..\.venv\Scripts\python make_tables_addendum.py
# protocol C: validation pilot, then confirmation on test
bash probe_queue.sh val base      # then: ..\.venv\Scripts\python analyze_c.py val
# train <model> <seed> shapepaste|cutmix (MobileNetV3-S, ResNet-18), then:
bash probe_queue.sh test base; bash probe_queue.sh test paste mobilenet_v3_small resnet18
..\.venv\Scripts\python roadsens.py <model>
..\.venv\Scripts\python analyze_c.py test; ..\.venv\Scripts\python analyze_p11.py
..\.venv\Scripts\python analyze_roadsens.py; ..\.venv\Scripts\python stats_revision.py
..\.venv\Scripts\python make_tables_c.py
# external validation (FieldPlant, Roboflow export in data/external/fieldplant):
..\.venv\Scripts\python ext_prep.py
bash ext_queue.sh
..\.venv\Scripts\python analyze_c.py ext; ..\.venv\Scripts\python ext_secondary.py
```

To skip training, download the checkpoints from Hugging Face into `results/runs/`.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, from the original authors.
