# Leaf Attribution Ratio and Background Shortcuts in Compact Plant Disease Classifiers (PlantDoc)

Research code and results for the TAIMMA 2027 submission described in
`De_cuong_TAIMMA2027_Hoai_My_Nguyen_Plant_Attribution.docx`.

## Layout
| Path | Content |
|---|---|
| `PREREGISTRATION.md`, `.lock` | Hypotheses, thresholds and analysis plan, hashed before training |
| `PREREGISTRATION_ADDENDUM.md`, `.lock` | Shortcut tests A1-A4, hashed before the addendum runs |
| `code/` | All scripts (run from `code/`) |
| `data/det`, `data/cls` | Git clones (no checkout) of the original PlantDoc repositories |
| `data/plantdoc_det` | Exported detection release (images + VOC boxes); `_file_map.csv` maps renamed files |
| `results/data_audit/` | Dataset counts, index, splits |
| `results/runs/<cond>_<model>_s<seed>/` | Checkpoint, manifest (device, accuracy, log), per-image attribution results |
| `results/analysis/results.json` | All preregistered statistics |
| `results/analysis/addendum.json` | Addendum statistics (A1-A4) |
| `results/DEVIATIONS.md` | Deviations from the preregistration |
| `error_coding/` | Sheet for the two human coders (100 misclassified cases) |
| `paper/` | LNCS LaTeX source, figures, compiled PDF |

## Reproduce (Windows, Python 3.10, CUDA GPU)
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
..\.venv\Scripts\python make_coding_sheet.py
# addendum: train <model> <seed> {leafrm,bgrm,geom} for mobilenet_v3_small and resnet18,
# and base/paste for efficientnet_b0 (+ run_attrib.py); then for every model:
..\.venv\Scripts\python eval_ablate.py <model>
..\.venv\Scripts\python analyze_addendum.py
..\.venv\Scripts\python make_tables_addendum.py
# after both coders have filled error_coding\coder1.csv and coder2.csv:
..\.venv\Scripts\python kappa.py
```
