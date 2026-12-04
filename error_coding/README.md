# Error-cause coding (two independent coders)

100 misclassified test predictions (seed-0 baseline models). Open `cases/<case>.png`.
Fill column `cause` in your own CSV with exactly one of:

- `background_resembles_disease`
- `leaf_occluded`
- `classes_too_similar`
- `label_suspected_wrong`
- `other`

Do not look at the other coder's file. Then run `python code/kappa.py`.
