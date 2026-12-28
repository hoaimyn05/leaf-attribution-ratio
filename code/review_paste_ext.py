"""Reviewer request (exploratory, post-lock): leaf-paste and matched controls on unmodified images.
For every trained condition (base, paste, shapepaste, cutmix) and seed, predicts the PlantDoc test
split and the FieldPlant set (no ablation), and records accuracy, macro-F1, per-class recall and
the 27x27 confusion matrix (PlantDoc test). Inference only. Device is logged.
Writes results/analysis/review_paste_ext.json."""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from common import DEVICE, RES, ROOT, SEEDS, build_model, load_data, to_input

CONDS = {"mobilenet_v3_small": ["base", "paste", "shapepaste", "cutmix"],
         "resnet18": ["base", "paste", "shapepaste", "cutmix"],
         "efficientnet_b0": ["base", "paste"]}
df, imgs, _, classes = load_data()
te = np.flatnonzero(df.role.to_numpy() == "test")
y_te = df.y.to_numpy()[te]
ext = pd.read_csv(os.path.join(RES, "data_audit_ext", "index.csv"))
ximgs = np.load(os.path.join(ROOT, "data", "cache_ext", "imgs256.npy"), mmap_mode="r")
y_x = ext.y.to_numpy()
mapped = sorted(set(y_x))
blight = classes.index("Corn leaf blight")


def logits(net, arr):
    with torch.no_grad():
        return torch.cat([net(to_input(np.asarray(arr[k:k + 64]))).float().cpu() for k in range(0, len(arr), 64)])


out = {"device": DEVICE, "runs": {}}
I_te = np.asarray(imgs)[te]
for m, conds in CONDS.items():
    for c in conds:
        for s in SEEDS:
            net = build_model(m, len(classes), pretrained=False).to(DEVICE)
            net.load_state_dict(torch.load(os.path.join(RES, "runs", f"{c}_{m}_s{s}", "best.pt"), map_location=DEVICE))
            net.eval()
            pt = logits(net, I_te).argmax(1).numpy()
            Lx = logits(net, ximgs)
            px = Lx.argmax(1).numpy()
            px6 = np.array(mapped)[Lx[:, mapped].argmax(1).numpy()]
            nb = y_x != blight
            out["runs"][f"{c}_{m}_s{s}"] = {
                "test_acc": float((pt == y_te).mean()),
                "test_macro_f1": float(f1_score(y_te, pt, average="macro", labels=range(len(classes)), zero_division=0)),
                "test_recall_per_class": {classes[k]: float((pt[y_te == k] == k).mean()) for k in range(len(classes))},
                "test_confusion": confusion_matrix(y_te, pt, labels=range(len(classes))).tolist(),
                "ext_acc": float((px == y_x).mean()), "ext_acc_mapped6": float((px6 == y_x).mean()),
                "ext_acc_nonblight": float((px[nb] == y_x[nb]).mean()),
                "ext_macro_recall_mapped6": float(np.mean([(px6[y_x == k] == k).mean() for k in mapped])),
                "ext_recall_per_class": {classes[k]: float((px[y_x == k] == k).mean()) for k in mapped}}
            print(c, m, s, {k: round(v, 3) for k, v in out["runs"][f"{c}_{m}_s{s}"].items() if isinstance(v, float)}, flush=True)
summ = {}
for m, conds in CONDS.items():
    for c in conds:
        rs = [out["runs"][f"{c}_{m}_s{s}"] for s in SEEDS]
        summ[f"{c}_{m}"] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
                            for k in ["test_acc", "test_macro_f1", "ext_acc", "ext_acc_mapped6", "ext_acc_nonblight", "ext_macro_recall_mapped6"]}
out["summary_mean_sd"] = summ
json.dump(out, open(os.path.join(RES, "analysis", "review_paste_ext.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
