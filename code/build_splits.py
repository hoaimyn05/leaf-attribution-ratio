"""Build final splits and a 256x256 uint8 cache.

* near-duplicate detection (64-bit dHash, Hamming <= 4) between TEST and TRAIN:
  duplicated TEST images are dropped (leakage); TRAIN duplicate groups stay together
  when the validation subset is drawn.
* validation = 10% of TRAIN, stratified by class, fixed seed 0, shared by all runs.
* every image is resized (aspect not kept, 'squash') to 256x256; boxes are scaled
  identically, so the leaf mask is exact in the model's input frame.
* leaf-area fraction (union of boxes) is recorded per image.
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "results", "data_audit")
CACHE = os.path.join(ROOT, "data", "cache")
os.makedirs(CACHE, exist_ok=True)
S = 256

df = pd.read_csv(os.path.join(AUD, "index_raw.csv"))


def dhash(img, n=8):
    g = img.convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


imgs = np.zeros((len(df), S, S, 3), np.uint8)
masks = np.zeros((len(df), S, S), np.uint8)
hashes = []
leaf_frac = []
for i, r in df.iterrows():
    im = Image.open(os.path.join(ROOT, r.path)).convert("RGB")
    hashes.append(dhash(im))
    imgs[i] = np.asarray(im.resize((S, S), Image.BILINEAR))
    m = np.zeros((S, S), np.uint8)
    for x1, y1, x2, y2 in json.loads(r.boxes):
        a, b = int(np.floor(x1 / r.W * S)), int(np.ceil(x2 / r.W * S))
        c, d = int(np.floor(y1 / r.H * S)), int(np.ceil(y2 / r.H * S))
        m[c:d, a:b] = 1
    masks[i] = m
    leaf_frac.append(m.mean())
df["leaf_frac"] = leaf_frac
H = np.unpackbits(np.stack(hashes), axis=1).astype(np.uint8)  # N x 64

# Hamming distances
dist = (H[:, None, :] != H[None, :, :]).sum(-1)
tr = np.where(df.split == "TRAIN")[0]
te = np.where(df.split == "TEST")[0]
dup_test = [j for j in te if (dist[j, tr] <= 4).any()]
df["test_dup_of_train"] = False
df.loc[dup_test, "test_dup_of_train"] = True

# group TRAIN duplicates (union-find)
parent = list(range(len(df)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for a_i, a in enumerate(tr):
    close = tr[a_i + 1:][dist[a, tr[a_i + 1:]] <= 4]
    for b in close:
        parent[find(a)] = find(b)
df["group"] = [find(i) for i in range(len(df))]

# stratified, group-aware validation split
rng = np.random.RandomState(0)
role = np.array(["train"] * len(df), dtype=object)
role[te] = "test"
role[dup_test] = "test_dup_excluded"
trdf = df.iloc[tr]
for lab, sub in trdf.groupby("label"):
    groups = sub.group.unique()
    rng.shuffle(groups)
    n_val = max(1, int(round(0.10 * len(sub))))
    taken = 0
    for g in groups:
        if taken >= n_val:
            break
        idx = sub.index[sub.group == g]
        role[idx] = "val"
        taken += len(idx)
df["role"] = role
classes = sorted(df.label.unique())
df["y"] = df.label.map({c: i for i, c in enumerate(classes)})

np.save(os.path.join(CACHE, "imgs256.npy"), imgs)
np.save(os.path.join(CACHE, "masks256.npy"), masks)
df.to_csv(os.path.join(AUD, "index.csv"), index=False)
with open(os.path.join(AUD, "classes.json"), "w") as f:
    json.dump(classes, f, indent=1)

n_train_dup_pairs = int(((dist[np.ix_(tr, tr)] <= 4).sum() - len(tr)) // 2)
summary = {
    "roles": df.role.value_counts().to_dict(),
    "test_dup_of_train": len(dup_test),
    "train_near_duplicate_pairs": n_train_dup_pairs,
    "leaf_frac_median_all": float(np.median(leaf_frac)),
    "leaf_frac_quartiles_test": [float(q) for q in np.percentile(df.leaf_frac[df.role == "test"], [25, 50, 75])],
    "E_ceiling_median_test (1/leaf_frac)": float(np.median(1 / df.leaf_frac[df.role == "test"])),
    "share_test_leaf_frac_over_0.667 (E ceiling < 1.5)": float((df.leaf_frac[df.role == "test"] > 2 / 3).mean()),
}
with open(os.path.join(AUD, "split_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
