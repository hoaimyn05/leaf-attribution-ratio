"""P10: prepare the FieldPlant external set (PROTOCOL_P10.md). Usage: python -I ext_prep.py <zip>
Extracts the Roboflow Pascal VOC export to data/external/fieldplant, applies the locked class mapping
and inclusion rules, de-duplicates against PlantDoc, and writes the same cache format as PlantDoc:
data/cache_ext/{imgs256,masks256}.npy and results/data_audit_ext/{index.csv,summary.json}."""
import json
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "data", "external", "fieldplant")
CACHE = os.path.join(ROOT, "data", "cache_ext")
AUD = os.path.join(ROOT, "results", "data_audit_ext")
S = 256
MAP = {"corn_leaf_blight": "Corn leaf blight", "corn_rust_leaf": "Corn rust leaf", "corn_gray_leaf_spot": "Corn Gray leaf spot",
       "tomato_healthy": "Tomato leaf", "tomato_leaf_mosaic_virus": "Tomato leaf mosaic virus",
       "tomato_leaf_yellow_virus": "Tomato leaf yellow virus"}   # Amendment 1 of PROTOCOL_P10.md


def key(name):
    return name.strip().replace(" ", "_").lower()


def dhash(img, n=8):   # identical to build_splits.py
    g = img.convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


if not os.path.isdir(DST) or not os.listdir(DST):
    os.makedirs(DST, exist_ok=True)
    with zipfile.ZipFile(sys.argv[1]) as z:
        for n in z.namelist():
            p = os.path.normpath(os.path.join(DST, n))
            assert p.startswith(os.path.normpath(DST)), n   # no path escape
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".xml", ".txt", ".md")):
                z.extract(n, DST)
os.makedirs(CACHE, exist_ok=True)
os.makedirs(AUD, exist_ok=True)
classes = json.load(open(os.path.join(ROOT, "results", "data_audit", "classes.json")))

xmls = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(DST) for f in fs if f.lower().endswith(".xml"))
cnt = {"xml_files": len(xmls), "no_box": 0, "multi_label": 0, "unmapped": 0, "missing_image": 0}
label_counts = {}
rows = []
for x in xmls:
    r = ET.parse(x).getroot()
    objs = r.findall("object")
    labs = sorted({key(o.findtext("name")) for o in objs})
    for l in labs:
        label_counts[l] = label_counts.get(l, 0) + 1
    if not objs:
        cnt["no_box"] += 1; continue
    if len(labs) > 1:
        cnt["multi_label"] += 1; continue
    if labs[0] not in MAP:
        cnt["unmapped"] += 1; continue
    img = os.path.join(os.path.dirname(x), r.findtext("filename"))
    if not os.path.exists(img):
        cnt["missing_image"] += 1; continue
    W0, H0 = float(r.findtext("size/width")), float(r.findtext("size/height"))
    boxes = [[float(o.findtext(f"bndbox/{t}")) for t in ("xmin", "ymin", "xmax", "ymax")] for o in objs]
    rows.append({"path": os.path.relpath(img, ROOT).replace(os.sep, "/"), "fp_label": labs[0], "label": MAP[labs[0]],
                 "W_xml": W0, "H_xml": H0, "n_boxes": len(boxes), "boxes": json.dumps(boxes)})
df = pd.DataFrame(rows)

# PlantDoc hashes (all splits)
pd_idx = pd.read_csv(os.path.join(ROOT, "results", "data_audit", "index_raw.csv"))
Hp = np.unpackbits(np.stack([dhash(Image.open(os.path.join(ROOT, p))) for p in pd_idx.path]), axis=1)
imgs, masks, hashes, W, H = [], [], [], [], []
for _, r in df.iterrows():
    im = Image.open(os.path.join(ROOT, r.path)).convert("RGB")
    W.append(im.width); H.append(im.height)
    hashes.append(dhash(im))
    imgs.append(np.asarray(im.resize((S, S), Image.BILINEAR)))
    m = np.zeros((S, S), np.uint8)
    for x1, y1, x2, y2 in json.loads(r.boxes):   # boxes in XML coordinates -> scale by XML size
        a, b = int(np.floor(x1 / r.W_xml * S)), int(np.ceil(x2 / r.W_xml * S))
        c, d = int(np.floor(y1 / r.H_xml * S)), int(np.ceil(y2 / r.H_xml * S))
        m[max(c, 0):d, max(a, 0):b] = 1
    masks.append(m)
df["W"], df["H"] = W, H
df["size_mismatch"] = (df.W != df.W_xml) | (df.H != df.H_xml)
He = np.unpackbits(np.stack(hashes), axis=1)
d_pd = (He[:, None, :] != Hp[None, :, :]).sum(-1).min(1)
df["dup_of_plantdoc"] = d_pd <= 4
keep_first = np.ones(len(df), bool)
dist = (He[:, None, :] != He[None, :, :]).sum(-1)
for i in range(len(df)):
    if keep_first[i]:
        later = np.flatnonzero(dist[i, i + 1:] <= 4) + i + 1
        keep_first[later] = False
df["dup_within"] = ~keep_first
df["leaf_frac"] = [m.mean() for m in masks]
keep = (~df.dup_of_plantdoc) & keep_first
cnt.update({"mapped_images": int(len(df)), "dup_of_plantdoc": int(df.dup_of_plantdoc.sum()),
            "dup_within_dropped": int((~keep_first).sum()), "size_mismatch_rescaled": int(df.size_mismatch.sum())})
df = df[keep].reset_index(drop=True)
imgs = np.stack([imgs[i] for i in np.flatnonzero(keep)])
masks = np.stack([masks[i] for i in np.flatnonzero(keep)])
df["role"] = "ext"
df["y"] = df.label.map({c: i for i, c in enumerate(classes)})
assert df.y.notna().all()
np.save(os.path.join(CACHE, "imgs256.npy"), imgs)
np.save(os.path.join(CACHE, "masks256.npy"), masks)
df.to_csv(os.path.join(AUD, "index.csv"), index=False)
cnt.update({"final_images": int(len(df)), "per_class": df.label.value_counts().to_dict(),
            "leaf_frac_median": float(df.leaf_frac.median()), "fieldplant_label_image_counts": label_counts})
json.dump(cnt, open(os.path.join(AUD, "summary.json"), "w"), indent=1)
print(json.dumps(cnt, indent=1))
