"""Audit the original PlantDoc object-detection release and build an image-level index.

Outputs (results/data_audit/):
  index.csv      one row per usable image: split, path, label, W, H, boxes (scaled to real size)
  audit.json     counts reported in the paper
"""
import collections
import json
import os
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = os.path.join(ROOT, "data", "plantdoc_det")
OUT = os.path.join(ROOT, "results", "data_audit")
os.makedirs(OUT, exist_ok=True)

audit = collections.OrderedDict()
rows = []
problems = collections.Counter()
box_label_counts = collections.Counter()
img_label_counts = {"TRAIN": collections.Counter(), "TEST": collections.Counter()}
sizes = []
for split in ["TRAIN", "TEST"]:
    files = sorted(os.listdir(os.path.join(DET, split)))
    jpgs = [f for f in files if not f.lower().endswith(".xml")]
    xmls = {os.path.splitext(f)[0] for f in files if f.lower().endswith(".xml")}
    audit[f"{split}_image_files"] = len(jpgs)
    audit[f"{split}_xml_files"] = len(xmls)
    for f in jpgs:
        stem = os.path.splitext(f)[0]
        ip = os.path.join(DET, split, f)
        if stem not in xmls:
            problems["image_without_xml"] += 1
            continue
        try:
            im = Image.open(ip)
            im.load()
            W, H = im.size
        except Exception:
            problems["unreadable_image"] += 1
            continue
        root = ET.parse(os.path.join(DET, split, stem + ".xml")).getroot()
        sz = root.find("size")
        xw, xh = int(float(sz.find("width").text)), int(float(sz.find("height").text))
        if (xw, xh) != (W, H):
            problems["xml_size_mismatch"] += 1
        sx = W / xw if xw > 0 else 1.0
        sy = H / xh if xh > 0 else 1.0
        if xw <= 0 or xh <= 0:
            problems["xml_size_zero"] += 1
        labels, boxes = [], []
        for ob in root.findall("object"):
            name = ob.find("name").text.strip()
            bb = ob.find("bndbox")
            x1, y1, x2, y2 = (float(bb.find(k).text) for k in ["xmin", "ymin", "xmax", "ymax"])
            x1, x2 = sorted((x1 * sx, x2 * sx))
            y1, y2 = sorted((y1 * sy, y2 * sy))
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                problems["degenerate_box"] += 1
                continue
            labels.append(name)
            boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
            box_label_counts[name] += 1
        if not boxes:
            problems["no_valid_box"] += 1
            continue
        uniq = sorted(set(labels))
        if len(uniq) > 1:
            problems["multi_label_image"] += 1
            continue  # image-level classification needs one label
        lab = uniq[0]
        img_label_counts[split][lab] += 1
        sizes.append((W, H))
        rows.append({"split": split, "path": os.path.relpath(ip, ROOT).replace("\\", "/"),
                     "label": lab, "W": W, "H": H, "n_boxes": len(boxes), "boxes": json.dumps(boxes)})

audit["box_classes_all"] = len(box_label_counts)
audit["boxes_total"] = sum(box_label_counts.values())
audit["problems"] = dict(problems)
audit["usable_images"] = len(rows)
audit["usable_train"] = sum(r["split"] == "TRAIN" for r in rows)
audit["usable_test"] = sum(r["split"] == "TEST" for r in rows)
audit["classes_train"] = len(img_label_counts["TRAIN"])
audit["classes_test"] = len(img_label_counts["TEST"])
audit["per_class"] = {k: [img_label_counts["TRAIN"][k], img_label_counts["TEST"][k]]
                      for k in sorted(set(img_label_counts["TRAIN"]) | set(img_label_counts["TEST"]))}
import statistics as st
ws, hs = [s[0] for s in sizes], [s[1] for s in sizes]
audit["width_median_min_max"] = [st.median(ws), min(ws), max(ws)]
audit["height_median_min_max"] = [st.median(hs), min(hs), max(hs)]

import csv
with open(os.path.join(OUT, "index_raw.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(OUT, "audit.json"), "w") as f:
    json.dump(audit, f, indent=1)
print(json.dumps(audit, indent=1))
