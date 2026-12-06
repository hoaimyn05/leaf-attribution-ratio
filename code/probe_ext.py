"""P10: run the locked probe.py on the FieldPlant set without changing it.
Usage: python probe_ext.py <model> <seed>. Only the data loader is redirected to the external cache;
the background bank stays the cached PlantDoc training bank (results/probe/bg_bank.npz)."""
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

import common

assert os.path.exists(os.path.join(common.RES, "probe", "bg_bank.npz")), "PlantDoc bank must be cached"


def load_ext():
    df = pd.read_csv(os.path.join(common.RES, "data_audit_ext", "index.csv"))
    imgs = np.load(os.path.join(common.ROOT, "data", "cache_ext", "imgs256.npy"), mmap_mode="r")
    masks = np.load(os.path.join(common.ROOT, "data", "cache_ext", "masks256.npy"), mmap_mode="r")
    classes = json.load(open(os.path.join(common.RES, "data_audit", "classes.json")))
    return df, imgs, masks, classes


common.load_data = load_ext
sys.argv = ["probe.py", sys.argv[1], sys.argv[2], "base", "ext"]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.py"), run_name="__main__")
