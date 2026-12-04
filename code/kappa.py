"""Cohen's kappa between the two coders' error-cause labels (error_coding/coder{1,2}.csv)."""
import json
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from common import RES, ROOT

d = os.path.join(ROOT, "error_coding")
a = pd.read_csv(os.path.join(d, "coder1.csv"))
b = pd.read_csv(os.path.join(d, "coder2.csv"))
assert (a.case == b.case).all()
ok = a.cause.notna() & b.cause.notna() & (a.cause != "") & (b.cause != "")
if ok.sum() < len(a):
    print(f"warning: only {ok.sum()} of {len(a)} cases coded by both")
k = cohen_kappa_score(a.cause[ok], b.cause[ok])
labs = sorted(set(a.cause[ok]) | set(b.cause[ok]))
res = {"n": int(ok.sum()), "kappa": float(k), "agreement": float((a.cause[ok] == b.cause[ok]).mean()),
       "coder1_counts": a.cause[ok].value_counts().to_dict(), "coder2_counts": b.cause[ok].value_counts().to_dict(),
       "labels": labs, "confusion": confusion_matrix(a.cause[ok], b.cause[ok], labels=labs).tolist(),
       "meets_target_0.6": bool(k >= 0.6)}
json.dump(res, open(os.path.join(RES, "analysis", "kappa.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
