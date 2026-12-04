"""Protocol C probe: per-image scores and counterfactual targets for one run and split.
Usage: python probe.py <model> <seed> <cond> <split: val|test>
Writes results/runs/<cond>_<model>_s<seed>/probe_<split>.csv

Scores (computed on the unmodified image, fp32):
  a (leaf-area fraction), p_pred, margin (top-1 minus top-2 logit),
  {method}_m / _E / _Enorm for Grad-CAM, Grad-CAM++, IG, occlusion,
  center_m / center_Enorm (centred Gaussian map; model-free geometry baseline),
  rand_m / rand_Enorm (Grad-CAM of a randomly initialised network of the same architecture,
  targeted at the trained model's prediction; model-randomisation control).
Targets (relative to the unmodified prediction c):
  lrr: class c retained when the box union is filled with the mean colour (leaf-removal retention),
  for swap conditions diff (8 other-class backgrounds), same (8 same-class backgrounds),
  sham (the image's own largest box-free crop, same pipeline), blur (own background blurred):
  {cond}_flip (fraction of composites whose prediction != c), {cond}_dp (mean drop in p(c)),
  {cond}_dmargin (mean drop in logit(c) - max other logit)."""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import swaplib as S
from attrib_lib import CAM, attribute_all, leaf_stats
from common import DEVICE, METHODS, ablate, build_model, load_data, mask_input, run_dir, set_seed, to_input

model_name, seed, cond, split = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
BS = 16
df, imgs, masks, classes = load_data()
idx, diff, same = S.tapes(split)
crops, _, _ = S.bank()
out = run_dir(model_name, seed, cond)
net = build_model(model_name, len(classes), pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=DEVICE))
net.eval()
for p in net.parameters():
    p.requires_grad_(False)
torch.manual_seed(777)
rnet = build_model(model_name, len(classes), pretrained=False).to(DEVICE).eval()   # randomised control
for p in rnet.parameters():
    p.requires_grad_(False)
set_seed(1000 + seed)
CP = S.center_prior().to(DEVICE)


@torch.no_grad()
def logits(u8):
    return torch.cat([net(to_input(u8[k:k + 64])).float() for k in range(0, len(u8), 64)])


def effects(L, c, L0):
    """L: (n,C) logits of composites for one image; c: original class; L0: original logits."""
    def marg(z):
        o = z.clone()
        o[:, c] = -1e9
        return z[:, c] - o.max(1).values
    p = L.softmax(1)[:, c]
    p0 = L0.softmax(0)[c]
    return ((L.argmax(1) != c).float().mean().item(), (p0 - p).mean().item(),
            (marg(L0[None]) - marg(L)).mean().item())


rows = []
t0 = time.time()
I_all, M_all = np.asarray(imgs)[idx], np.asarray(masks)[idx]
own = [S.largest_free_rect(m) for m in M_all]
for k in range(0, len(idx), BS):
    sl = slice(k, k + BS)
    I, M = I_all[sl], M_all[sl]
    x = to_input(I)
    Mi = mask_input(M).to(DEVICE)
    with torch.no_grad():
        L0 = net(x).float()
    top2 = L0.topk(2, 1).values
    pred = L0.argmax(1)
    rec = {"idx": idx[sl], "y": df.y.to_numpy()[idx[sl]], "pred": pred.cpu().numpy(),
           "p_pred": L0.softmax(1).max(1).values.cpu().numpy(), "margin": (top2[:, 0] - top2[:, 1]).cpu().numpy()}
    maps = attribute_all(net, model_name, x, pred)
    for meth in METHODS:
        m, a, E, En = leaf_stats(maps[meth].float(), Mi)
        rec[f"{meth}_m"], rec[f"{meth}_E"], rec[f"{meth}_Enorm"] = m.cpu().numpy(), E.cpu().numpy(), En.cpu().numpy()
        rec["a"] = a.cpu().numpy()
    m, _, _, En = leaf_stats(CP.expand(len(I), -1, -1).contiguous(), Mi)
    rec["center_m"], rec["center_Enorm"] = m.cpu().numpy(), En.cpu().numpy()
    cam = CAM(rnet, model_name)
    m, _, _, En = leaf_stats(cam(x, pred).detach().float(), Mi)
    cam.remove()
    rec["rand_m"], rec["rand_Enorm"] = m.cpu().numpy(), En.cpu().numpy()
    # leaf-removal retention
    Lr = logits(ablate(I, M, "leafrm"))
    rec["lrr"] = (Lr.argmax(1) == pred).cpu().numpy()
    rec["p_leafrm_c"] = Lr.softmax(1).gather(1, pred[:, None])[:, 0].cpu().numpy()
    rec["pred_bgrm"] = logits(ablate(I, M, "bgrm")).argmax(1).cpu().numpy()   # leaf-only input (P11)
    # counterfactual backgrounds
    for name in ["diff", "same", "sham", "blur"]:
        fl, dp, dm = [], [], []
        for j in range(len(I)):
            g = k + j
            if name in ("diff", "same"):
                ids = (diff if name == "diff" else same)[g]
                if (ids < 0).any():
                    fl.append(np.nan); dp.append(np.nan); dm.append(np.nan)
                    continue
                bg = crops[ids]
            elif name == "sham":
                if own[g] is None:
                    fl.append(np.nan); dp.append(np.nan); dm.append(np.nan)
                    continue
                bg = S.crop_resize(I[j], own[g])[None]
            else:
                bg = S.blurred(I[j:j + 1])
            comp = S.composite(np.repeat(I[j:j + 1], len(bg), 0), np.repeat(M[j:j + 1], len(bg), 0), bg)
            e = effects(logits(comp), int(pred[j]), L0[j])
            fl.append(e[0]); dp.append(e[1]); dm.append(e[2])
        rec[f"{name}_flip"], rec[f"{name}_dp"], rec[f"{name}_dmargin"] = fl, dp, dm
    rows.append(pd.DataFrame(rec))
    print(f"probe {split} {cond} {model_name} s{seed}: {k + len(I)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)

res = pd.concat(rows, ignore_index=True)
res["correct"] = res.y == res.pred
res.to_csv(os.path.join(out, f"probe_{split}.csv"), index=False)
print(f"DONE probe {split} {cond} {model_name} s{seed} acc {res.correct.mean():.3f} {time.time() - t0:.0f}s device {DEVICE}", flush=True)
