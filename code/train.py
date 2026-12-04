"""Fine-tune one model. Usage: python train.py <model> <seed> <cond>
cond: base | paste | leafrm | bgrm | geom | shapepaste | cutmix
  shapepaste (protocol C, P11): like paste, but the kept region is the box mask of another random
    training image, so compositing is matched while the kept region is not leaf-aligned.
  cutmix (protocol C, P11): CutMix (Yun et al. 2019), p=0.5 per batch, Beta(1,1), mixed labels."""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T

from common import (DEVICE, MEAN, STD, build_model, load_data, run_dir, set_seed, to_input)

model_name, seed, cond = sys.argv[1], int(sys.argv[2]), sys.argv[3]
EPOCHS, BS, LR, WD = 30, 32, 5e-4, 1e-4

df, imgs, masks, classes = load_data()
tr = df.index[df.role == "train"].to_numpy()
va = df.index[df.role == "val"].to_numpy()
te = df.index[df.role == "test"].to_numpy()
y_all = df.y.to_numpy()
imgs_np = np.asarray(imgs)  # load into RAM
masks_np = np.asarray(masks)
if cond in ("leafrm", "bgrm", "geom"):  # addendum A: same treatment for train, val and test
    from common import ablate
    imgs_np = ablate(imgs_np, masks_np, cond)


def background_pool():
    """Largest box-free rectangle per training image (32x32 grid), >=15% area, resized to 256."""
    G = 32
    pool = []
    for i in tr:
        free = 1 - torch.nn.functional.adaptive_max_pool2d(
            torch.as_tensor(masks_np[i]).float()[None, None], G)[0, 0].numpy().astype(np.uint8)
        # maximal rectangle in a binary matrix (histogram method)
        h = np.zeros(G, int)
        best = (0, None)
        for r in range(G):
            h = np.where(free[r] == 1, h + 1, 0)
            stack = []
            for c in range(G + 1):
                cur = h[c] if c < G else 0
                start = c
                while stack and stack[-1][1] >= cur:
                    s, hh = stack.pop()
                    area = hh * (c - s)
                    if area > best[0]:
                        best = (area, (r - hh + 1, s, r + 1, c))
                    start = s
                stack.append((start, cur))
        if best[0] >= 0.15 * G * G:
            r0, c0, r1, c1 = best[1]
            k = 256 // G
            crop = torch.as_tensor(imgs_np[i, r0 * k:r1 * k, c0 * k:c1 * k]).permute(2, 0, 1)
            crop = T.functional.resize(crop, [256, 256], antialias=True)
            pool.append(crop.permute(1, 2, 0).numpy())
    return np.stack(pool)


aug = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True),
                 T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2)])


def make_batch(idx, rng, pool):
    xs = []
    for i in idx:
        im = imgs_np[i]
        if pool is not None and rng.rand() < 0.5:
            bg = pool[rng.randint(len(pool))]
            m = masks_np[i if cond == "paste" else tr[rng.randint(len(tr))]][..., None]
            im = (m * im + (1 - m) * bg).astype(np.uint8)
        x = torch.as_tensor(im).permute(2, 0, 1)
        xs.append(aug(x))
    x = torch.stack(xs).to(DEVICE).float() / 255.0
    return (x - MEAN.to(DEVICE)) / STD.to(DEVICE), torch.as_tensor(y_all[idx]).to(DEVICE)


@torch.no_grad()
def evaluate(model, idx, bs=128):
    model.eval()
    preds, probs = [], []
    for k in range(0, len(idx), bs):
        b = idx[k:k + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out = model(to_input(imgs_np[b]))
        p = out.float().softmax(1)
        preds.append(p.argmax(1).cpu())
        probs.append(p.cpu())
    preds = torch.cat(preds).numpy()
    return (preds == y_all[idx]).mean(), preds, torch.cat(probs).numpy()


def main():
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = run_dir(model_name, seed, cond)
    rng = np.random.RandomState(seed)
    pool = background_pool() if cond in ("paste", "shapepaste") else None
    model = build_model(model_name, len(classes)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps_per_epoch = math.ceil(len(tr) / BS)
    total = EPOCHS * steps_per_epoch
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    log, best = [], (-1, -1)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for k in range(0, len(perm), BS):
            x, y = make_batch(perm[k:k + BS], rng, pool)
            lam, y2 = 1.0, y
            if cond == "cutmix" and rng.rand() < 0.5:
                lam = rng.beta(1.0, 1.0)
                j = torch.as_tensor(rng.permutation(len(y))).to(DEVICE)
                H, W = x.shape[2:]
                rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
                cy, cx = rng.randint(H), rng.randint(W)
                y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
                x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
                x[:, :, y0:y1, x0:x1] = x[j, :, y0:y1, x0:x1]
                lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
                y2 = y[j]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                out_ = model(x)
                loss = lam * crit(out_, y) + (1 - lam) * crit(out_, y2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
        va_acc, _, _ = evaluate(model, va)
        log.append({"epoch": ep + 1, "train_loss": tot / len(tr), "val_acc": float(va_acc)})
        if va_acc > best[0]:
            best = (va_acc, ep + 1)
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        print(f"{cond} {model_name} s{seed} ep{ep + 1} loss {tot / len(tr):.3f} val {va_acc:.3f}", flush=True)
    model.load_state_dict(torch.load(os.path.join(out, "best.pt")))
    te_acc, te_pred, te_prob = evaluate(model, te)
    np.save(os.path.join(out, "test_pred.npy"), te_pred)
    np.save(os.path.join(out, "test_prob.npy"), te_prob)
    manifest = {"model": model_name, "seed": seed, "cond": cond, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "torch": torch.__version__, "epochs": EPOCHS, "batch": BS, "lr": LR, "wd": WD,
                "best_val_acc": float(best[0]), "best_epoch": best[1], "test_acc": float(te_acc),
                "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "bg_pool_size": None if pool is None else int(len(pool)),
                "train_seconds": round(time.time() - t0, 1), "log": log}
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"DONE {cond} {model_name} s{seed} val {best[0]:.3f}@{best[1]} test {te_acc:.3f} "
          f"{manifest['train_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
