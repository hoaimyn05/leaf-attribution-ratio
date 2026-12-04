"""Background bank, fixed background tapes and compositing for the counterfactual probe (protocol C).

Backgrounds are the largest box-free rectangle (>=15% of the image) of each TRAINING image,
resized to 256x256 (the same rule as leaf-paste training). Tapes are fixed per (split, image)
with a fixed seed, so every model and seed sees exactly the same swaps (paired design)."""
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import RES, load_data

K = 8               # backgrounds per image and condition
FEATHER = 2.0       # Gaussian sigma (px at 256) of the soft compositing mask, used for every composite
BLUR = 6.0          # Gaussian sigma (px at 256) for the blurred-background condition
TAPE_SEED = 20261205
CACHE = os.path.join(RES, "probe")


def largest_free_rect(mask, G=32, min_frac=0.15):
    free = 1 - F.adaptive_max_pool2d(torch.as_tensor(mask).float()[None, None], G)[0, 0].numpy().astype(np.uint8)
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
                if hh * (c - s) > best[0]:
                    best = (hh * (c - s), (r - hh + 1, s, r + 1, c))
                start = s
            stack.append((start, cur))
    if best[0] < min_frac * G * G:
        return None
    k = 256 // G
    r0, c0, r1, c1 = best[1]
    return r0 * k, c0 * k, r1 * k, c1 * k


def crop_resize(img, rect):
    r0, c0, r1, c1 = rect
    t = torch.as_tensor(np.ascontiguousarray(img[r0:r1, c0:c1])).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).clamp(0, 255).round().byte().numpy()


def bank():
    """(crops uint8 [N,256,256,3], source image index [N], class [N]) from training images; cached."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "bg_bank.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["crops"], z["src"], z["cls"]
    df, imgs, masks, _ = load_data()
    crops, src, cls = [], [], []
    for i in df.index[df.role == "train"]:
        r = largest_free_rect(np.asarray(masks[i]))
        if r is not None:
            crops.append(crop_resize(np.asarray(imgs[i]), r))
            src.append(i)
            cls.append(int(df.y[i]))
    crops, src, cls = np.stack(crops), np.array(src), np.array(cls)
    np.savez_compressed(f, crops=crops, src=src, cls=cls)
    return crops, src, cls


def tapes(split):
    """Fixed per-image background indices into the bank: diff (other class) and same (same class)."""
    f = os.path.join(CACHE, f"tapes_{split}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["idx"], z["diff"], z["same"]
    df, _, _, _ = load_data()
    _, src, cls = bank()
    idx = df.index[df.role == split].to_numpy()
    diff = np.zeros((len(idx), K), int)
    same = np.full((len(idx), K), -1, int)
    for j, i in enumerate(idx):
        rng = np.random.default_rng([TAPE_SEED, int(i)])
        y = int(df.y[i])
        d = np.flatnonzero(cls != y)
        s = np.flatnonzero((cls == y) & (src != i))
        diff[j] = rng.choice(d, K, replace=False)
        if len(s):
            same[j] = rng.choice(s, K, replace=len(s) < K)
    np.savez(f, idx=idx, diff=diff, same=same)
    return idx, diff, same


def _gauss(x, sigma):
    """x: (B,C,H,W) float. Separable Gaussian blur with reflect padding."""
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum()).to(x.device)
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def soft_mask(mask_u8):
    m = torch.as_tensor(np.asarray(mask_u8)).float()[:, None]
    return _gauss(m, FEATHER).clamp(0, 1)


def composite(fg_u8, mask_u8, bg_u8):
    """Keep the leaf boxes of fg, put bg elsewhere, with the same feathered seam for every condition."""
    fg = torch.as_tensor(np.asarray(fg_u8)).permute(0, 3, 1, 2).float()
    bg = torch.as_tensor(np.asarray(bg_u8)).permute(0, 3, 1, 2).float()
    m = soft_mask(mask_u8)
    return (m * fg + (1 - m) * bg).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def blurred(img_u8):
    x = torch.as_tensor(np.asarray(img_u8)).permute(0, 3, 1, 2).float()
    return _gauss(x, BLUR).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def center_prior(size=224, sigma_frac=0.25):
    g = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-0.5 * (g / (sigma_frac * size)) ** 2)
    return (g[:, None] * g[None, :])
