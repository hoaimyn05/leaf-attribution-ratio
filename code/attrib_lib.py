"""Attribution methods, E metric and GPU ROAD (noisy linear imputation)."""
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Occlusion

from common import target_layer


class CAM:
    """Grad-CAM / Grad-CAM++ on the logit of the target class, no min-max shift."""

    def __init__(self, model, name):
        self.model = model
        layer = target_layer(model, name)
        self.acts = None
        self.grads = None
        self.handle = layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        if o.requires_grad:
            self.acts = o
            o.register_hook(self._bwd)

    def _bwd(self, g):
        self.grads = g

    def remove(self):
        self.handle.remove()

    def __call__(self, x, target, plus=False):
        self.model.zero_grad(set_to_none=True)
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            out = self.model(x)
        out.gather(1, target[:, None]).sum().backward()
        A, G = self.acts.detach(), self.grads.detach()
        if plus:
            g2, g3 = G ** 2, G ** 3
            sumA = A.sum(dim=(2, 3), keepdim=True)
            alpha = g2 / (2 * g2 + sumA * g3 + 1e-7)
            alpha = torch.where(G != 0, alpha, torch.zeros_like(alpha))
            w = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
        else:
            w = G.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cam[:, 0]


def attribute_all(model, name, x, target):
    """Returns dict method -> (B,H,W) non-negative float32 maps."""
    model.eval()
    cam = CAM(model, name)
    out = {"gradcam": cam(x, target).detach(), "gradcampp": cam(x, target, plus=True).detach()}
    cam.remove()
    ig = IntegratedGradients(model)
    a = ig.attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=32,
                     internal_batch_size=64)
    out["ig"] = a.abs().sum(1).detach()
    occ = Occlusion(model)
    a = occ.attribute(x, sliding_window_shapes=(3, 32, 32), strides=(3, 16, 16), baselines=0,
                      target=target, perturbations_per_eval=16)
    out["occlusion"] = a.sum(1).clamp(min=0).detach()
    return out


def leaf_stats(A, M):
    """A: (B,H,W) >=0 maps; M: (B,H,W) {0,1}. Returns m (mass in leaf), a (area), E, E_norm."""
    tot = A.sum((1, 2))
    m = (A * M).sum((1, 2)) / tot.clamp(min=1e-30)
    a = M.mean((1, 2))
    E = m / a
    En = (m - a) / (1 - a)
    bad = tot <= 0
    E[bad] = float("nan")
    En[bad] = float("nan")
    m[bad] = float("nan")
    En[a > 0.98] = float("nan")
    return m, a, E, En


# ---------------- ROAD -----------------
_K = torch.tensor([[1 / 12, 1 / 6, 1 / 12], [1 / 6, 0.0, 1 / 6], [1 / 12, 1 / 6, 1 / 12]])


def impute(x, keep, noise=0.01, iters=1500, tol=1e-4):
    """Noisy linear imputation (Rong et al. 2022) solved with batched conjugate gradients.
    x: (B,C,H,W); keep: (B,1,H,W) 1 = pixel kept, 0 = pixel to impute."""
    B, C, H, W = x.shape
    k = _K.to(x).view(1, 1, 3, 3).repeat(C, 1, 1, 1)

    def conv(z):
        return F.conv2d(z, k, padding=1, groups=C)

    M = (1 - keep).expand(B, C, H, W)
    d = conv(torch.ones(1, C, H, W, device=x.device))
    b = M * conv(keep * x)

    def Aop(z):
        return M * (d * z - conv(M * z))

    z = torch.zeros_like(x)
    r = b - Aop(z)
    p = r.clone()
    rs = (r * r).sum((2, 3), keepdim=True)
    b2 = (b * b).sum((2, 3), keepdim=True).clamp(min=1e-20)
    for it in range(iters):
        Ap = Aop(p)
        alpha = rs / (p * Ap).sum((2, 3), keepdim=True).clamp(min=1e-30)
        z = z + alpha * p
        r = r - alpha * Ap
        rs_new = (r * r).sum((2, 3), keepdim=True)
        if it % 25 == 0 and (rs_new / b2).max().sqrt() < tol:
            break
        p = r + (rs_new / rs.clamp(min=1e-30)) * p
        rs = rs_new
    return keep * x + M * (z + noise * torch.randn_like(z))


LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]


@torch.no_grad()
def road_scores(model, x, A, target, gen):
    """x: (B,C,H,W) normalised input, A: (B,H,W) map, target: (B,) predicted class.
    Returns morf (B,L), lerf (B,L) softmax probs of target after removal, and score (B,)."""
    B, _, H, W = x.shape
    N = H * W
    tie = torch.rand(A.shape, generator=gen, device="cpu").to(A) * 1e-6 * A.flatten(1).amax(1).clamp(min=1e-12).view(-1, 1, 1)
    order = (A + tie).flatten(1).argsort(1, descending=True)  # most relevant first
    morf, lerf = [], []
    for lv in LEVELS:
        n = int(round(lv * N))
        keep_m = torch.ones(B, N, device=x.device)
        keep_m.scatter_(1, order[:, :n], 0.0)
        keep_l = torch.ones(B, N, device=x.device)
        keep_l.scatter_(1, order[:, N - n:], 0.0)
        xs = torch.cat([x, x])
        ks = torch.cat([keep_m, keep_l]).view(2 * B, 1, H, W)
        xi = impute(xs, ks)
        p = model(xi).float().softmax(1)
        tt = torch.cat([target, target])
        pr = p.gather(1, tt[:, None])[:, 0]
        morf.append(pr[:B])
        lerf.append(pr[B:])
    morf = torch.stack(morf, 1)
    lerf = torch.stack(lerf, 1)
    return morf, lerf, ((lerf - morf) / 2).mean(1)
