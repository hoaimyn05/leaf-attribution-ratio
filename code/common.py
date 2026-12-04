import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODELS = ["mobilenet_v3_small", "resnet18"]
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["gradcam", "gradcampp", "ig", "occlusion"]


def load_data():
    df = pd.read_csv(os.path.join(RES, "data_audit", "index.csv"))
    imgs = np.load(os.path.join(ROOT, "data", "cache", "imgs256.npy"), mmap_mode="r")
    masks = np.load(os.path.join(ROOT, "data", "cache", "masks256.npy"), mmap_mode="r")
    classes = json.load(open(os.path.join(RES, "data_audit", "classes.json")))
    return df, imgs, masks, classes


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_model(name, n_classes, pretrained=True):
    if name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(name)
    return m


def target_layer(model, name):
    return model.layer4 if name == "resnet18" else model.features


def to_input(u8, size=224):
    """uint8 NHWC numpy/tensor (256) -> normalised float NCHW on DEVICE at `size`."""
    x = torch.as_tensor(np.ascontiguousarray(u8)).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False,
                                        antialias=True)
    return (x - MEAN.to(DEVICE)) / STD.to(DEVICE)


def mask_input(m, size=224):
    t = torch.as_tensor(np.ascontiguousarray(m)).float().unsqueeze(1)
    return torch.nn.functional.interpolate(t, size=(size, size), mode="nearest").squeeze(1)


FILL = np.array([124, 116, 104], np.uint8)  # ImageNet mean colour


def ablate(img_u8, mask, kind):
    """img_u8: (...,H,W,3) uint8, mask: (...,H,W) {0,1}. kind: leafrm | bgrm | geom."""
    m = mask[..., None].astype(np.uint8)
    if kind == "leafrm":
        return (img_u8 * (1 - m) + FILL * m).astype(np.uint8)
    if kind == "bgrm":
        return (img_u8 * m + FILL * (1 - m)).astype(np.uint8)
    if kind == "geom":
        return np.repeat(m * 255, 3, axis=-1).astype(np.uint8)
    raise ValueError(kind)


def run_dir(model, seed, cond):
    d = os.path.join(RES, "runs", f"{cond}_{model}_s{seed}")
    os.makedirs(d, exist_ok=True)
    return d
