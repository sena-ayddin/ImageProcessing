import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

import models.colorization_net as cn
from evaluation.metrics import compute_metrics
from models.colorizers import eccv16
from src.pipeline import read_image

SRC = "data/test_30"
MAX_SIDE = 1024
SCALES = [1.0, 1.5, 2.606, 4.0]


class TempSoftmax(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.softmax(x * self.scale, dim=1)


def build(kind):
    if kind == "pretrained":
        m = eccv16(pretrained=True)
    else:
        m = eccv16(pretrained=False)
        m.load_state_dict(torch.load(cn.WEIGHTS, map_location=cn._device))
    return m.to(cn._device).eval()


def resize_max(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def chroma(bgr):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    return float(np.hypot(lab[:, :, 1], lab[:, :, 2]).mean())


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    data = []
    for p in sorted(glob.glob(os.path.join(SRC, "colored_*.jpg"))):
        ref = resize_max(read_image(p))
        gray = cv2.cvtColor(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        data.append((ref, gray))

    print(f"Orijinal fotoğrafların ortalama canlılığı: {np.mean([chroma(r) for r, _ in data]):.2f}\n")
    print(f"{'Model':11} {'Ölçek':>6} {'MAE_lab_ab':>11} {'SSIM':>8} {'Canlılık':>9}")

    for kind in ["pretrained", "finetuned"]:
        model = build(kind)
        for scale in SCALES:
            model.softmax = TempSoftmax(scale)
            cn._model = model
            rows = []
            for ref, gray in data:
                out = cn.colorize(gray)
                m = compute_metrics(to_rgb(ref), to_rgb(out))
                rows.append((m["MAE_lab_ab"], m["SSIM"], chroma(out)))
            a, s, c = np.mean(rows, axis=0)
            print(f"{kind:11} {scale:6.3f} {a:11.4f} {s:8.4f} {c:9.2f}")


if __name__ == "__main__":
    main()