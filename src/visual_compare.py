import glob
import os
import sys

import cv2
import numpy as np

import models.colorization_net as cn
from models.colorizers import eccv16
from models.opencv_baseline import colorize as colorize_opencv
from src.pipeline import read_image

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/test_30"
OUT = f"samples/visual_{os.path.basename(SRC.rstrip('/'))}"
MAX_SIDE = 1024
PANEL_H = 300

_pre = None


def colorize_pretrained(img):
    """Ön eğitimli ağırlıkla çalışır (ince ayarlı dosyadan bağımsız)."""
    global _pre
    if _pre is None:
        _pre = eccv16(pretrained=True).to(cn._device).eval()
    saved = cn._model
    cn._model = _pre
    try:
        return cn.colorize(img)
    finally:
        cn._model = saved


def resize_max(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def panel(img, label):
    h, w = img.shape[:2]
    p = cv2.resize(img, (int(w * PANEL_H / h), PANEL_H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(p, (0, 0), (p.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(p, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(SRC, "*.jpg")))

    for path in paths:
        name = os.path.basename(path)
        img = read_image(path)
        if img is None:
            print("Okunamadi:", name)
            continue
        img = resize_max(img)
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

        panels = [
            panel(gray, "Gri girdi"),
            panel(colorize_opencv(gray), "OpenCV baseline"),
            panel(colorize_pretrained(gray), "On egitimli"),
            panel(cn.colorize(gray), "Ince ayarli"),
        ]
        if name.startswith("colored_"):
            panels.append(panel(img, "Orijinal"))

        cv2.imwrite(os.path.join(OUT, name), np.hstack(panels))
        print("Tamam:", name)

    print("Kaydedildi:", OUT)


if __name__ == "__main__":
    main()