import csv
import glob
import os
import sys

import cv2
import numpy as np

from evaluation.metrics import METRIC_COLS, compute_metrics
from src.pipeline import process, read_image

MAX_SIDE = 1024
MODELS = ["opencv", "finetuned"]
VARIANTS = [("ham", False, False), ("pre", True, False),
            ("post", False, True), ("pre+post", True, True)]
SRC = sys.argv[1] if len(sys.argv) > 1 else "data/test_30"
OUT_CSV = f"samples/compare_final_{os.path.basename(SRC.rstrip('/'))}.csv"


def resize_max(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    paths = sorted(glob.glob(os.path.join(SRC, "colored_*.jpg")))
    scores = {(m, v[0]): [] for m in MODELS for v in VARIANTS}

    for p in paths:
        ref = resize_max(read_image(p))
        gray = cv2.cvtColor(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        for m in MODELS:
            for name, pre, post in VARIANTS:
                out = process(gray, m, pre, post)
                s = compute_metrics(to_rgb(ref), to_rgb(out))
                scores[(m, name)].append([s[c] for c in METRIC_COLS])
        print("Tamam:", os.path.basename(p))

    os.makedirs("samples", exist_ok=True)
    print(f"\n{'Model':10} {'Varyant':9} " + " ".join(f"{c:>11}" for c in METRIC_COLS))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Varyant"] + METRIC_COLS)
        for (m, name), vals in scores.items():
            mean = np.mean(vals, axis=0)
            w.writerow([m, name] + [f"{x:.4f}" for x in mean])
            print(f"{m:10} {name:9} " + " ".join(f"{x:11.4f}" for x in mean))
    print("\nKaydedildi:", OUT_CSV)


if __name__ == "__main__":
    main()