import csv
import os
import sys
import time

import numpy as np

from src.pipeline import process, read_image

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/own_test"
OUT_CSV = f"samples/time_{os.path.basename(SRC.rstrip('/'))}.csv"

MODELS = ["finetuned", "opencv"]
VARIANTS = {
    "plain": (False, False),
    "pre": (True, False),
    "post": (False, True),
    "pre+post": (True, True),
}

files = sorted(f for f in os.listdir(SRC) if f.lower().endswith((".jpg", ".jpeg", ".png")))
images = [read_image(os.path.join(SRC, f)) for f in files]
images = [im for im in images if im is not None]
print(f"{len(images)} images from {SRC}")

rows = []
for model in MODELS:
    # warm-up: first call loads the model and is not counted
    process(images[0], model=model)
    for name, (use_pre, use_post) in VARIANTS.items():
        times = []
        for im in images:
            t0 = time.perf_counter()
            process(im, model=model, use_pre=use_pre, use_post=use_post)
            times.append(time.perf_counter() - t0)
        t = np.array(times)
        rows.append([model, name, len(t), round(t.mean(), 3), round(float(np.median(t)), 3), round(t.max(), 3)])
        print(model, name, "mean %.3f s  median %.3f s  max %.3f s" % (t.mean(), np.median(t), t.max()))

os.makedirs("samples", exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "variant", "n_images", "mean_s", "median_s", "max_s"])
    w.writerows(rows)
print("saved", OUT_CSV)