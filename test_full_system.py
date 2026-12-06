import importlib.util
import inspect
import random
import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.pipeline as pipeline_mod

try:
    import src.metrics as metrics
except ImportError:
    metric_files = list(ROOT_DIR.rglob("metrics.py"))
    if not metric_files:
        raise FileNotFoundError("Could not find metrics.py in the project directory.")
    spec = importlib.util.spec_from_file_location("metrics", str(metric_files[0]))
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)


IMG_DIR = Path("data/raw/val_256")
SPLIT_FILE = Path("data/splits/test.txt")
MODEL_PATH = Path("models/eccv16_finetuned.pt")
NUM_IMAGES = 4
MANUAL_IMAGES = []


def get_image_paths() -> list[Path]:
    if MANUAL_IMAGES:
        paths = [IMG_DIR / name for name in MANUAL_IMAGES]
    elif SPLIT_FILE.exists():
        lines = [line.strip() for line in SPLIT_FILE.read_text().splitlines() if line.strip()]
        sampled = random.sample(lines, min(NUM_IMAGES, len(lines)))
        paths = [IMG_DIR / Path(line).name for line in sampled]
    else:
        paths = sorted(IMG_DIR.glob("*.jpg"))[:NUM_IMAGES]

    valid = [p for p in paths if p.exists()]
    if not valid:
        raise FileNotFoundError(f"No valid images found in {IMG_DIR}")
    return valid


def _build_kwargs(sig: inspect.Signature) -> dict:
    optional = {
        "model_type": "finetuned",
        "weights_path": str(MODEL_PATH) if MODEL_PATH.exists() else None,
        "model_path": str(MODEL_PATH) if MODEL_PATH.exists() else None,
        "use_clahe": True,
        "use_post": True,
        "use_postprocessing": True,
        "refine": True,
    }
    return {k: v for k, v in optional.items() if k in sig.parameters and v is not None}


def run_our_pipeline(img_path: Path, orig_bgr: np.ndarray) -> np.ndarray:
    local_funcs = [
        (name, fn)
        for name, fn in inspect.getmembers(pipeline_mod, inspect.isfunction)
        if fn.__module__ == pipeline_mod.__name__ and not name.startswith("_")
    ]
    local_classes = [
        (name, cls)
        for name, cls in inspect.getmembers(pipeline_mod, inspect.isclass)
        if cls.__module__ == pipeline_mod.__name__ and not name.startswith("_")
    ]

    priority = ("pipeline", "colorize", "process", "run", "predict", "infer")
    target_fn = None

    for key in priority:
        for name, fn in local_funcs:
            if key in name.lower():
                target_fn = fn
                break
        if target_fn:
            break

    if target_fn is None and local_funcs:
        target_fn = local_funcs[0][1]

    if target_fn is None and local_classes:
        cls = local_classes[0][1]
        init_sig = inspect.signature(cls.__init__)
        instance = cls(**_build_kwargs(init_sig))
        for key in priority:
            for m_name, m_fn in inspect.getmembers(instance, inspect.ismethod):
                if key in m_name.lower() and not m_name.startswith("_"):
                    target_fn = m_fn
                    break
            if target_fn:
                break

    if target_fn is None:
        available = [n for n, _ in local_funcs + local_classes]
        raise AttributeError(f"No pipeline callable found in src/pipeline.py. Found: {available}")

    sig = inspect.signature(target_fn)
    params = list(sig.parameters.keys())
    first_arg = str(img_path) if params and "path" in params[0].lower() else orig_bgr
    result = target_fn(first_arg, **_build_kwargs(sig))

    if isinstance(result, dict):
        for k in ("colorized", "output", "result", "bgr", "image"):
            if k in result:
                result = result[k]
                break
    elif isinstance(result, (tuple, list)):
        result = result[-1]

    if result.dtype != np.uint8:
        result = np.clip(result * 255.0 if result.max() <= 1.0 else result, 0, 255).astype(np.uint8)
    return result


def compute_image_metrics(gt_bgr: np.ndarray, pred_bgr: np.ndarray) -> dict:
    local_funcs = [
        (name, fn)
        for name, fn in inspect.getmembers(metrics, inspect.isfunction)
        if fn.__module__ == metrics.__name__
        and not name.startswith("_")
        and "dir" not in name.lower()
    ]

    priority = ("compute", "calculate", "eval", "metric", "score")
    target_fn = None
    for key in priority:
        for name, fn in local_funcs:
            if key in name.lower():
                target_fn = fn
                break
        if target_fn:
            break

    if target_fn is None and local_funcs:
        target_fn = local_funcs[0][1]
    if target_fn is None:
        raise AttributeError(f"No metric function found in {metrics.__file__}")

    return target_fn(gt_bgr, pred_bgr)


def main() -> None:
    paths = get_image_paths()
    fig, axes = plt.subplots(len(paths), 3, figsize=(14, 4.2 * len(paths)))
    if len(paths) == 1:
        axes = [axes]

    all_scores = []

    for row, img_path in enumerate(paths):
        orig_bgr = cv2.imread(str(img_path))
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        colorized_bgr = run_our_pipeline(img_path, orig_bgr)
        colorized_rgb = cv2.cvtColor(colorized_bgr, cv2.COLOR_BGR2RGB)

        scores = compute_image_metrics(orig_bgr, colorized_bgr)
        all_scores.append(scores)

        metrics_text = " | ".join(f"{k}: {v:.4f}" for k, v in scores.items() if isinstance(v, (int, float)))
        print(f"[{img_path.name}] {metrics_text}")

        axes[row][0].imshow(orig_rgb)
        axes[row][0].set_title("original image", fontsize=10, fontweight="bold")
        axes[row][0].axis("off")

        axes[row][1].imshow(gray_rgb)
        axes[row][1].set_title("grayscale image", fontsize=10, fontweight="bold")
        axes[row][1].axis("off")

        axes[row][2].imshow(colorized_rgb)
        axes[row][2].set_title("colorized image", fontsize=10, fontweight="bold")
        axes[row][2].axis("off")

    if all_scores:
        keys = [k for k, v in all_scores[0].items() if isinstance(v, (int, float))]
        avg_text = " | ".join(f"{k}: {np.mean([s[k] for s in all_scores]):.4f}" for k in keys)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
