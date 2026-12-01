import os

import cv2
import numpy as np

from src import postprocessing, preprocessing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINETUNED_WEIGHTS = os.path.join(ROOT, "models", "eccv16_finetuned.pt")

MODEL_LABELS = {
    "Fine-tuned (PyTorch)": "finetuned",
    "OpenCV baseline": "opencv",
}


def finetuned_available():
    return os.path.exists(FINETUNED_WEIGHTS)


def get_colorize(model):
    # Import'lar burada: opencv'yi seçen torch yüklemek zorunda kalmasın.
    if model == "finetuned":
        from models.colorization_net import colorize
    elif model == "opencv":
        from models.opencv_baseline import colorize
    else:
        raise ValueError(f"Bilinmeyen model: {model}")
    return colorize


def read_image(path):
    """Türkçe karakterli yollarda da çalışır. Okunamazsa None döndürür."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_image(path):
    """read_image ile aynı, ama okunamazsa hata fırlatır (compare.py kullanıyor)."""
    img = read_image(path)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return img


def _to_bgr3(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _to_gray_bgr(img):
    gray = cv2.cvtColor(_to_bgr3(img), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def process(img_bgr, model="finetuned", use_pre=False, use_post=False, saturation=1.22):
    """BGR uint8 alır (renkli veya gri), renklendirilmiş BGR uint8 döndürür.
    Arayüz ve run_pipeline bunu kullanır.

    - Model her zaman gri versiyonu görür.
    - Pre veya post açıksa: çıktının a/b kanalları alınır, L kanalı girdi görüntüsünden geri konur.
    - Post: renk kapısı + guided filter (postprocessing.refine).
    """
    colorize = get_colorize(model)
    orig_bgr = _to_bgr3(img_bgr)
    gray_bgr = _to_gray_bgr(orig_bgr)

    if not use_pre and not use_post:
        return colorize(gray_bgr)

    inp_bgr = preprocessing.apply_clahe(gray_bgr) if use_pre else gray_bgr
    pred_bgr = colorize(inp_bgr)

    orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB)
    pred_lab = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2LAB)
    out_bgr = cv2.cvtColor(
        cv2.merge([orig_lab[:, :, 0], pred_lab[:, :, 1], pred_lab[:, :, 2]]),
        cv2.COLOR_LAB2BGR,
    )

    if use_post:
        out_bgr = postprocessing.refine(out_bgr, saturation=saturation)

    return out_bgr


def run_pipeline(image_path, use_pre=False, use_post=False, model="finetuned"):
    img = load_image(str(image_path))
    return process(img, model, use_pre, use_post)


if __name__ == "__main__":
    import sys

    path = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "finetuned"
    cv2.imwrite(f"samples/{model}_raw.jpg", run_pipeline(path, use_post=False, model=model))
    cv2.imwrite(f"samples/{model}_post.jpg", run_pipeline(path, use_post=True, model=model))
    print(f"Kaydedildi: samples/{model}_raw.jpg ve samples/{model}_post.jpg")