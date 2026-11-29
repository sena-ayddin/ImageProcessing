import cv2
import numpy as np


def guided_smooth_color(img_bgr, radius=8, eps=100):
    """Renk kanallarını (a, b) parlaklığı (L) rehber alarak yumuşatır.
    Renk taşmalarını azaltır, kenarları korur."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    a = cv2.ximgproc.guidedFilter(L, a, radius, eps)
    b = cv2.ximgproc.guidedFilter(L, b, radius, eps)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def adjust_saturation(img_bgr, factor=1.3):
    """Renkleri canlandırır. factor > 1 artırır, < 1 azaltır."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def refine(
    bgr: np.ndarray,
    saturation: float = 1.22,
    chroma_thresh: float = 14.0,
    **kwargs,
) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_f = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    chroma = np.hypot(a, b)
    chroma_gate = 1.0 / (1.0 + np.exp(-(chroma - chroma_thresh) / 2.5))

    L_norm = L_f / 255.0
    lum_weight = 4.0 * L_norm * (1.0 - L_norm)

    low_gain = 0.68 + 0.14 * lum_weight
    gain = low_gain + (saturation - 0.82) * chroma_gate * lum_weight

    L_u8 = lab[:, :, 0].astype(np.uint8)
    a_u8 = np.clip(a * gain + 128.0, 0, 255).astype(np.uint8)
    b_u8 = np.clip(b * gain + 128.0, 0, 255).astype(np.uint8)

    if hasattr(cv2, "ximgproc"):
        a_u8 = cv2.ximgproc.guidedFilter(L_u8, a_u8, radius=6, eps=64)
        b_u8 = cv2.ximgproc.guidedFilter(L_u8, b_u8, radius=6, eps=64)

    return cv2.cvtColor(cv2.merge([L_u8, a_u8, b_u8]), cv2.COLOR_LAB2BGR)