import cv2
import numpy as np

def apply_clahe(gray_bgr: np.ndarray, **kwargs) -> np.ndarray:
    gray = cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2GRAY)
    p10, p90 = np.percentile(gray, [10, 90])
    
    if (p90 - p10) >= 85.0 and np.mean(gray) >= 75.0:
        return gray_bgr

    clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)