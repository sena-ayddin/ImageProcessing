import cv2
import numpy as np
from skimage.metrics import structural_similarity

METRIC_LABELS = {
    "MAE_RGB": "MAE_RGB (Mean Absolute Error - RGB) ↓",
    "MSE_RGB": "MSE_RGB (Mean Squared Error - RGB) ↓",
    "MAE_lab_ab": "MAE_lab_ab (Mean Absolute Error - CIE Lab a*b*) ↓",
    "SSIM": "SSIM (Structural Similarity Index Measure) ↑",
}
METRIC_COLS = list(METRIC_LABELS.keys())


def compute_metrics(gt_rgb, pred_rgb):
    diff = gt_rgb.astype(np.float32) - pred_rgb.astype(np.float32)
    mae_rgb = float(np.mean(np.abs(diff)))
    mse_rgb = float(np.mean(diff ** 2))

    gt_lab = cv2.cvtColor(gt_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    pr_lab = cv2.cvtColor(pred_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    mae_ab = float(np.mean(np.abs(gt_lab[:, :, 1:3] - pr_lab[:, :, 1:3])))

    ssim = float(structural_similarity(gt_rgb, pred_rgb, channel_axis=-1, data_range=255))

    return {
        "MAE_RGB": mae_rgb,
        "MSE_RGB": mse_rgb,
        "MAE_lab_ab": mae_ab,
        "SSIM": ssim,
    }