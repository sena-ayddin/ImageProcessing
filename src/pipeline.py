import cv2
from models.colorization_net import colorize
from src import postprocessing, preprocessing


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return img


def run_pipeline(
    image_path: str,
    use_pre: bool = True,
    use_post: bool = True,
):
    orig_bgr = cv2.imread(str(image_path))
    gray_bgr = cv2.cvtColor(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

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
        out_bgr = postprocessing.refine(out_bgr, saturation=1.22)

    return out_bgr


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    cv2.imwrite("samples/output_raw.jpg", run_pipeline(path, use_post=False))
    cv2.imwrite("samples/output_post.jpg", run_pipeline(path, use_post=True))
    print("Kaydedildi: samples/output_raw.jpg ve samples/output_post.jpg")