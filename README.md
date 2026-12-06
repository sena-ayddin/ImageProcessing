# Automatic Image Colorization System

Course project (COM0418). Converts grayscale (or color) photographs into colorized images using a fine-tuned ECCV16 colorization network combined with classical image processing, and provides a desktop interface.

**Group members:** Ayşe Senanur Aydın (2400004638), Ece Su Erkişi (2300005238), Gürkan Yalaz (2300007766)

## How it works

1. The input photo is converted to grayscale and its Lab lightness (L) channel is kept.
2. Optional pre-processing: adaptive CLAHE (skipped for images that already have strong contrast).
3. A model predicts the color channels (a, b). Two models are available:
   - **Fine-tuned (PyTorch):** ECCV16 network (Zhang et al., 2016) fine-tuned on a Places365 subset.
   - **OpenCV baseline:** the original Caffe model of Zhang et al. through `cv2.dnn`.
4. The predicted a/b channels are merged with the original L channel.
5. Optional post-processing: chroma-gated gain and a guided filter on a/b, using L as the guide.

Pre- and post-processing are optional and **off by default**: in our experiments they did not reliably improve the metrics.

## Requirements

- Windows, macOS or Linux, Python **3.12** (3.11 also works)
- About 2 GB of free disk space (packages and model files)
- A GPU is not required; colorizing one image takes about 0.5 s on a laptop CPU

## Installation

```powershell
git clone https://github.com/sena-ayddin/ImageProcessing.git
cd ImageProcessing
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source venv/bin/activate`.

> The OpenCV baseline needs `opencv-contrib-python==4.10.0.84`. OpenCV 5.x removed the Caffe reader, so do not upgrade it.

### Model files

Model weights are large and are not stored in git (see `.gitignore`). Download them from the [shared Drive folder](https://drive.google.com/drive/folders/1J4dLJ288L4I_x9Qkk-zhlST2fnsuOVS0?usp=sharing) and put all three files in the `models/` folder:

| File | Used by |
| --- | --- |
| `eccv16_finetuned.pt` (about 123 MB) | Fine-tuned model |
| `colorization_release_v2.caffemodel` | OpenCV baseline |
| `colorization_deploy_v2.prototxt` | OpenCV baseline |

`pts_in_hull.npy` is already in the repository. If `eccv16_finetuned.pt` is missing, the code falls back to the pretrained ECCV16 weights and the interface shows a warning.

### Google Colab

Open `notebooks/COM0418_Colorization_Notebook.ipynb` in Google Colab, check that `https://drive.google.com/drive/folders/1J4dLJ288L4I_x9Qkk-zhlST2fnsuOVS0?usp=sharing` points to the shared Drive folder above, and use Runtime -> Run all. The notebook clones this repository, downloads the model files, and runs the pipeline and all experiments. Use `QUICK_RUN = True` for a fast 12-image check.

## Usage

### Interface

```powershell
python -m ui.app
```

1. Click **Görüntü Seç** (Select image) and choose a JPG or PNG photo.
2. Choose the model: *Fine-tuned (PyTorch)* or *OpenCV baseline*.
3. Optionally tick **Pre-processing** and/or **Post-processing**.
4. Click **Renklendir** (Colorize). The grayscale input and the result appear side by side.
5. Click **Kaydet** (Save) to export the result.

Large images are resized to at most 1024 px on the long side. Unreadable files show an error dialog.

### From Python

```python
from src.pipeline import run_pipeline

result_bgr = run_pipeline("photo.jpg", use_pre=False, use_post=False, model="finetuned")
```

## Evaluation scripts

Run from the project root with the virtual environment active.

| Command | What it does |
| --- | --- |
| `python -m src.compare_final data/own_test` | Compares 2 models x 4 variants (plain, pre, post, pre+post) with MAE_RGB, MSE_RGB, MAE_lab_ab and SSIM; writes `samples/compare_final_<folder>.csv` |
| `python -m src.visual_compare data/own_test` | Builds side-by-side strips (gray, OpenCV, pretrained, fine-tuned, original) in `samples/visual_<folder>/` |
| `python -m src.time_test data/own_test` | Measures average processing time per image; writes `samples/time_<folder>.csv` |
| `python -m src.prepare_own_test data/our_own_test data/own_test` | Prepares our own photos as a test set (max side 1024 px, EXIF removed) |

## Results summary

On our own 66-photo test set (lower is better for MAE, higher for SSIM):

| Model | MAE_lab_ab | SSIM | Mean time per image |
| --- | --- | --- | --- |
| OpenCV baseline | 10.61 | 0.931 | 0.35 s |
| Fine-tuned (PyTorch) | 8.05 | 0.951 | 0.52 s |

Times were measured on a laptop CPU (AMD Ryzen 7 7730U). Full tables and discussion are in the project report.

## Project structure

```
data/         test photos and dataset splits (not all tracked in git)
evaluation/   metric functions (MAE, MSE, SSIM)
models/       colorization networks and OpenCV baseline wrapper; weights go here
notebooks/    training notebooks
samples/      result tables (CSV) and comparison images
notebooks/    Google Colab notebook
src/          pipeline, pre/post-processing, evaluation and test scripts
ui/           Tkinter interface
```

## Limitations

- Colors that cannot be inferred from lightness (e.g. umbrellas, flowers, spices) are often wrong for every model.
- The fine-tuned model is conservative: its colors can look muted or sepia-toned.
- The interface handles one image at a time.

## References

- Zhang, R., Isola, P., Efros, A. A. (2016). *Colorful Image Colorization.* ECCV. https://richzhang.github.io/colorization/
- Original implementation: https://github.com/richzhang/colorization
- OpenCV colorization sample: https://docs.opencv.org/4.x/d6/d39/samples_2dnn_2colorization_8cpp-example.html

## License

See `LICENSE`.