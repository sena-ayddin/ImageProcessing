"""our_own_test klasörünü modelin okuyacağı formata çevirir.

Kullanım (proje ana klasöründen):
    python -m src.prepare_own_test data/our_own_test data/own_test
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 1024
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main(src, dst):
    src, dst = Path(src), Path(dst)
    files = sorted((p for p in src.iterdir() if p.suffix.lower() in EXTS), key=lambda p: p.name.lower())
    if not files:
        sys.exit(f"{src} içinde görüntü bulunamadı.")
    dst.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, p in enumerate(files, 1):
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:
            print("Atlandı (okunamadı):", p.name, e)
            continue
        scale = MAX_SIDE / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        new = f"colored_{i:02d}.jpg"
        im.save(dst / new, "JPEG", quality=95)
        rows.append((new, p.name, im.width, im.height))

    with open(dst / "mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["yeni_ad", "orijinal_ad", "genislik", "yukseklik"])
        w.writerows(rows)
    print(f"{len(rows)} görüntü hazırlandı -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Kullanım: python -m src.prepare_own_test <kaynak_klasör> <hedef_klasör>")
    main(sys.argv[1], sys.argv[2])
    