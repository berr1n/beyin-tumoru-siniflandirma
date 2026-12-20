"""Tek bir görüntü için sınıf tahmini (CPU, eğitim verisi gerektirmez).

    python predict.py yol/goruntu.png  [--model outputs/best_model.pt]
    python predict.py yol/1234.mat

Desteklenen girişler: Figshare MAT dosyası, 16 bit PNG/TIFF, 8 bit PNG/JPG.
Bu araç klinik karar aracı değildir; yalnızca eğitim ve araştırma amaçlıdır.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.dataset import build_transforms, intensity_normalize  # noqa: E402
from src.models import build_model  # noqa: E402


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".mat":
        from src.data_prep import read_mat
        return np.clip(read_mat(path)["image"], 0, 65535).astype(np.float32)
    img = Image.open(path)
    arr = np.array(img).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(-1)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "outputs" / "best_model.pt")
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    model = build_model(ck["model"], pretrained=False, drop=ck.get("drop", 0.3), **ck.get("kwargs", {}))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    img = load_image(a.image)
    if ck["mode"] == "raw" and img.max() <= 255:   # 8 bit girişte ham ölçek bilinmez, uyarı ver
        print("Uyarı: 8 bit giriş; model 16 bit MR yoğunluğuyla eğitildi, yüzdelik ölçekleme uygulanıyor.")
        img = intensity_normalize(img, "pct")
    else:
        img = intensity_normalize(img, ck["mode"], ck["raw_scale"])
    x = torch.from_numpy(img.astype(np.float32))[None].repeat(3, 1, 1)
    x = build_transforms(ck["size"], False, ck["mean"], ck["std"], normalize=ck["mode"] == "pct")(x)[None]
    if ck.get("temperature"):
        logits = model(x) / ck["temperature"]
    else:
        logits = model(x)
    prob = torch.softmax(logits, 1)[0].detach().numpy()
    names = ck["class_names"]
    print(f"Tahmin: {names[int(prob.argmax())]}")
    for n, p in zip(names, prob):
        print(f"  {n:12s} {p:.4f}")


if __name__ == "__main__":
    main()
