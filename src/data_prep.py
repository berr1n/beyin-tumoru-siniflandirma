"""Aşama 1: Figshare MAT dosyalarını açma, dönüştürme ve veri denetimi.

Kullanım:
    python -m src.data_prep --raw data/raw --out data/processed

- data/raw altındaki ZIP parçaları (iç içe ZIP dahil) otomatik açılır.
- Her MAT dosyasındaki cjdata.image (int16), label, PID, tumorMask okunur.
- Görüntü bilgi kaybı olmadan 16 bit PNG olarak, maske 8 bit PNG olarak yazılır.
- metadata.csv (dosya, sınıf, hasta, boyut, yoğunluk istatistikleri, pHash) ve
  audit.json (sayılar, bozuk dosyalar, yakın kopyalar) üretilir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import CLASS_NAMES, LABEL_MAP, PHASH_HAMMING_THRESHOLD, PROC_DIR, RAW_DIR

EXPECTED = {"files": 3064, "patients": 233, "meningioma": 708, "glioma": 1426, "pituitary": 930}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_all(raw: Path) -> dict:
    """ZIP arşivlerini (iç içe olanlar dahil) açar, SHA256 değerlerini döndürür."""
    hashes = {}
    done = set()
    while True:
        zips = [z for z in raw.rglob("*.zip") if z not in done]
        if not zips:
            break
        for z in zips:
            hashes[z.name] = sha256(z)
            target = z.with_suffix("")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            done.add(z)
    return hashes


def _h5_str(ds) -> str:
    arr = np.array(ds).flatten()
    return "".join(chr(int(c)) for c in arr if int(c) != 0)


def read_mat(path: Path) -> dict:
    """MATLAB v7.3 (HDF5) ya da eski biçimdeki cjdata yapısını okur."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            cj = f["cjdata"]
            img = np.array(cj["image"]).T          # HDF5 sütun öncelikli saklar
            mask = np.array(cj["tumorMask"]).T
            label = int(np.array(cj["label"]).flatten()[0])
            pid = _h5_str(cj["PID"])
    except OSError:
        from scipy.io import loadmat
        cj = loadmat(path, squeeze_me=True, struct_as_record=False)["cjdata"]
        img, mask, label, pid = cj.image, cj.tumorMask, int(cj.label), str(cj.PID)
    return {"image": img, "mask": mask.astype(np.uint8), "label": label, "pid": pid.strip()}


def to_uint8_view(img: np.ndarray) -> np.ndarray:
    """pHash ve görselleştirme için yüzdelik kırpmalı 8 bit görünüm."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    x = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    return (x * 255).astype(np.uint8)


# Ders atama dosyasındaki VS07 kullanım notunda verilen 4 ZIP parçası (her biri 766 MAT)
PART_URLS = {
    "brainTumorDataPublic_1-766.zip": "https://ndownloader.figshare.com/files/3381290",
    "brainTumorDataPublic_767-1532.zip": "https://ndownloader.figshare.com/files/3381293",
    "brainTumorDataPublic_1533-2298.zip": "https://ndownloader.figshare.com/files/3381296",
    "brainTumorDataPublic_2299-3064.zip": "https://ndownloader.figshare.com/files/3381302",
}


UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


def _candidates(url: str) -> list[str]:
    fid = url.rstrip("/").split("/")[-1]
    return [url, f"https://figshare.com/ndownloader/files/{fid}",
            f"https://api.figshare.com/v2/file/download/{fid}"]


def _fetch(url: str, tmp: Path) -> bool:
    """Önce curl (yönlendirmeleri izler, tarayıcı User-Agent'ı, yeniden deneme), yoksa urllib."""
    import shutil
    import subprocess
    import urllib.request
    if shutil.which("curl"):
        r = subprocess.run(["curl", "-fL", "--retry", "3", "--retry-delay", "5", "-A", UA,
                            "-H", "Accept: */*", "-H", "Referer: https://figshare.com/",
                            "-o", str(tmp), url])
        return r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1_000_000
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://figshare.com/"})
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        return tmp.stat().st_size > 1_000_000
    except Exception as e:  # noqa: BLE001
        print("  hata:", e)
        return False


def download(raw: Path) -> None:
    """Dört ZIP parçasını indirir; var olan parçalar atlanır. Figshare bazı bulut IP'lerini
    engelleyebilir; bu durumda ZIP'ler elle data/raw (Colab'da Drive/YZProje/raw) altına konur."""
    raw.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, url in PART_URLS.items():
        dst = raw / name
        if dst.exists() and zipfile.is_zipfile(dst):
            print("Mevcut, atlandı:", name)
            continue
        tmp = dst.with_suffix(".part")
        ok = False
        for u in _candidates(url):
            print("İndiriliyor:", name, u, flush=True)
            if _fetch(u, tmp) and zipfile.is_zipfile(tmp):
                ok = True
                break
            tmp.unlink(missing_ok=True)
        if ok:
            tmp.rename(dst)
            print("Tamam:", name, dst.stat().st_size // 2**20, "MB")
        else:
            missing.append(name)
    if missing:
        raise SystemExit(
            "İndirilemeyen parçalar: " + ", ".join(missing) +
            "\nBu parçaları tarayıcıdan indirip Google Drive > YZProje > raw klasörüne koyun "
            "ve hücreyi yeniden çalıştırın.")


def main(raw: Path, out: Path, do_download: bool = False) -> None:
    if do_download:
        download(raw)
    import imagehash

    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    archive_hashes = extract_all(raw)

    # cvind.mat resmî bölme değil, 5 katlı çapraz doğrulama indeksidir; görüntü değildir
    all_mats = list(raw.rglob("*.mat"))
    mats = sorted([p for p in all_mats if p.stem.isdigit()], key=lambda p: int(p.stem))
    junk = [p for p in raw.rglob("*") if p.is_file() and (p.suffix.lower() not in {".mat", ".zip"} or
                                                           (p.suffix.lower() == ".mat" and not p.stem.isdigit()))]
    rows, corrupt, negatives = [], [], 0
    seen = set()
    for p in mats:
        if p.stem in seen:                      # farklı parçalarda aynı ad: tekrar
            corrupt.append({"file": str(p), "reason": "yinelenen dosya adı"})
            continue
        try:
            d = read_mat(p)
        except Exception as e:  # noqa: BLE001
            corrupt.append({"file": str(p), "reason": repr(e)})
            continue
        img = d["image"]
        if img.size == 0 or img.ndim != 2 or float(img.max()) <= float(img.min()):
            corrupt.append({"file": str(p), "reason": "boş ya da sabit görüntü"})
            continue
        seen.add(p.stem)
        negatives += int((img < 0).sum())
        img16 = np.clip(img, 0, 65535).astype(np.uint16)
        name = f"{int(p.stem):04d}" if p.stem.isdigit() else p.stem
        Image.fromarray(img16).save(out / "images" / f"{name}.png")
        Image.fromarray(d["mask"] * 255).save(out / "masks" / f"{name}.png")
        view = to_uint8_view(img)
        rows.append({
            "id": name,
            "image": f"images/{name}.png",
            "mask": f"masks/{name}.png",
            "label_raw": d["label"],
            "y": LABEL_MAP[d["label"]],
            "class": CLASS_NAMES[LABEL_MAP[d["label"]]],
            "pid": d["pid"],
            "h": img.shape[0], "w": img.shape[1],
            "min": int(img.min()), "max": int(img.max()),
            "mean": float(img.mean()), "std": float(img.std()),
            "mask_frac": float(d["mask"].mean()),
            "phash": str(imagehash.phash(Image.fromarray(view), hash_size=8)),
        })

    df = pd.DataFrame(rows)
    # Aykırı örnekler: yoğunluk ortalaması ya da maske oranı için |z| > 4
    for c in ["mean", "mask_frac"]:
        z = (df[c] - df[c].mean()) / df[c].std()
        df[f"outlier_{c}"] = z.abs() > 4

    # Yakın kopya taraması: bütün çiftler için pHash Hamming uzaklığı
    hashes = np.array([[int(b) for b in bin(int(h, 16))[2:].zfill(64)] for h in df["phash"]], dtype=np.uint8)
    dups = []
    for i in range(len(df)):
        dist = (hashes[i + 1:] != hashes[i]).sum(1)
        for j in np.where(dist <= PHASH_HAMMING_THRESHOLD)[0] + i + 1:
            dups.append({"a": df.id[i], "b": df.id[j], "hamming": int(dist[j - i - 1]),
                         "same_patient": bool(df.pid[i] == df.pid[j]),
                         "same_class": bool(df.y[i] == df.y[j])})
    df.to_csv(out / "metadata.csv", index=False)
    pd.DataFrame(dups, columns=["a", "b", "hamming", "same_patient", "same_class"]).to_csv(
        out / "near_duplicates.csv", index=False)

    counts = Counter(df["class"])
    pat_per_class = df.groupby("class")["pid"].nunique().to_dict()
    multi_label_patients = int((df.groupby("pid")["y"].nunique() > 1).sum())
    audit = {
        "archive_sha256": archive_hashes,
        "n_mat_found": len(mats),
        "n_mat_skipped_non_image": len(all_mats) - len(mats),
        "n_valid": len(df),
        "n_corrupt_or_skipped": len(corrupt),
        "corrupt": corrupt,
        "non_image_files": [str(p.relative_to(raw)) for p in junk],
        "class_counts": dict(counts),
        "imbalance_ratio_max_min": round(max(counts.values()) / min(counts.values()), 3),
        "n_patients": int(df["pid"].nunique()),
        "patients_per_class": pat_per_class,
        "patients_with_multiple_classes": multi_label_patients,
        "image_sizes": {f"{h}x{w}": int(n) for (h, w), n in df.groupby(["h", "w"]).size().items()},
        "negative_pixel_count": negatives,
        "intensity_max_range": [int(df["max"].min()), int(df["max"].max())],
        "outliers_mean": int(df["outlier_mean"].sum()),
        "outliers_mask_frac": int(df["outlier_mask_frac"].sum()),
        "phash_threshold": PHASH_HAMMING_THRESHOLD,
        "near_duplicate_pairs": len(dups),
        "near_duplicate_pairs_cross_patient": int(sum(not d["same_patient"] for d in dups)),
        "expected": EXPECTED,
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in audit.items() if k not in {"corrupt", "non_image_files"}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=PROC_DIR)
    ap.add_argument("--download", action="store_true", help="Figshare'den otomatik indir")
    a = ap.parse_args()
    main(a.raw, a.out, a.download)
