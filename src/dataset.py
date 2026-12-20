"""PyTorch veri kümesi, ön işleme ve eğitim veri artırma."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from .config import PROC_DIR, SPLIT_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_uint16(path: Path) -> np.ndarray:
    return np.array(Image.open(path)).astype(np.float32)


def intensity_normalize(img: np.ndarray, mode: str = "pct", raw_scale: float = 1.0) -> np.ndarray:
    """pct: görüntü başına %0,5-%99,5 yüzdelik kırpma ile [0,1].
    raw: eğitim kümesinden hesaplanan sabit ölçekle bölme; 16 bit dinamik aralık
    korunur (özgün modeldeki öğrenilebilir pencereleme kökü için)."""
    if mode == "pct":
        lo, hi = np.percentile(img, [0.5, 99.5])
        return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return img / raw_scale


def build_transforms(size: int, train: bool, mean=IMAGENET_MEAN, std=IMAGENET_STD, normalize=True):
    ops = [T.Resize((size, size), antialias=True)]
    if train:
        ops += [
            # Beyin yaklaşık sol-sağ simetriktir, yatay çevirme tanıyı bozmaz.
            # Dikey çevirme kullanılmaz: hipofiz bölgesinin alt orta konumu ayırt edicidir.
            T.RandomHorizontalFlip(0.5),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    if normalize:
        ops.append(T.Normalize(mean, std))
    return T.Compose(ops)


class BrainTumorDataset(Dataset):
    def __init__(self, csv: Path, proc_dir: Path = PROC_DIR, size: int = 224, train: bool = False,
                 mode: str = "pct", raw_scale: float = 1.0, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 channels: int = 3, return_mask: bool = False, frac: float = 1.0, seed: int = 42,
                 preload: bool = True):
        df = pd.read_csv(csv, dtype={"id": str, "pid": str})
        if frac < 1.0:  # veri verimliliği deneyi için tabakalı alt küme
            df = df.groupby("y").sample(frac=frac, random_state=seed)
        self.df = df.reset_index(drop=True)
        self.proc_dir, self.mode, self.raw_scale = Path(proc_dir), mode, raw_scale
        self.channels, self.return_mask, self.size = channels, return_mask, size
        normalize = mode == "pct"
        # 16 bit görüntüler belleğe bir kez yüklenir (~1,6 GB tüm veri); DataLoader işçileri paylaşır
        self.cache = [np.array(Image.open(self.proc_dir / p)) for p in self.df["image"]] if preload else None
        self.tf = build_transforms(size, train, mean[:channels] if channels == 1 else mean,
                                   std[:channels] if channels == 1 else std, normalize)

    def __len__(self):
        return len(self.df)

    @property
    def labels(self) -> np.ndarray:
        return self.df["y"].to_numpy()

    def __getitem__(self, i):
        r = self.df.iloc[i]
        raw = self.cache[i].astype(np.float32) if self.cache is not None else load_uint16(self.proc_dir / r["image"])
        img = intensity_normalize(raw, self.mode, self.raw_scale)
        x = torch.from_numpy(img.astype(np.float32))[None].repeat(self.channels, 1, 1)
        x = self.tf(x)
        if self.return_mask:
            m = torch.from_numpy(np.array(Image.open(self.proc_dir / r["mask"])) > 0).float()[None, None]
            m = F.interpolate(m, size=(self.size, self.size), mode="nearest")[0, 0]
            return x, int(r["y"]), m
        return x, int(r["y"])


def compute_raw_scale(train_csv: Path = SPLIT_DIR / "train.csv", proc_dir: Path = PROC_DIR, q: float = 99.9) -> float:
    """Ham yoğunluk ölçeği yalnızca eğitim kümesinden hesaplanır (sızıntı önleme)."""
    df = pd.read_csv(train_csv, dtype={"id": str})
    vals = [np.percentile(load_uint16(proc_dir / p), q) for p in df["image"]]
    return float(np.median(vals))


def make_loaders(size: int, batch: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, mode="pct", raw_scale=1.0,
                 balance: str = "none", frac: float = 1.0, seed: int = 42, workers: int = 4,
                 split_dir: Path = SPLIT_DIR, proc_dir: Path = PROC_DIR):
    kw = dict(proc_dir=proc_dir, size=size, mode=mode, raw_scale=raw_scale, mean=mean, std=std)
    tr = BrainTumorDataset(split_dir / "train.csv", train=True, frac=frac, seed=seed, **kw)
    va = BrainTumorDataset(split_dir / "val.csv", **kw)
    te = BrainTumorDataset(split_dir / "test.csv", **kw)
    g = torch.Generator().manual_seed(seed)
    if balance == "sampler":
        w = 1.0 / np.bincount(tr.labels)[tr.labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(tr), generator=g)
        tl = DataLoader(tr, batch, sampler=sampler, num_workers=workers, pin_memory=True)
    else:
        tl = DataLoader(tr, batch, shuffle=True, generator=g, num_workers=workers, pin_memory=True, drop_last=True)
    vl = DataLoader(va, batch, num_workers=workers, pin_memory=True)
    sl = DataLoader(te, batch, num_workers=workers, pin_memory=True)
    return tl, vl, sl
