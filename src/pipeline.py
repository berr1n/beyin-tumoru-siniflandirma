"""Not defterinden çağrılan, kaldığı yerden devam edebilen yardımcı adımlar."""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from .config import OUT_DIR, RESULTS_CSV

BASE_MODELS = ["simple_cnn", "residual_cnn", "resnet50", "densenet121", "efficientnet_b0", "efficientnet_b3",
               "mobilenetv3_large", "convnext_tiny", "inception_v3", "deit_small", "mwca_net", "hybrid_fusion"]
ABLATIONS = {  # tag: ek argümanlar (her ablasyonda yalnız bir bileşen değişir)
    "full": [],
    "nowindow": ["--no-window"],
    "nocoord": ["--no-coord-att"],
    "nomultiscale": ["--no-multiscale"],
}
SEEDS = [42, 123, 2026]


def done(run: str) -> bool:
    return (OUT_DIR / "runs" / run / "result.json").exists()


def sh(args: list[str]):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m"] + args, check=True)


def train(model: str, seed: int = 42, tag: str = "", extra: list[str] | None = None):
    run = f"{model}{'_' + tag if tag else ''}_s{seed}"
    if done(run):
        print("atlandı (mevcut):", run); return run
    args = ["src.train", "--model", model, "--seed", str(seed)] + (["--tag", tag] if tag else []) + (extra or [])
    sh(args)
    return run


def ranking(prefix_filter=None) -> pd.DataFrame:
    df = pd.read_csv(RESULTS_CSV)
    df = df[df.seed == 42]
    if prefix_filter:
        df = df[df.model.isin(prefix_filter)]
    return df.sort_values("val_macro_f1", ascending=False)[["model", "family", "val_macro_f1", "val_balanced_accuracy", "params"]]


def best_params_args(model: str) -> list[str]:
    p = OUT_DIR / "hpo" / model / "best.json"
    if not p.exists():
        return []
    bp = json.loads(p.read_text())["best_params"]
    out = []
    for k, v in bp.items():
        out += [f"--{k.replace('_', '-')}", str(v)]
    return out
