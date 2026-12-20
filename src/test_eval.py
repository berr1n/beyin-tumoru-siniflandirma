"""Son değerlendirme: kaydedilmiş modellerle test tahminleri (bütün seçimler bittikten sonra, bir kez).

    python -m src.test_eval --runs efficientnet_b0_s42 mwca_net_s42 ...
Test ölçütleri results.csv'deki ilgili satıra (model + tohum) eklenir.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import OUT_DIR, RESULTS_CSV, SPLIT_DIR
from .dataset import BrainTumorDataset
from .metrics import classification_metrics
from .models import build_model


def test_run(run: str) -> dict:
    d = OUT_DIR / "runs" / run
    ck = torch.load(d / "model_full.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model(ck["model"], pretrained=False, drop=ck["drop"], **ck["kwargs"])
    m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
    ds = BrainTumorDataset(SPLIT_DIR / "test.csv", size=ck["size"], mode=ck["mode"], raw_scale=ck["raw_scale"],
                           mean=ck["mean"], std=ck["std"])
    lg, ys = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 64, num_workers=2):
            lg.append(m(x.to(dev)).float().cpu()); ys.append(y)
    logits = torch.cat(lg).numpy(); y = torch.cat(ys).numpy()
    prob = torch.softmax(torch.tensor(logits), 1).numpy()
    np.savez(d / "test_preds.npz", logits=logits, prob=prob, y=y)
    return classification_metrics(y, prob, "test_")


def main(runs):
    df = pd.read_csv(RESULTS_CSV)
    for run in runs:
        name, seed = run.rsplit("_s", 1)
        res = test_run(run)
        mask = (df.model == name) & (df.seed == int(seed))
        if not mask.any():
            print("results.csv satırı yok:", run); continue
        idx = df[mask].index[-1]
        for k, v in res.items():
            df.loc[idx, k] = v
        print(run, "test macro F1", round(res["test_macro_f1"], 4))
    df.to_csv(RESULTS_CSV, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    main(ap.parse_args().runs)
