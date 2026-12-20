"""Olasılık düzeyinde topluluk: basit ortalama, ağırlıklı ortalama, öğrenilmiş (stacking).

Ağırlıklar ve stacking modeli yalnızca doğrulama tahminleriyle belirlenir.
    python -m src.ensemble --members efficientnet_b0 deit_small --seed 42 [--eval-test]
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import OUT_DIR, RESULTS_CSV
from .metrics import classification_metrics
from .utils import append_row, save_json


def load(member: str, seed: int, split: str):
    d = np.load(OUT_DIR / "runs" / f"{member}_s{seed}" / f"{split}_preds.npz")
    return d["prob"], d["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-test", action="store_true")
    a = ap.parse_args()
    pv = [load(m, a.seed, "val")[0] for m in a.members]
    yv = load(a.members[0], a.seed, "val")[1]
    results = {}

    # 1) basit ortalama
    results["mean"] = {"w": [1 / len(pv)] * len(pv)}
    # 2) ağırlıklı ortalama: 0,1 adımlı ızgarada doğrulama macro F1 en büyük
    best = (-1, None)
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(pv)) if abs(sum(w) - 1) < 1e-6]
    for w in grid:
        f1 = classification_metrics(yv, sum(wi * p for wi, p in zip(w, pv)))["macro_f1"]
        if f1 > best[0]:
            best = (f1, list(w))
    results["weighted"] = {"w": best[1]}
    # 3) öğrenilmiş birleştirme: doğrulamada 5 katlı çapraz tahminle değerlendirilir
    from sklearn.model_selection import cross_val_predict
    Xv = np.log(np.concatenate(pv, 1) + 1e-7)
    lr = LogisticRegression(C=1.0, max_iter=2000)
    stack_val = cross_val_predict(lr, Xv, yv, cv=5, method="predict_proba")
    lr.fit(Xv, yv)

    rows = []
    for name in ["mean", "weighted", "stacking"]:
        if name == "stacking":
            vprob = stack_val
        else:
            vprob = sum(wi * p for wi, p in zip(results[name]["w"], pv))
        r = {"model": f"ensemble_{name}[{'+'.join(a.members)}]", "family": "hybrid_ensemble", "seed": a.seed,
             "best_hparams": str(results.get(name, {}).get("w", "logreg C=1"))}
        r.update(classification_metrics(yv, vprob, "val_"))
        if a.eval_test:
            pt = [load(m, a.seed, "test")[0] for m in a.members]
            yt = load(a.members[0], a.seed, "test")[1]
            tprob = lr.predict_proba(np.log(np.concatenate(pt, 1) + 1e-7)) if name == "stacking" else \
                sum(wi * p for wi, p in zip(results[name]["w"], pt))
            r.update(classification_metrics(yt, tprob, "test_"))
            np.savez(OUT_DIR / "runs" / f"ensemble_{name}_s{a.seed}_test_preds.npz", prob=tprob, y=yt)
        np.savez(OUT_DIR / "runs" / f"ensemble_{name}_s{a.seed}_val_preds.npz", prob=vprob, y=yv)
        rows.append(r)
        append_row(RESULTS_CSV, r)
        print(r["model"], "val macro F1", round(r["val_macro_f1"], 4))
    save_json(rows, OUT_DIR / "runs" / f"ensemble_{'+'.join(a.members)}_s{a.seed}.json")


if __name__ == "__main__":
    main()
