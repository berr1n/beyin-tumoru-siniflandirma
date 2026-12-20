"""Aşama 3: Klasik başlangıç modeli, HOG özellikleri + SVM.

C ve çekirdek yalnızca doğrulama kümesindeki macro F1'e göre seçilir.
    python -m src.baseline_hog_svm [--eval-test]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from skimage.transform import resize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import OUT_DIR, PROC_DIR, RESULTS_CSV, SPLIT_DIR
from .dataset import intensity_normalize
from .metrics import classification_metrics
from .utils import append_row, save_json

SIZE = 128


def features(csv):
    df = pd.read_csv(csv, dtype={"id": str})
    X = []
    for p in df["image"]:
        img = intensity_normalize(np.array(Image.open(PROC_DIR / p)).astype(np.float32))
        img = resize(img, (SIZE, SIZE), anti_aliasing=True)
        X.append(hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys"))
    return np.array(X, dtype=np.float32), df["y"].to_numpy()


def main(eval_test: bool):
    Xtr, ytr = features(SPLIT_DIR / "train.csv")
    Xva, yva = features(SPLIT_DIR / "val.csv")
    grid, best = [], None
    for kernel in ["linear", "rbf"]:
        for C in [0.1, 1, 10]:
            t0 = time.time()
            clf = make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, probability=True, random_state=42,
                                                      class_weight="balanced"))
            clf.fit(Xtr, ytr)
            m = classification_metrics(yva, clf.predict_proba(Xva))
            grid.append({"kernel": kernel, "C": C, "val_macro_f1": m["macro_f1"], "fit_s": time.time() - t0})
            print(grid[-1], flush=True)
            if best is None or m["macro_f1"] > best[0]:
                best = (m["macro_f1"], kernel, C, clf, m)
    _, kernel, C, clf, vm = best
    res = {"model": "hog_svm", "family": "classical", "seed": 42, "input_size": SIZE, "params": Xtr.shape[1],
           "best_hparams": f"kernel={kernel},C={C}"}
    res.update({f"val_{k}": v for k, v in vm.items()})
    if eval_test:
        Xte, yte = features(SPLIT_DIR / "test.csv")
        prob = clf.predict_proba(Xte)
        res.update(classification_metrics(yte, prob, "test_"))
        np.savez(OUT_DIR / "runs" / "hog_svm_test_preds.npz", prob=prob, y=yte)
    pd.DataFrame(grid).to_csv(OUT_DIR / "hog_svm_grid.csv", index=False)
    save_json(res, OUT_DIR / "runs" / "hog_svm_result.json")
    append_row(RESULTS_CSV, res)
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-test", action="store_true")
    (OUT_DIR / "runs").mkdir(parents=True, exist_ok=True)
    main(ap.parse_args().eval_test)
