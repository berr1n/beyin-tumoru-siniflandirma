"""Değerlendirme ölçütleri, bootstrap güven aralığı, kalibrasyon, McNemar, gecikme."""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.preprocessing import label_binarize

from .config import CLASS_NAMES


def classification_metrics(y: np.ndarray, prob: np.ndarray, prefix: str = "") -> dict:
    pred = prob.argmax(1)
    k = prob.shape[1]
    yb = label_binarize(y, classes=list(range(k)))
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": p.mean(), "macro_recall": r.mean(),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "kappa": cohen_kappa_score(y, pred), "mcc": matthews_corrcoef(y, pred),
        "macro_roc_auc": roc_auc_score(yb, prob, average="macro"),
        "micro_roc_auc": roc_auc_score(yb, prob, average="micro"),
        "macro_pr_auc": average_precision_score(yb, prob, average="macro"),
        "ece": ece(y, prob), "brier": brier(y, prob),
    }
    for i, c in enumerate(CLASS_NAMES[:k]):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out[f"{c}_precision"], out[f"{c}_recall"], out[f"{c}_f1"] = p[i], r[i], f[i]
        out[f"{c}_specificity"] = tn / max(tn + fp, 1)
    return {f"{prefix}{k_}": float(v) for k_, v in out.items()}


def ece(y, prob, n_bins: int = 15) -> float:
    conf, pred = prob.max(1), prob.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability_bins(y, prob, n_bins: int = 15):
    conf, pred = prob.max(1), prob.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    acc, cf, cnt = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        acc.append((pred[m] == y[m]).mean() if m.any() else np.nan)
        cf.append(conf[m].mean() if m.any() else np.nan)
        cnt.append(int(m.sum()))
    return bins, np.array(acc), np.array(cf), np.array(cnt)


def brier(y, prob) -> float:
    onehot = np.eye(prob.shape[1])[y]
    return float(((prob - onehot) ** 2).sum(1).mean())


def bootstrap_ci(y, prob, n: int = 1000, seed: int = 42, keys=("accuracy", "balanced_accuracy", "macro_f1",
                                                                 "kappa", "mcc", "macro_roc_auc")) -> dict:
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < prob.shape[1]:
            continue
        m = classification_metrics(y[idx], prob[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def mcnemar(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0  # kesin (exact) McNemar
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": float(p)}


def temperature_scale(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Sıcaklık yalnızca doğrulama kümesinde öğrenilir."""
    t = torch.zeros(1, requires_grad=True)
    lv, yv = torch.tensor(logits_val, dtype=torch.float32), torch.tensor(y_val)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lv / t.exp(), yv)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.exp())


@torch.no_grad()
def latency_ms(model, example: torch.Tensor, n: int = 110, warmup: int = 10) -> dict:
    """batch size 1 ile medyan ve %95 gecikme; ilk 10 ısınma çalıştırması dışarıda."""
    model.eval()
    times = []
    sync = torch.cuda.synchronize if example.is_cuda else (lambda: None)
    for i in range(n):
        sync(); t0 = time.perf_counter()
        model(example)
        sync()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return {"latency_median_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95))}
