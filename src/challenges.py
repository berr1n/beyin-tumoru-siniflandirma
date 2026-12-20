"""Zorlayıcı görevler (en az ikisi zorunlu).

    python -m src.challenges robustness --runs efficientnet_b0_s42 mwca_net_s42
    python -m src.challenges selective  --runs efficientnet_b0_s42 mwca_net_s42
    python -m src.challenges quantize   --run efficientnet_b0_s42

1) Bozulmalara dayanıklılık: Gaussian gürültü, Rician gürültü (MR'a özgü), bulanıklık,
   JPEG sıkıştırma, kontrast değişimi, bias field (MR yoğunluk homojensizliği); 3 şiddet.
   Bozulmalar yalnızca test görüntülerine, ön işlemeden önce [0,1] yoğunluk uzayında uygulanır.
2) Seçici tahmin: eşik doğrulamada seçilir, testte kapsama-hata eğrisi.
3) INT8 dinamik nicemleme: doğruluk, boyut ve gecikme değişimi.
"""
from __future__ import annotations

import argparse
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from .config import OUT_DIR, PROC_DIR, SPLIT_DIR  # noqa: E402
from .dataset import build_transforms, intensity_normalize, load_uint16  # noqa: E402
from .metrics import classification_metrics, latency_ms  # noqa: E402
from .utils import save_json  # noqa: E402
from .xai import load_run  # noqa: E402

CH = OUT_DIR / "challenges"
SEVERITIES = {
    "gaussian_noise": [0.02, 0.05, 0.10],
    "rician_noise": [0.02, 0.05, 0.10],
    "gaussian_blur": [1.0, 2.0, 3.0],
    "jpeg": [50, 25, 10],
    "contrast": [0.8, 0.6, 0.4],
    "bias_field": [0.2, 0.4, 0.6],
}


def corrupt(img01: np.ndarray, kind: str, s: float, rng) -> np.ndarray:
    x = img01.astype(np.float32)
    if kind == "gaussian_noise":
        x = x + rng.normal(0, s, x.shape)
    elif kind == "rician_noise":
        x = np.sqrt((x + rng.normal(0, s, x.shape)) ** 2 + rng.normal(0, s, x.shape) ** 2)
    elif kind == "gaussian_blur":
        x = np.array(Image.fromarray((x * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(s))) / 255.0
    elif kind == "jpeg":
        buf = io.BytesIO(); Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).save(buf, "JPEG", quality=int(s))
        x = np.array(Image.open(buf)) / 255.0
    elif kind == "contrast":
        x = (x - x.mean()) * s + x.mean()
    elif kind == "bias_field":
        h, w = x.shape
        yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
        a, b = rng.uniform(-1, 1, 2)
        field = 1 + s * (a * xx + b * yy + 0.5 * (xx ** 2 - yy ** 2))
        x = x * field
    return np.clip(x, 0, 1).astype(np.float32)


@torch.no_grad()
def eval_corrupted(run, kind, s):
    model, ck, _ = load_run(run)
    df = pd.read_csv(SPLIT_DIR / "test.csv", dtype={"id": str})
    tf = build_transforms(ck["size"], False, ck["mean"], ck["std"], normalize=ck["mode"] == "pct")
    rng = np.random.default_rng(42)
    probs, ys = [], []
    for _, r in df.iterrows():
        raw = load_uint16(PROC_DIR / r["image"])
        lo, hi = np.percentile(raw, [0.5, 99.5])
        x01 = np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1)
        if kind != "clean":
            x01 = corrupt(x01, kind, s, rng)
        # özgün model ham ölçek bekler: bozulmuş görüntü aynı ham aralığa geri taşınır
        x = x01 if ck["mode"] == "pct" else intensity_normalize(x01 * (hi - lo) + lo, "raw", ck["raw_scale"])
        t = tf(torch.from_numpy(x.astype(np.float32))[None].repeat(3, 1, 1))[None]
        probs.append(torch.softmax(model(t), 1)[0].numpy()); ys.append(int(r["y"]))
    return classification_metrics(np.array(ys), np.array(probs))


def robustness(runs):
    CH.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        clean = eval_corrupted(run, "clean", 0)
        rows.append({"run": run, "corruption": "clean", "severity": 0, "macro_f1": clean["macro_f1"], "accuracy": clean["accuracy"]})
        for kind, levels in SEVERITIES.items():
            for lv, s in enumerate(levels, 1):
                m = eval_corrupted(run, kind, s)
                rows.append({"run": run, "corruption": kind, "severity": lv, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(CH / "robustness.csv", index=False)
    kinds = list(SEVERITIES)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, kind in zip(axes.ravel(), kinds):
        for k, run in enumerate(runs):
            d = df[(df.run == run) & ((df.corruption == kind) | (df.corruption == "clean"))].sort_values("severity")
            ax.plot(d.severity, d.macro_f1, ["-o", "--s", ":^"][k % 3], label=run)
        ax.set_title(kind); ax.set_xticks([0, 1, 2, 3]); ax.set_xlabel("Şiddet (0 = temiz)"); ax.set_ylabel("Test macro F1")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Bozulmalara dayanıklılık (test kümesi)"); fig.tight_layout()
    fig.savefig(CH / "fig_robustness.png", dpi=300); plt.close(fig)


def selective(runs):
    CH.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    out = {}
    for k, run in enumerate(runs):
        v = np.load(OUT_DIR / "runs" / run / "val_preds.npz"); t = np.load(OUT_DIR / "runs" / run / "test_preds.npz")
        # eşik: doğrulamada seçici hata <= %1 olan en düşük güven eşiği (yoksa en iyi hata)
        cands = np.unique(v["prob"].max(1))
        best_thr = None
        for thr in np.sort(cands):
            keep = v["prob"].max(1) >= thr
            if keep.sum() and (v["prob"][keep].argmax(1) != v["y"][keep]).mean() <= 0.01:
                best_thr = float(thr); break
        best_thr = best_thr if best_thr is not None else float(np.quantile(cands, 0.5))
        conf, err = t["prob"].max(1), t["prob"].argmax(1) != t["y"]
        order = np.argsort(-conf)
        cov = np.arange(1, len(conf) + 1) / len(conf)
        risk = np.cumsum(err[order]) / np.arange(1, len(conf) + 1)
        ax.plot(cov, risk, ["-", "--", ":"][k % 3], label=run)
        keep = conf >= best_thr
        out[run] = {"threshold_from_val": best_thr, "test_coverage": float(keep.mean()),
                    "test_selective_error": float(err[keep].mean()) if keep.any() else None,
                    "test_full_error": float(err.mean()), "aurc": float(np.trapezoid(risk, cov))}
        ax.scatter([keep.mean()], [err[keep].mean() if keep.any() else 0], marker="x", color="k")
    ax.set_xlabel("Kapsama"); ax.set_ylabel("Hata oranı (kabul edilenlerde)"); ax.legend(fontsize=7)
    ax.set_title("Seçici tahmin: kapsama-hata eğrisi (test)\nx: doğrulamada seçilen eşik")
    fig.tight_layout(); fig.savefig(CH / "fig_selective.png", dpi=300); plt.close(fig)
    save_json(out, CH / "selective.json"); print(out)


def quantize(run):
    model, ck, ds = load_run(run)
    q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    res = {}
    for name, m in [("fp32", model), ("int8_dynamic", q)]:
        probs, ys = [], []
        with torch.no_grad():
            for i in range(len(ds)):
                x, y, _ = ds[i]
                probs.append(torch.softmax(m(x[None]), 1)[0].numpy()); ys.append(y)
        buf = io.BytesIO(); torch.save(m.state_dict(), buf)
        res[name] = {"macro_f1": classification_metrics(np.array(ys), np.array(probs))["macro_f1"],
                     "size_mb": buf.getbuffer().nbytes / 2**20, **latency_ms(m, ds[0][0][None])}
    CH.mkdir(parents=True, exist_ok=True); save_json(res, CH / f"quantize_{run}.json"); print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["robustness", "selective", "quantize"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--run")
    a = ap.parse_args()
    {"robustness": lambda: robustness(a.runs), "selective": lambda: selective(a.runs),
     "quantize": lambda: quantize(a.run)}[a.task]()
