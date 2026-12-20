"""Aşama 7-8 değerlendirme: şekiller, ana tablo, güven aralığı, kalibrasyon, McNemar.

    python -m src.evaluate data-figures
    python -m src.evaluate model-figures --run efficientnet_b0_s42 --label "EfficientNet-B0"
    python -m src.evaluate final --best efficientnet_b0_s42 --second deit_small_s42 \
        --full mwca_net_s42 --ablated mwca_net_nocoord_s42
    python -m src.evaluate table
Bütün şekiller 300 dpi PNG olarak outputs/figures altına yazılır.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, auc  # noqa: E402

from .config import CLASS_NAMES, OUT_DIR, PROC_DIR, RESULTS_CSV, SPLIT_DIR  # noqa: E402
from .dataset import build_transforms, intensity_normalize, load_uint16  # noqa: E402
from .metrics import (bootstrap_ci, classification_metrics, mcnemar, reliability_bins,  # noqa: E402
                      temperature_scale)
from .utils import save_json  # noqa: E402

FIG = OUT_DIR / "figures"
DPI = 300
COLORS = ["#1f77b4", "#d62728", "#2ca02c"]       # sınıf sırası sabit: menenjiyom, glioma, hipofiz
STYLES = ["-", "--", ":"]                         # yalnız renge dayanmamak için çizgi biçimi
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("şekil:", FIG / name)


def load_preds(run, split):
    d = np.load(OUT_DIR / "runs" / run / f"{split}_preds.npz")
    return {k: d[k] for k in d.files}


# ------------------------------------------------------------------ veri şekilleri
def data_figures():
    sp = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv", dtype={"id": str, "pid": str}) for s in ["train", "val", "test"]}
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    x = np.arange(len(CLASS_NAMES))
    for i, (s, hatch) in enumerate(zip(sp, ["", "//", ".."])):
        cnt = sp[s]["y"].value_counts().reindex(range(3), fill_value=0)
        bars = ax.bar(x + (i - 1) * 0.27, cnt.values, 0.27, label=f"{s} ({sp[s].pid.nunique()} hasta)",
                      hatch=hatch, edgecolor="black", color=["#4c72b0", "#dd8452", "#55a868"][i])
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, CLASS_NAMES); ax.set_ylabel("Görüntü sayısı"); ax.legend()
    ax.set_title("Bölmelere göre sınıf dağılımı")
    save(fig, "fig_class_distribution.png")

    df = sp["train"]
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for c in range(3):
        sub = df[df.y == c].sample(4, random_state=42)
        for j, (_, r) in enumerate(sub.iterrows()):
            img = intensity_normalize(load_uint16(PROC_DIR / r["image"]))
            m = np.array(plt.imread(PROC_DIR / r["mask"])) > 0
            axes[c, j].imshow(img, cmap="gray"); axes[c, j].contour(m, colors="yellow", linewidths=0.6)
            axes[c, j].set_title(f"{CLASS_NAMES[c]} | {r['pid']}", fontsize=8); axes[c, j].axis("off")
    fig.suptitle("Örnek görüntüler (sarı: tümör maskesi sınırı)")
    save(fig, "fig_samples.png")

    tf = build_transforms(224, True, normalize=False)
    r = df.sample(1, random_state=1).iloc[0]
    x0 = torch.from_numpy(intensity_normalize(load_uint16(PROC_DIR / r["image"])).astype(np.float32))[None]
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6))
    axes[0].imshow(build_transforms(224, False, normalize=False)(x0)[0], cmap="gray"); axes[0].set_title("Özgün")
    torch.manual_seed(0)
    for k in range(1, 5):
        axes[k].imshow(tf(x0)[0], cmap="gray"); axes[k].set_title(f"Artırılmış {k}")
    for a in axes:
        a.axis("off")
    save(fig, "fig_augmentation.png")

    meta = pd.read_csv(PROC_DIR / "metadata.csv", dtype={"id": str})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for c in range(3):
        axes[0].hist(meta[meta.y == c]["max"], 40, alpha=0.5, label=CLASS_NAMES[c], color=COLORS[c])
        axes[1].hist(meta[meta.y == c]["mask_frac"] * 100, 40, alpha=0.5, label=CLASS_NAMES[c], color=COLORS[c])
    axes[0].set_xlabel("En yüksek piksel değeri (16 bit)"); axes[1].set_xlabel("Tümör alanı (% görüntü)")
    for a in axes:
        a.set_ylabel("Görüntü sayısı"); a.legend()
    save(fig, "fig_intensity_tumorsize.png")


# ------------------------------------------------------------------ model şekilleri
def curves(run, label):
    h = pd.read_csv(OUT_DIR / "runs" / run / "history.csv")
    best = h.loc[h.val_macro_f1.idxmax(), "epoch"]
    ft = h[h.phase == "finetune"].epoch.min() if (h.phase == "finetune").any() else None
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, key, name in [(ax[0], "acc", "Accuracy"), (ax[1], "loss", "Loss")]:
        a.plot(h.epoch, h[f"train_{key}"], "-o", ms=3, label="Eğitim")
        a.plot(h.epoch, h[f"val_{key}"], "--s", ms=3, label="Doğrulama")
        a.axvline(best, color="k", ls=":", label=f"En iyi epoch ({best})")
        a.axvline(h.epoch.max(), color="gray", ls="-.", lw=0.8, label=f"Durdurma ({h.epoch.max()})")
        if ft:
            a.axvspan(0.5, ft - 0.5, color="gray", alpha=0.1, label="Dondurulmuş omurga")
        a.set_xlabel("Epoch"); a.set_ylabel(name); a.legend(fontsize=7)
    fig.suptitle(f"{label}: eğitim ve doğrulama eğrileri")
    save(fig, f"fig_curves_{run}.png")


def cm_plot(y, prob, label, tag):
    cm = confusion_matrix(y, prob.argmax(1), labels=range(3))
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]*100:.1f}%\n(n={cm[i, j]})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(3), CLASS_NAMES); ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("Tahmin edilen sınıf"); ax.set_ylabel("Gerçek sınıf"); ax.grid(False)
    fig.colorbar(im, fraction=0.046); ax.set_title(f"{label} (test, satır normalize)", fontsize=9)
    save(fig, f"fig_cm_{tag}.png")


def roc_pr(y, prob, label, tag):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    yb = np.eye(3)[y]
    grid = np.linspace(0, 1, 200); tprs, precs = [], []
    for c in range(3):
        fpr, tpr, _ = roc_curve(yb[:, c], prob[:, c]); tprs.append(np.interp(grid, fpr, tpr))
        ax[0].plot(fpr, tpr, STYLES[c], color=COLORS[c], label=f"{CLASS_NAMES[c]} (AUC={auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(yb[:, c], prob[:, c]); precs.append(np.interp(grid, rc[::-1], pr[::-1]))
        ax[1].plot(rc, pr, STYLES[c], color=COLORS[c], label=f"{CLASS_NAMES[c]} (AP={auc(rc, pr):.3f})")
    ax[0].plot(grid, np.mean(tprs, 0), "k-", lw=2, label=f"Macro ort. (AUC={auc(grid, np.mean(tprs, 0)):.3f})")
    ax[1].plot(grid, np.mean(precs, 0), "k-", lw=2, label="Macro ort.")
    ax[0].plot([0, 1], [0, 1], color="gray", lw=0.8)
    ax[0].set_xlabel("Yanlış pozitif oranı"); ax[0].set_ylabel("Doğru pozitif oranı (duyarlılık)")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    for a in ax:
        a.legend(fontsize=7, loc="lower right" if a is ax[0] else "lower left")
    fig.suptitle(f"{label}: one-vs-rest ROC ve PR eğrileri (test)")
    save(fig, f"fig_rocpr_{tag}.png")


def model_figures(run, label):
    curves(run, label)
    t = load_preds(run, "test")
    cm_plot(t["y"], t["prob"], label, run)
    roc_pr(t["y"], t["prob"], label, run)


# ------------------------------------------------------------------ son değerlendirme
def reliability(y, prob, prob_ts, label, tag):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for p, name, st in [(prob, "Önce", "-o"), (prob_ts, "Sıcaklık ölçekleme sonrası", "--s")]:
        bins, acc, cf, cnt = reliability_bins(y, p)
        ax.plot(cf, acc, st, ms=4, label=name)
    ax.plot([0, 1], [0, 1], "k:", label="Mükemmel kalibrasyon")
    ax.set_xlabel("Ortalama güven (15 eşit aralık)"); ax.set_ylabel("Doğruluk"); ax.legend(fontsize=8)
    ax.set_title(f"{label}: güvenilirlik diyagramı (test)", fontsize=9)
    save(fig, f"fig_reliability_{tag}.png")


def final(best, second, full, ablated):
    vb, tb = load_preds(best, "val"), load_preds(best, "test")
    T = temperature_scale(vb["logits"], vb["y"])
    prob_ts = torch.softmax(torch.tensor(tb["logits"]) / T, 1).numpy()
    m_before, m_after = classification_metrics(tb["y"], tb["prob"]), classification_metrics(tb["y"], prob_ts)
    reliability(tb["y"], tb["prob"], prob_ts, best, best)
    out = {
        "best_model": best,
        "test_metrics": m_before,
        "bootstrap_95ci": bootstrap_ci(tb["y"], tb["prob"], 1000),
        "temperature": T,
        "calibration": {"ece_before": m_before["ece"], "ece_after": m_after["ece"],
                        "brier_before": m_before["brier"], "brier_after": m_after["brier"]},
    }
    if second:
        ts = load_preds(second, "test")
        out["mcnemar_best_vs_second"] = {"a": best, "b": second, **mcnemar(tb["y"], tb["prob"].argmax(1), ts["prob"].argmax(1))}
    if full and ablated:
        tf_, ta = load_preds(full, "test"), load_preds(ablated, "test")
        out["mcnemar_full_vs_ablation"] = {"a": full, "b": ablated, **mcnemar(tf_["y"], tf_["prob"].argmax(1), ta["prob"].argmax(1))}
    save_json(out, OUT_DIR / "final_evaluation.json")
    print(json.dumps(out, indent=2, default=float))


def table():
    """Ana karşılaştırma tablosu: test ölçütleri, çoklu tohumda ortalama ± std."""
    df = pd.read_csv(RESULTS_CSV)
    df = df[df.columns[~df.columns.str.contains("hpo_t")]]
    cols = ["test_accuracy", "test_balanced_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1",
            "test_kappa", "test_mcc", "test_macro_roc_auc", "params", "model_size_mb", "latency_median_ms"]
    cols = [c for c in cols if c in df]
    g = df.dropna(subset=["test_macro_f1"]).groupby(["model", "family", "input_size"], dropna=False)
    mean, std, n = g[cols].mean(), g[cols].std(), g.size()
    out = mean.copy().astype(object)
    for c in cols:
        out[c] = [f"{m:.4f} ± {s:.4f}" if k > 1 and not np.isnan(s) else f"{m:.4f}"
                  for m, s, k in zip(mean[c], std[c], n)]
    out["n_seeds"] = n
    out = out.reset_index().sort_values("model")
    out.to_csv(OUT_DIR / "main_table.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data-figures")
    m = sub.add_parser("model-figures"); m.add_argument("--run", required=True); m.add_argument("--label", default=None)
    f = sub.add_parser("final")
    for k in ["best", "second", "full", "ablated"]:
        f.add_argument(f"--{k}", default=None)
    sub.add_parser("table")
    a = ap.parse_args()
    if a.cmd == "data-figures":
        data_figures()
    elif a.cmd == "model-figures":
        model_figures(a.run, a.label or a.run)
    elif a.cmd == "final":
        final(a.best, a.second, a.full, a.ablated)
    else:
        table()
