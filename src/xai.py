"""Açıklanabilirlik ve hata analizi.

    python -m src.xai --runs efficientnet_b0_s42 mwca_net_s42 --n-per-class 7

Üretilenler (outputs/xai):
- Grad-CAM ve Integrated Gradients haritaları, aynı test görüntülerinde iki model yan yana
  (her sınıftan doğru ve yanlış örnekler; toplam >= 20 görüntü)
- Maske örtüşmesi: haritanın tümör maskesi içindeki enerji oranı, pointing game, en önemli
  %10 pikselin maske ile IoU değeri
- Model parametre rastgeleleştirme testi (üst katmandan aşağı ardışık rastgeleleştirme,
  özgün harita ile Spearman korelasyonu)
- Silme eğrisi: en önemli bölgeler adım adım silinirken doğru sınıf olasılığı
- En sık karışan sınıf çiftleri ve >= 10 yanlış örneğin ızgarası
- DeiT için attention rollout
"""
from __future__ import annotations

import argparse
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from .config import CLASS_NAMES, OUT_DIR, SPLIT_DIR  # noqa: E402
from .dataset import BrainTumorDataset  # noqa: E402
from .models import build_model  # noqa: E402
from .utils import save_json  # noqa: E402

XAI = OUT_DIR / "xai"
TARGET_LAYERS = {
    "simple_cnn": "features", "residual_cnn": "layers", "resnet50": "layer4", "densenet121": "features",
    "efficientnet_b0": "bn2", "efficientnet_b3": "bn2", "mobilenetv3_large": "blocks", "convnext_tiny": "stages",
    "inception_v3": "Mixed_7c", "mwca_net": "proj", "hybrid_fusion": "a.bn2",
}


def load_run(run):
    ck = torch.load(OUT_DIR / "runs" / run / "model_full.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["model"], pretrained=False, drop=ck["drop"], **ck["kwargs"])
    m.load_state_dict(ck["state_dict"]); m.eval()
    ds = BrainTumorDataset(SPLIT_DIR / "test.csv", size=ck["size"], mode=ck["mode"], raw_scale=ck["raw_scale"],
                           mean=ck["mean"], std=ck["std"], return_mask=True)
    return m, ck, ds


def get_module(model, name):
    mod = model
    for part in name.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    if isinstance(mod, (torch.nn.Sequential, torch.nn.ModuleList)) and name in {"proj"}:
        mod = mod[-1]
    elif isinstance(mod, torch.nn.Sequential) and name in {"stages", "blocks", "layers"}:
        mod = mod[-1]
    return mod


def gradcam(model, layer, x, cls):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    out = model(x)
    out[0, cls].backward()
    h1.remove(); h2.remove()
    a, g = acts["a"], grads["g"]
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp_min(1e-8)).detach().numpy()


def integrated_gradients(model, x, cls, steps=32):
    base = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, steps).view(-1, 1, 1, 1)
    xs = (base + alphas * (x - base)).requires_grad_(True)
    out = model(xs)[:, cls].sum()
    g = torch.autograd.grad(out, xs)[0].mean(0, keepdim=True)
    ig = ((x - base) * g).abs().sum(1)[0]
    ig = F.avg_pool2d(ig[None, None], 7, 1, 3)[0, 0]       # görselleştirme için hafif yumuşatma
    ig = ig - ig.min()
    return (ig / ig.max().clamp_min(1e-8)).numpy()


def attention_rollout(model, x):
    """DeiT/ViT için attention rollout (Abnar ve Zuidema, 2020)."""
    attns = []
    hooks = []
    for blk in model.blocks:
        def hook(m, i, o, store=attns):
            B, N, C = i[0].shape
            qkv = m.qkv(i[0]).reshape(B, N, 3, m.num_heads, C // m.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            store.append(((q @ k.transpose(-2, -1)) * m.scale).softmax(-1).mean(1))
        hooks.append(blk.attn.register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    R = torch.eye(attns[0].shape[-1])
    for A in attns:
        A = 0.5 * A[0] + 0.5 * torch.eye(A.shape[-1])
        R = (A / A.sum(-1, keepdim=True)) @ R
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    m = R[0, n_prefix:]
    s = int(m.numel() ** 0.5)
    m = F.interpolate(m.reshape(1, 1, s, s), size=x.shape[-2:], mode="bilinear")[0, 0]
    return ((m - m.min()) / (m.max() - m.min() + 1e-8)).numpy()


def mask_agreement(cam, mask):
    mask = mask.astype(bool)
    energy = cam[mask].sum() / max(cam.sum(), 1e-8)
    peak = np.unravel_index(cam.argmax(), cam.shape)
    top = cam >= np.quantile(cam, 0.9)
    iou = (top & mask).sum() / max((top | mask).sum(), 1)
    return {"energy_in_mask": float(energy), "pointing_hit": bool(mask[peak]), "iou_top10": float(iou),
            "mask_area_frac": float(mask.mean())}


def randomization_test(model, layer_name, x, cls, n_layers=5):
    """Üstten aşağı ardışık parametre rastgeleleştirme; harita benzerliği düşmelidir."""
    ref = gradcam(model, get_module(model, layer_name), x, cls)
    m = copy.deepcopy(model)
    params = [mod for mod in m.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))][::-1]
    rows = [{"randomized_layers": 0, "spearman": 1.0}]
    torch.manual_seed(0)
    step = max(1, len(params) // n_layers)
    for k in range(1, n_layers + 1):
        for mod in params[(k - 1) * step:k * step]:
            torch.nn.init.normal_(mod.weight, 0, 0.02)
        cam = gradcam(m, get_module(m, layer_name), x, cls)
        rows.append({"randomized_layers": k * step, "spearman": float(spearmanr(ref.ravel(), cam.ravel())[0])})
    return rows


@torch.no_grad()
def deletion_curve(model, x, cam, cls, steps=10, fill=None):
    order = np.argsort(-cam.ravel())
    n = len(order)
    fill = x.mean() if fill is None else fill
    probs = []
    for k in range(steps + 1):
        xx = x.clone().view(1, x.shape[1], -1)
        xx[..., order[: int(n * k / steps)]] = fill
        probs.append(float(torch.softmax(model(xx.view_as(x)), 1)[0, cls]))
    return probs


def overlay(ax, img, cam, title, mask=None):
    ax.imshow(img, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.4)
    if mask is not None:
        ax.contour(mask, colors="white", linewidths=0.6)
    ax.set_title(title, fontsize=7); ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="karşılaştırılacak çalıştırmalar (ilki referans)")
    ap.add_argument("--n-per-class", type=int, default=7)
    ap.add_argument("--vit-run", default=None)
    a = ap.parse_args()
    XAI.mkdir(parents=True, exist_ok=True)
    loaded = {r: load_run(r) for r in a.runs}
    ref = a.runs[0]
    preds = {r: np.load(OUT_DIR / "runs" / r / "test_preds.npz") for r in a.runs}
    y, p0 = preds[ref]["y"], preds[ref]["prob"].argmax(1)

    # örnek seçimi: her sınıftan doğru ve yanlış örnekler (tohum 42)
    rng = np.random.default_rng(42)
    idx = []
    for c in range(3):
        right, wrong = np.where((y == c) & (p0 == c))[0], np.where((y == c) & (p0 != c))[0]
        k_w = min(len(wrong), max(2, a.n_per_class // 3))
        idx += list(rng.choice(wrong, k_w, replace=False)) if k_w else []
        idx += list(rng.choice(right, min(len(right), a.n_per_class - k_w), replace=False))
    rows, del_curves, rand_rows = [], {r: [] for r in a.runs}, []
    ncol = 1 + 2 * len(a.runs)
    for chunk_start in range(0, len(idx), 6):
        chunk = idx[chunk_start:chunk_start + 6]
        fig, axes = plt.subplots(len(chunk), ncol, figsize=(2.0 * ncol, 2.1 * len(chunk)), squeeze=False)
        for i, j in enumerate(chunk):
            for ci, r in enumerate(a.runs):
                model, ck, ds = loaded[r]
                x, yy, mask = ds[j]
                x = x[None]
                pr = int(preds[r]["prob"][j].argmax())
                cam = gradcam(model, get_module(model, TARGET_LAYERS[ck["model"]]), x, pr)
                ig = integrated_gradients(model, x, pr)
                img = x[0, 0].numpy()
                if ci == 0:
                    axes[i, 0].imshow(img, cmap="gray"); axes[i, 0].contour(mask.numpy(), colors="yellow", linewidths=0.6)
                    axes[i, 0].set_title(f"gerçek: {CLASS_NAMES[yy]}", fontsize=7); axes[i, 0].axis("off")
                tag = "✓" if pr == yy else "✗"
                overlay(axes[i, 1 + 2 * ci], img, cam, f"{r} Grad-CAM\n{tag} {CLASS_NAMES[pr]}", mask.numpy())
                overlay(axes[i, 2 + 2 * ci], img, ig, f"{r} IG", mask.numpy())
                for meth, hm in [("gradcam", cam), ("ig", ig)]:
                    rows.append({"run": r, "index": int(j), "true": CLASS_NAMES[yy], "pred": CLASS_NAMES[pr],
                                 "correct": pr == yy, "method": meth, **mask_agreement(hm, mask.numpy())})
                del_curves[r].append(deletion_curve(model, x, cam, yy))
                if chunk_start == 0 and i < 3:
                    for rr in randomization_test(model, TARGET_LAYERS[ck["model"]], x, pr):
                        rand_rows.append({"run": r, "index": int(j), **rr})
        fig.tight_layout(); fig.savefig(XAI / f"fig_xai_side_by_side_{chunk_start // 6}.png", dpi=200); plt.close(fig)

    agree = pd.DataFrame(rows)
    agree.to_csv(XAI / "mask_agreement.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(XAI / "randomization_test.csv", index=False)
    summary = agree.groupby(["run", "method", "correct"])[["energy_in_mask", "pointing_hit", "iou_top10"]].mean()
    print(summary)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, r in enumerate(a.runs):
        dc = np.array(del_curves[r])
        ax[0].plot(np.linspace(0, 100, dc.shape[1]), dc.mean(0), ["-o", "--s", ":^"][k % 3], ms=3,
                   label=f"{r} (AUC={np.trapezoid(dc.mean(0), dx=1 / (dc.shape[1] - 1)):.3f})")
    ax[0].set_xlabel("Silinen en önemli piksel (%)"); ax[0].set_ylabel("Doğru sınıf olasılığı"); ax[0].legend(fontsize=7)
    ax[0].set_title("Silme eğrisi (Grad-CAM)")
    rd = pd.DataFrame(rand_rows)
    for k, r in enumerate(a.runs):
        g = rd[rd.run == r].groupby("randomized_layers")["spearman"].mean()
        ax[1].plot(g.index, g.values, ["-o", "--s", ":^"][k % 3], label=r)
    ax[1].set_xlabel("Rastgeleleştirilen katman sayısı (üstten)"); ax[1].set_ylabel("Spearman (özgün harita ile)")
    ax[1].set_title("Parametre rastgeleleştirme testi"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(XAI / "fig_xai_reliability.png", dpi=300); plt.close(fig)

    # hata analizi: en sık karışan çiftler ve 10+ yanlış örnek
    cm = confusion_matrix(y, p0, labels=range(3)); np.fill_diagonal(cm, 0)
    pairs = sorted([(cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(3) for j in range(3) if i != j], reverse=True)
    wrong = np.where(y != p0)[0][:12]
    if len(wrong):
        model, ck, ds = loaded[ref]
        cols = 4; rws = int(np.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(2.4 * cols, 2.5 * rws), squeeze=False)
        for k, j in enumerate(wrong):
            x, yy, mask = ds[j]
            cam = gradcam(model, get_module(model, TARGET_LAYERS[ck["model"]]), x[None], int(p0[j]))
            conf = preds[ref]["prob"][j].max()
            overlay(axes[k // cols, k % cols], x[0].numpy(), cam,
                    f"#{j} gerçek {CLASS_NAMES[yy]}\ntahmin {CLASS_NAMES[p0[j]]} ({conf:.2f})", mask.numpy())
        for k in range(len(wrong), rws * cols):
            axes[k // cols, k % cols].axis("off")
        fig.tight_layout(); fig.savefig(XAI / f"fig_errors_{ref}.png", dpi=200); plt.close(fig)
    save_json({"most_confused_pairs": [{"count": int(c), "true": t, "pred": p} for c, t, p in pairs],
               "wrong_indices": [int(w) for w in wrong]}, XAI / "error_analysis.json")

    if a.vit_run:
        model, ck, ds = load_run(a.vit_run)
        fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
        for k, j in enumerate(idx[:6]):
            x, yy, mask = ds[j]
            ro = attention_rollout(model, x[None])
            axes[0, k].imshow(x[0].numpy(), cmap="gray"); axes[0, k].axis("off"); axes[0, k].set_title(CLASS_NAMES[yy], fontsize=8)
            overlay(axes[1, k], x[0].numpy(), ro, "attention rollout", mask.numpy())
        fig.tight_layout(); fig.savefig(XAI / "fig_attention_rollout.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
