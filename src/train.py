"""Aşama 4: Ortak protokolle model eğitimi.

Örnek:
    python -m src.train --model efficientnet_b0 --seed 42
    python -m src.train --model mwca_net --seed 42 --no-window      # ablasyon
    python -m src.train --model resnet50 --seed 42 --eval-test       # son değerlendirme

Protokol (bütün modellerde aynı):
- Erken durdurma doğrulama macro F1'e göre, en iyi ağırlık geri yüklenir.
- Düzenlileştirme: dropout, AdamW weight decay, label smoothing, veri artırma, cosine LR.
- Transfer öğrenmede önce dondurulmuş omurga (freeze_epochs), sonra son katmanların fine tuning'i.
- Test kümesi yalnızca --eval-test verildiğinde (bütün seçimler bittikten sonra) değerlendirilir.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import CLASS_NAMES, OUT_DIR, RESULTS_CSV
from .dataset import compute_raw_scale, make_loaders
from .losses import FocalLoss
from .metrics import classification_metrics, latency_ms
from .models import REGISTRY, build_model, count_params, data_config, freeze_backbone, input_mode, set_finetune
from .utils import append_row, get_device, save_json, set_seed


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--freeze-epochs", type=int, default=5)
    ap.add_argument("--unfreeze-frac", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--balance", default="none", choices=["none", "weights", "sampler", "focal"])
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--frac", type=float, default=1.0, help="eğitim kümesi oranı (veri verimliliği)")
    ap.add_argument("--fusion", default="concat", choices=["concat", "gated"])
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-coord-att", action="store_true")
    ap.add_argument("--no-multiscale", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_CSV)
    ap.add_argument("--no-log", action="store_true", help="results.csv'ye yazma (HPO denemeleri)")
    return ap.parse_args(argv)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        ys.append(y)
    lg = torch.cat(logits).numpy()
    return lg, torch.softmax(torch.tensor(lg), 1).numpy(), torch.cat(ys).numpy()


def make_optimizer(model, args, phase):
    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.head_lr if phase == "frozen" else args.lr
    return torch.optim.AdamW(params, lr=lr, weight_decay=args.wd)


def run(args) -> dict:
    set_seed(args.seed)
    device = get_device(args.device)
    family, _, pretrained = REGISTRY[args.model]
    pretrained = pretrained and not os.environ.get("YZ_NO_PRETRAINED")  # yalnız duman testi için
    mean, std = data_config(args.model)
    mode = input_mode(args.model)
    raw_scale = compute_raw_scale() if mode == "raw" else 1.0
    tl, vl, sl = make_loaders(args.size, args.batch, mean, std, mode, raw_scale,
                              "sampler" if args.balance == "sampler" else "none", args.frac, args.seed, args.workers)

    kw = {}
    if args.model == "mwca_net":
        kw = dict(use_window=not args.no_window, use_coord_att=not args.no_coord_att, use_multiscale=not args.no_multiscale)
    if args.model == "hybrid_fusion":
        kw = dict(fusion=args.fusion)
    model = build_model(args.model, pretrained=pretrained, drop=args.drop, **kw).to(device)

    counts = np.bincount(tl.dataset.labels, minlength=len(CLASS_NAMES))
    w = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)
    if args.balance == "focal":
        crit = FocalLoss(2.0, w, args.label_smoothing)
    else:
        crit = nn.CrossEntropyLoss(weight=w if args.balance == "weights" else None, label_smoothing=args.label_smoothing)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    two_phase = pretrained and args.freeze_epochs > 0
    phase = "frozen" if two_phase else "full"
    if two_phase:
        freeze_backbone(model, args.model)
    opt = make_optimizer(model, args, phase)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.freeze_epochs if two_phase else args.epochs, 1))

    name = args.model + (f"_{args.tag}" if args.tag else "")
    run_dir = args.out / "runs" / f"{name}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    hist, best_f1, best_ep, wait = [], -1.0, -1, 0
    t_start = time.time()
    for ep in range(args.epochs):
        if two_phase and ep == args.freeze_epochs:  # fine tuning aşamasına geç
            phase = "finetune"
            set_finetune(model, args.model, args.unfreeze_frac)
            opt = make_optimizer(model, args, phase)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs - ep, 1))
            wait = 0
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        sched.step()
        vlog, vprob, vy = predict(model, vl, device)
        vloss = nn.functional.cross_entropy(torch.tensor(vlog), torch.tensor(vy)).item()
        vm = classification_metrics(vy, vprob)
        hist.append({"epoch": ep + 1, "phase": phase, "train_loss": tot / n, "train_acc": correct / n,
                     "val_loss": vloss, "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"],
                     "val_balanced_accuracy": vm["balanced_accuracy"]})
        print(f"[{name} s{args.seed}] ep {ep+1:02d} {phase:8s} tl {tot/n:.4f} ta {correct/n:.4f} "
              f"vl {vloss:.4f} va {vm['accuracy']:.4f} vF1 {vm['macro_f1']:.4f}", flush=True)
        if vm["macro_f1"] > best_f1 + 1e-4:
            best_f1, best_ep, wait = vm["macro_f1"], ep + 1, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            wait += 1
            # dondurulmuş aşamada erken durdurma yok, fine tuning'e mutlaka geçilir
            if wait >= args.patience and not (two_phase and phase == "frozen"):
                break
    train_time = time.time() - t_start
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))  # en iyi ağırlığı geri yükle
    vlog, vprob, vy = predict(model, vl, device)
    res = {"model": name, "family": family, "seed": args.seed, "input_size": args.size,
           "params": count_params(model),
           "epochs_run": len(hist), "best_epoch": best_ep, "batch": args.batch, "optimizer": "AdamW",
           "lr": args.lr, "head_lr": args.head_lr, "weight_decay": args.wd, "dropout": args.drop,
           "label_smoothing": args.label_smoothing, "balance": args.balance, "loss": "focal" if args.balance == "focal" else "cross_entropy",
           "freeze_epochs": args.freeze_epochs if two_phase else 0, "unfreeze_frac": args.unfreeze_frac,
           "train_frac": args.frac, "stopping": f"val_macro_f1 patience={args.patience}",
           "train_time_s": train_time, "device": str(device)}
    res.update(classification_metrics(vy, vprob, "val_"))
    np.savez(run_dir / "val_preds.npz", logits=vlog, prob=vprob, y=vy)
    if args.eval_test:
        slog, sprob, sy = predict(model, sl, device)
        res.update(classification_metrics(sy, sprob, "test_"))
        np.savez(run_dir / "test_preds.npz", logits=slog, prob=sprob, y=sy)
    cpu_model = model.to("cpu")
    ex = next(iter(vl))[0][:1]
    res.update(latency_ms(cpu_model, ex))
    res["latency_device"] = "cpu"
    torch.save({"state_dict": cpu_model.state_dict(), "model": args.model, "kwargs": kw, "drop": args.drop,
                "class_names": CLASS_NAMES, "size": args.size, "mode": mode, "raw_scale": raw_scale,
                "mean": mean, "std": std}, run_dir / "model_full.pt")
    (run_dir / "best.pt").unlink(missing_ok=True)   # yalnız model_full.pt saklanır (disk tasarrufu)
    res["model_size_mb"] = (run_dir / "model_full.pt").stat().st_size / 2**20
    save_json(res, run_dir / "result.json")
    save_json(vars(args) | {"out": str(args.out), "results": str(args.results)}, run_dir / "config.json")
    if not args.no_log:
        append_row(args.results, res)
    return res


if __name__ == "__main__":
    run(parse())
