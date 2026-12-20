"""Aşama 5: Optuna ile hiperparametre araması (yalnız eğitim + doğrulama).

    python -m src.hpo --model efficientnet_b0 --trials 20 --frac 0.5 --epochs 15

Amaç fonksiyonu: doğrulama macro F1 (en büyükleme). TPE örnekleyici (tohum 42) ve
MedianPruner budaması. Arama, eğitim kümesinden tohum 42 ile seçilmiş tabakalı alt
küme (--frac) ve kısaltılmış epoch bütçesiyle yürütülür; en iyi parametrelerle
tam eğitim src.train ile yeniden yapılır.
"""
from __future__ import annotations

import argparse
import json

import optuna

from .config import OUT_DIR
from .train import parse, run


def objective_factory(model: str, frac: float, epochs: int, extra: list[str]):
    def objective(trial: optuna.Trial) -> float:
        p = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
            "head_lr": trial.suggest_float("head_lr", 1e-4, 3e-3, log=True),
            "wd": trial.suggest_float("wd", 1e-6, 1e-2, log=True),
            "drop": trial.suggest_float("drop", 0.0, 0.5),
            "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
            "batch": trial.suggest_categorical("batch", [16, 32, 64]),
            "unfreeze_frac": trial.suggest_float("unfreeze_frac", 0.2, 1.0),
            "balance": trial.suggest_categorical("balance", ["none", "weights"]),
        }
        argv = ["--model", model, "--seed", "42", "--frac", str(frac), "--epochs", str(epochs),
                "--freeze-epochs", "3", "--patience", "5", "--no-log", "--tag", f"hpo_t{trial.number}",
                "--out", str(OUT_DIR / "hpo" / model)] + extra
        for k, v in p.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        res = run(parse(argv))
        for f in (OUT_DIR / "hpo" / model / "runs").glob(f"*hpo_t{trial.number}_s42/*.pt"):
            f.unlink()                               # deneme ağırlıkları saklanmaz
        return res["val_macro_f1"]
    return objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=15)
    a, extra = ap.parse_known_args()
    out = OUT_DIR / "hpo" / a.model
    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize", study_name=a.model,
                                sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
                                storage=f"sqlite:///{out / 'study.db'}", load_if_exists=True)
    remaining = a.trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:   # oturum kesilirse kaldığı yerden devam eder
        study.optimize(objective_factory(a.model, a.frac, a.epochs, extra), n_trials=remaining)
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    best = {"model": a.model, "best_value_val_macro_f1": study.best_value, "best_params": study.best_params,
            "search_space": "lr[1e-5,1e-3]log, head_lr[1e-4,3e-3]log, wd[1e-6,1e-2]log, drop[0,0.5], "
                            "label_smoothing[0,0.2], batch{16,32,64}, unfreeze_frac[0.2,1], balance{none,weights}",
            "objective": "val macro F1", "sampler": "TPE(seed=42)", "frac": a.frac, "epochs": a.epochs}
    (out / "best.json").write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
