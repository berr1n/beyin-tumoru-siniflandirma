"""Aşama 2: Hasta bazlı, sınıf oranlarını koruyan 70/15/15 bölme (tohum 42).

Aynı hastanın bütün kesitleri aynı bölmede kalır. Farklı hastalar arasında
pHash ile bulunan yakın kopyalar da birleşik grup sayılır, böylece yakın kopya
iki görüntü farklı bölmelere düşmez. Bölme bir kez yapılır ve CSV olarak
kaydedilir; bütün deneyler bu listeleri kullanır.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import MERGE_HAMMING_THRESHOLD, PROC_DIR, SPLIT_DIR, SPLIT_SEED, SPLIT_VERSION


def union_groups(df: pd.DataFrame, dups: pd.DataFrame) -> pd.Series:
    parent = {p: p for p in df["pid"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pid_of = dict(zip(df["id"].astype(str), df["pid"]))
    for a, b in zip(dups["a"].astype(str), dups["b"].astype(str)):
        ra, rb = find(pid_of[a]), find(pid_of[b])
        if ra != rb:
            parent[rb] = ra
    return df["pid"].map(find)


def make_split(proc: Path, out: Path, seed: int = SPLIT_SEED) -> pd.DataFrame:
    df = pd.read_csv(proc / "metadata.csv", dtype={"id": str, "pid": str})
    dup_path = proc / "near_duplicates.csv"
    dups = pd.read_csv(dup_path, dtype={"a": str, "b": str}) if dup_path.exists() else pd.DataFrame(columns=["a", "b"])
    pid_of = dict(zip(df["id"], df["pid"]))
    if len(dups):
        cross = dups[dups["a"].map(pid_of) != dups["b"].map(pid_of)]
        merge = dups[(dups["hamming"] <= MERGE_HAMMING_THRESHOLD) & dups["same_class"].astype(bool)]
    else:
        cross = merge = dups
    df["group"] = union_groups(df, merge)

    # 20 katlı tabakalı grup bölmesi: 3 kat test (%15), 3 kat doğrulama (%15), 14 kat eğitim (%70)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["y"], df["group"])):
        fold[idx] = k
    df["split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))

    assert df.groupby("group")["split"].nunique().max() == 1, "Grup birden çok bölmeye düştü"
    out.mkdir(parents=True, exist_ok=True)
    for s in ["train", "val", "test"]:
        df[df.split == s][["id", "image", "mask", "y", "class", "pid"]].to_csv(out / f"{s}.csv", index=False)

    summary = {
        "split_version": SPLIT_VERSION,
        "seed": seed,
        "merge_rule": f"farklı hastalar arası birleştirme: Hamming <= {MERGE_HAMMING_THRESHOLD} ve aynı sınıf",
        "cross_patient_pairs_scanned": int(len(cross)),
        "cross_patient_pairs_merged": int(((cross["hamming"] <= MERGE_HAMMING_THRESHOLD) & cross["same_class"].astype(bool)).sum()) if len(cross) else 0,
        "cross_class_pairs": int((~dups["same_class"].astype(bool)).sum()) if len(dups) else 0,
        "n_groups": int(df["group"].nunique()),
        "largest_group_images": int(df["group"].value_counts().max()),
        "method": "StratifiedGroupKFold(n_splits=20); folds 0-2 test, 3-5 val, 6-19 train; group = hasta + yakın kopya birleşimi",
        "images": df.split.value_counts().to_dict(),
        "patients": df.groupby("split")["pid"].nunique().to_dict(),
        "class_by_split": df.groupby(["split", "class"]).size().unstack().to_dict(orient="index"),
        "patient_overlap": {
            f"{a}-{b}": len(set(df[df.split == a].pid) & set(df[df.split == b].pid))
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
        },
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", type=Path, default=PROC_DIR)
    ap.add_argument("--out", type=Path, default=SPLIT_DIR)
    a = ap.parse_args()
    make_split(a.proc, a.out)
