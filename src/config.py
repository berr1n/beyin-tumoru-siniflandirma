"""Proje genelindeki sabitler ve yollar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # indirilen ZIP / MAT dosyaları
PROC_DIR = DATA_DIR / "processed"     # dönüştürülmüş 16 bit PNG + maske
SPLIT_DIR = DATA_DIR / "splits"       # train/val/test dosya listeleri
OUT_DIR = ROOT / "outputs"            # model ağırlıkları, kayıtlar, şekiller
RESULTS_CSV = OUT_DIR / "results.csv"

# Figshare (Cheng ve ark., 2015/2017) etiket kodlaması: 1, 2, 3
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]
LABEL_MAP = {1: 0, 2: 1, 3: 2}

SPLIT_SEED = 42
SEEDS = [42, 123, 2026]
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
PHASH_HAMMING_THRESHOLD = 4   # yakın kopya TARAMA eşiği (64 bit pHash), raporlanır
# Farklı hastalar arasında grup birleştirme eşiği. Tarama eşiği 4 ile birleştirme, MR kesitlerinin
# genel benzerliği nedeniyle 31 hastalık, iki sınıflı tek bir dev grup oluşturdu ve bölme oranlarını
# %82/%10/%8'e kaydırdı (sürüm 1). Sürüm 2'de yalnızca Hamming <= 2 ve aynı sınıftaki çiftler birleştirilir;
# farklı sınıflar arasındaki eşleşmeler kopya değil yanlış pozitif sayılır ve ayrıca raporlanır.
MERGE_HAMMING_THRESHOLD = 2
SPLIT_VERSION = "v2" 

FIGSHARE_URL = "https://figshare.com/articles/dataset/brain_tumor_dataset/1512427"
