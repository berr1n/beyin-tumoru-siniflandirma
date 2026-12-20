# Beyin Tümörü Türü Sınıflandırma (VS07, Figshare T1 kontrastlı MR)

MBM6 453 Yapay Zekaya Giriş dersi projesi. Üç sınıf: menenjiyom, glioma, hipofiz tümörü.
Bu çalışma klinik karar aracı değildir; yalnızca eğitim ve araştırma amaçlıdır.

## Veri seti
- Kaynak: Cheng, J. ve ark., "Brain tumor dataset", Figshare, https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
  (Cheng ve ark., PLoS ONE 2015, doi:10.1371/journal.pone.0140381). Lisans: CC BY 4.0.
- Dört ZIP parçası (her biri 766 MAT): figshare files 3381290, 3381293, 3381296, 3381302. `cvind.mat` hazır çapraz doğrulama indeksleri içerir, kullanılmaz; ödevdeki bölme kuralı uygulanır.
- 233 hastadan 3.064 T1 kontrastlı kesit, 512x512, MATLAB v7.3 (`cjdata.image`, `label`, `PID`, `tumorMask`).
- Ham veri teslim paketine eklenmez. `python -m src.data_prep --download` dört arşivi Figshare'den indirir, açar ve dönüştürür.
  İndirilen arşivlerin SHA256 değerleri (ayrıca `outputs/audit.json` > `archive_sha256`):

| Arşiv | SHA256 |
| --- | --- |
| `brainTumorDataPublic_1-766.zip` | `cdac0a7f4152cb34dd79b13543da96c37a6928ad8cb823e2662150b1a73ade54` |
| `brainTumorDataPublic_767-1532.zip` | `d18e896d14f7af791cdd3d9b9342f9f974742a06132effde5a5219209862b4ce` |
| `brainTumorDataPublic_1533-2298.zip` | `612d9f506c55c54db5f2f38b6d50741ef97a6d7c32b3e1be76e789674a97aefb` |
| `brainTumorDataPublic_2299-3064.zip` | `9a673c55d139133cfbc57097bf155b5ac9f33684ee97f40bf2afba332d416a3a` |

## Kurulum
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # sürümler sabitlenmiştir (Python 3.12)
```

## Çalıştırma
Bütün akış `YZ_Proje_BeyinTumoru.ipynb` not defterindedir (Google Colab, GPU). Komut satırından adım adım:
```bash
python -m src.data_prep --download          # indirme, açma, MAT -> 16 bit PNG, veri denetimi, pHash
python -m src.split                         # hasta bazlı 70/15/15 bölme, tohum 42
python -m src.baseline_hog_svm              # klasik başlangıç modeli (HOG + SVM)
python -m src.train --model convnext_tiny --seed 42                 # ortak protokol (12 modelin her biri için)
python -m src.hpo --model convnext_tiny --trials 20 --frac 0.5 --epochs 15
python -m src.train --model mwca_net --seed 42 --no-coord-att        # ablasyon örneği
python -m src.test_eval --runs convnext_tiny_tuned_s42 mwca_net_tuned_s42   # son test değerlendirmesi
python -m src.evaluate table                # ana karşılaştırma tablosu
python -m src.xai --runs convnext_tiny_tuned_s42 mwca_net_tuned_s42 --n-per-class 7
python -m src.challenges robustness --runs convnext_tiny_tuned_s42 mwca_net_tuned_s42
python -m src.challenges selective --runs convnext_tiny_tuned_s42 mwca_net_tuned_s42
python -m src.challenges quantize --run convnext_tiny_tuned_s42
python -m src.fig_robustness_tr outputs/challenges/robustness.csv outputs/challenges/fig_robustness.png
python -m src.fig_near_duplicates outputs/metadata.csv outputs/figures/fig_near_duplicates.png data/raw
```

## En iyi model
Doğrulama macro F1'e göre seçilen nihai model: **ConvNeXt-Tiny (HPO, tohum 42)** (`convnext_tiny_tuned_s42`),
test macro F1 0,929. `outputs/best_model.pt` dosyası ağırlıkları, sınıf adlarını, ön işleme bilgisini
ve doğrulamada öğrenilen sıcaklığı (T = 0,745) içerir.

## Tahmin (CPU, eğitim verisi gerekmez)
```bash
python predict.py ornek.mat --model outputs/best_model.pt
python predict.py ornek.png --model outputs/best_model.pt
```
Çıktı: tahmin edilen sınıf ve üç sınıfın olasılıkları.

## Dosya düzeni
| Dosya | İçerik |
| --- | --- |
| `src/data_prep.py` | İndirme, MAT dönüştürme, veri denetimi, yakın kopya taraması |
| `src/split.py` | Hasta + yakın kopya gruplu, tabakalı bölme |
| `src/dataset.py` | Ön işleme, veri artırma, DataLoader |
| `src/models.py` | 12 model; özgün model MWCA-Net ve hibrit model |
| `src/train.py` | Ortak eğitim protokolü, results.csv kaydı |
| `src/hpo.py` | Optuna hiperparametre araması |
| `src/ensemble.py` | Olasılık düzeyinde topluluk (basit, ağırlıklı, öğrenilmiş) |
| `src/test_eval.py` | Son test değerlendirmesi |
| `src/metrics.py` | Ölçütler, bootstrap GA, ECE, Brier, McNemar, gecikme |
| `src/evaluate.py` | Şekiller ve ana tablo |
| `src/xai.py` | Grad-CAM, Integrated Gradients, attention rollout, güvenilirlik testleri, hata analizi |
| `src/challenges.py` | Bozulmalara dayanıklılık, seçici tahmin, INT8 nicemleme |
| `src/fig_robustness_tr.py` | Rapordaki Şekil 13'ü Türkçe etiketlerle `robustness.csv` dosyasından çizer |
| `src/fig_near_duplicates.py` | Rapordaki Şekil D8'i (yakın kopya çifti örnekleri) çizer |
| `predict.py` | Tek görüntü tahmin aracı |
| `outputs/results.csv` | Her model ve tohum için bir satır |

## Teslim paketi notu
- En iyi model `outputs/best_model.pt` olarak pakete eklenmiştir (yaklaşık 106 MB). Aynı dosya şu bağlantıdan da indirilebilir:
  https://drive.google.com/file/d/10e8WcA67j1dI83gef2BLwyg1DdaKKszi/view?usp=sharing
  İndirilen dosya `outputs/best_model.pt` yoluna konduğunda `predict.py` doğrudan çalışır.
- Diğer koşuların ağırlıkları (`outputs/runs/*/model_full.pt`) boyut nedeniyle pakete eklenmemiştir; not defteri bunları yeniden üretir.
- `outputs/` klasörü Colab koşusunun çıktılarını içerir: `results.csv`, `main_table.csv`, `final_evaluation.json`, bölme listeleri, şekiller, XAI ve zorlayıcı görev sonuçları, HPO kayıtları ve her koşunun tahmin dosyaları (`*_preds.npz`).
- Not defteri Colab'da oturum kesintileri nedeniyle birden fazla oturumda, kaldığı yerden devam ederek çalıştırılmıştır; tamamlanmış adımlar sonraki oturumlarda atlandığı için bazı hücrelerin çıktısı kısadır.
