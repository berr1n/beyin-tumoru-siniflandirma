"""Model kayıt defteri: 2 sıfırdan CNN, 7 transfer öğrenme, 1 dikkat tabanlı (ViT),
1 özgün model (MWCA-Net) ve 1 hibrit model (özellik düzeyinde birleştirme).
Olasılık düzeyindeki topluluk modelleri src/ensemble.py içindedir."""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 3

# ad: (aile, timm adı ya da None, ImageNet ön eğitimli mi)
REGISTRY = {
    "simple_cnn":        ("scratch_cnn", None, False),
    "residual_cnn":      ("scratch_cnn", None, False),
    "resnet50":          ("transfer", "resnet50.a1_in1k", True),
    "densenet121":       ("transfer", "densenet121.tv_in1k", True),
    "efficientnet_b0":   ("transfer", "efficientnet_b0.ra_in1k", True),
    "efficientnet_b3":   ("transfer", "efficientnet_b3.ra2_in1k", True),
    "mobilenetv3_large": ("transfer", "mobilenetv3_large_100.ra_in1k", True),
    "convnext_tiny":     ("transfer", "convnext_tiny.fb_in1k", True),
    "inception_v3":      ("transfer", "inception_v3.tv_in1k", True),
    "deit_small":        ("attention", "deit_small_patch16_224.fb_in1k", True),
    "mwca_net":          ("original", "efficientnet_b0.ra_in1k", True),
    "hybrid_fusion":     ("hybrid", None, True),
}


# ---------------------------------------------------------------- sıfırdan CNN'ler
def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    """VGG benzeri 4 bloklu düz CNN."""
    def __init__(self, n=NUM_CLASSES, drop=0.3):
        super().__init__()
        ch = [3, 32, 64, 128, 256]
        self.features = nn.Sequential(*[nn.Sequential(conv_bn(ch[i], ch[i + 1]), conv_bn(ch[i + 1], ch[i + 1]),
                                                      nn.MaxPool2d(2)) for i in range(4)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.c1, self.c2 = conv_bn(cin, cout, 3, s), nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.sc = nn.Identity() if (cin == cout and s == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.c2(self.c1(x)) + self.sc(x))


class ResidualCNN(nn.Module):
    """Küçük artık bağlantılı CNN (ResNet-18 benzeri, daha dar)."""
    def __init__(self, n=NUM_CLASSES, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, 32, 7, 2), nn.MaxPool2d(3, 2, 1))
        cfg, layers, c = [64, 128, 256, 384], [], 32
        for i, o in enumerate(cfg):
            layers += [ResBlock(c, o, 1 if i == 0 else 2), ResBlock(o, o, 1)]
            c = o
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(c, n))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


# ---------------------------------------------------------------- özgün model: MWCA-Net
class LearnableMultiWindow(nn.Module):
    """Bileşen A. Öğrenilebilir çoklu yoğunluk penceresi.

    Veri özelliği: MAT kaynakları 16 bit T1 kontrastlı MR; yoğunluk aralığı
    görüntüden görüntüye değişir ve kontrast tutulumu (menenjiyomda homojen,
    gliomda heterojen/halka) ayırt edicidir. 8 bite indirgeme ya da tek bir
    sabit pencere bu bilgiyi kırpar. Bu katman K adet pencere merkezi c_k ve
    genişliği w_k öğrenir: y_k = sigmoid((x - c_k) / w_k). K=3 çıkış ImageNet
    omurgasının 3 kanalına doğal olarak eşlenir. Görüntü başına robust
    standartlaştırma (medyan/IQR) farklı tarayıcı kazançlarını dengeler."""
    def __init__(self, k=3, centers=(0.25, 0.5, 0.8), widths=(0.15, 0.1, 0.2)):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(centers[:k]).view(1, k, 1, 1))
        self.logw = nn.Parameter(torch.log(torch.tensor(widths[:k])).view(1, k, 1, 1))

    def forward(self, x):  # x: (B,1,H,W), eğitim kümesi ölçeğiyle bölünmüş ham yoğunluk
        return torch.sigmoid((x - self.c) / self.logw.exp().clamp_min(1e-3))


class FixedWindow(nn.Module):
    """Ablasyon karşılığı: tek sabit doğrusal pencere, 3 kanala çoğaltma."""
    def forward(self, x):
        return x.clamp(0, 1).repeat(1, 3, 1, 1)


class CoordSpatialAttention(nn.Module):
    """Bileşen B. Koordinat farkındalıklı uzamsal dikkat.

    Veri özelliği: üç tümör türünün tipik konumu farklıdır. Menenjiyom dura ve
    kafatasına komşu (çevresel), hipofiz tümörü sella bölgesinde (orta hat,
    eksenel/koronal kesitlerde merkeze yakın), glioma beyin parankiminde
    bulunur. Standart uzamsal dikkat (CBAM) konumdan bağımsızdır. Burada
    özellik haritasına normalize x, y ve merkeze radyal uzaklık r kanalları
    eklenir; dikkat haritası hem içerikten hem konumdan öğrenilir ve
    dikkat ağırlıklı havuzlamada kullanılır."""
    def __init__(self, c, hidden=64):
        super().__init__()
        self.att = nn.Sequential(nn.Conv2d(c + 3, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, 1, 1))
        self.last_map = None

    @staticmethod
    def coords(b, h, w, device, dtype):
        ys = torch.linspace(-1, 1, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1, 1, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        r = torch.sqrt(xs ** 2 + ys ** 2) / math.sqrt(2)
        return torch.cat([xs, ys, r], 1)

    def forward(self, f):
        b, _, h, w = f.shape
        a = torch.sigmoid(self.att(torch.cat([f, self.coords(b, h, w, f.device, f.dtype)], 1)))
        self.last_map = a.detach()
        pooled = (f * a).sum((2, 3)) / a.sum((2, 3)).clamp_min(1e-6)  # dikkat ağırlıklı havuzlama
        return pooled


class GAPPool(nn.Module):
    """Ablasyon karşılığı: sıradan küresel ortalama havuzlama."""
    def forward(self, f):
        return f.mean((2, 3))


class MWCANet(nn.Module):
    """Multi-Window Coordinate-Attention Network.

    Omurga: ImageNet ağırlıklı EfficientNet-B0 (features_only).
    Yeni bileşenler: (A) öğrenilebilir çoklu pencere kökü, (B) koordinat
    farkındalıklı uzamsal dikkat havuzlaması, (C) öğrenilmiş ölçek ağırlıklı
    çok ölçekli özellik birleştirme. Bileşen C'nin veri gerekçesi: tümör
    boyutu çok değişkendir (maske oranı küçük hipofiz adenomlarında çok düşük,
    büyük gliomlarda yüksek); yalnız son katman (stride 32) küçük lezyonları
    kaybedebilir.

    Ablasyon bayrakları: use_window, use_coord_att, use_multiscale."""
    def __init__(self, backbone="efficientnet_b0.ra_in1k", pretrained=True, n=NUM_CLASSES, dim=192,
                 drop=0.3, use_window=True, use_coord_att=True, use_multiscale=True):
        super().__init__()
        self.use_multiscale = use_multiscale
        self.stem = LearnableMultiWindow() if use_window else FixedWindow()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        idx = (2, 3, 4) if use_multiscale else (4,)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=idx)
        chans = self.backbone.feature_info.channels()
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.SiLU())
                                   for c in chans])
        self.pools = nn.ModuleList([CoordSpatialAttention(dim) if use_coord_att else GAPPool() for _ in chans])
        self.scale_logits = nn.Parameter(torch.zeros(len(chans)))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(dim * len(chans), n))

    def forward(self, x):
        if x.shape[1] == 3:  # güvenlik: 3 kanallı giriş verilirse tek kanala indir
            x = x[:, :1]
        z = (self.stem(x) - self.mean) / self.std
        feats = self.backbone(z)
        wts = torch.softmax(self.scale_logits, 0)
        pooled = [p(pr(f)) * wts[i] * len(feats) for i, (f, pr, p) in enumerate(zip(feats, self.proj, self.pools))]
        return self.head(torch.cat(pooled, 1))

    def backbone_params(self):
        return self.backbone.parameters()


# ---------------------------------------------------------------- hibrit model
class HybridFusion(nn.Module):
    """İki farklı aileden omurganın (CNN: EfficientNet-B0, Transformer: DeiT-S)
    özelliklerini birleştiren özellik düzeyinde hibrit model. Birleştirme katmanı
    (concat + MLP ya da kapılı birleştirme) doğrulama kümesine göre seçilir."""
    def __init__(self, cnn="efficientnet_b0.ra_in1k", vit="deit_small_patch16_224.fb_in1k", pretrained=True,
                 n=NUM_CLASSES, fusion="concat", drop=0.3):
        super().__init__()
        self.a = timm.create_model(cnn, pretrained=pretrained, num_classes=0)
        self.b = timm.create_model(vit, pretrained=pretrained, num_classes=0)
        da, db = self.a.num_features, self.b.num_features
        self.fusion = fusion
        if fusion == "gated":
            self.pa, self.pb = nn.Linear(da, 256), nn.Linear(db, 256)
            self.gate = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid())
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(256, n))
        else:
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(da + db, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, n))

    def forward(self, x):
        fa, fb = self.a(x), self.b(x)
        if self.fusion == "gated":
            pa, pb = self.pa(fa), self.pb(fb)
            g = self.gate(torch.cat([pa, pb], 1))
            return self.head(g * pa + (1 - g) * pb)
        return self.head(torch.cat([fa, fb], 1))

    def get_classifier(self):
        return self.head


# ---------------------------------------------------------------- fabrika
def build_model(name: str, pretrained: bool = True, drop: float = 0.3, **kw) -> nn.Module:
    family, timm_name, _ = REGISTRY[name]
    if name == "simple_cnn":
        return SimpleCNN(drop=drop)
    if name == "residual_cnn":
        return ResidualCNN(drop=drop)
    if name == "mwca_net":
        return MWCANet(timm_name, pretrained=pretrained, drop=drop, **kw)
    if name == "hybrid_fusion":
        return HybridFusion(pretrained=pretrained, drop=drop, **kw)
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=NUM_CLASSES, drop_rate=drop)


def head_parameters(model: nn.Module, name: str):
    """Transfer öğrenmenin dondurulmuş aşamasında eğitilecek parametreler."""
    if name == "mwca_net":
        return [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    if name == "hybrid_fusion":
        return [p for n, p in model.named_parameters() if not (n.startswith("a.") or n.startswith("b."))]
    return list(model.get_classifier().parameters())


def set_finetune(model: nn.Module, name: str, unfreeze_frac: float):
    """Omurganın son `unfreeze_frac` oranındaki parametre tensörlerini çözer."""
    head = {id(p) for p in head_parameters(model, name)}
    body = [p for p in model.parameters() if id(p) not in head]
    k = int(round(len(body) * unfreeze_frac))
    for i, p in enumerate(body):
        p.requires_grad = i >= len(body) - k
    for p in head_parameters(model, name):
        p.requires_grad = True


def freeze_backbone(model: nn.Module, name: str):
    set_finetune(model, name, 0.0)


def input_mode(name: str) -> str:
    return "raw" if name == "mwca_net" else "pct"


def data_config(name: str):
    """Her modelin kendi normalizasyon değerleri (timm pretrained_cfg)."""
    family, timm_name, pre = REGISTRY[name]
    if timm_name and family in {"transfer", "attention"}:
        cfg = timm.get_pretrained_cfg(timm_name).to_dict()
        return tuple(cfg["mean"]), tuple(cfg["std"])
    return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
