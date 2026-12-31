# Ghost Detection Pro v2.5.0

![Testler](https://img.shields.io/badge/testler-50%2F50%20ge%C3%A7ti-22c55e)
![Sürüm](https://img.shields.io/badge/s%C3%BCr%C3%BCm-v2.5.0-0ea5e9)
![Yapay Zeka](https://img.shields.io/badge/AI-YOLO26n%20OpenVINO%20FP16%20%7C%20ONNX%20INT8-22c55e)
![Platform](https://img.shields.io/badge/platform-Windows%20Service%20%2B%20Telegram%20Komuta-6366f1)
![KVKK](https://img.shields.io/badge/KVKK-Y%C3%BCz%20Bulan%C4%B1kla%C5%9Ft%C4%B1rma-10b981)

Mağaza bilgisayarında (eski işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 arka plan servisi olarak çalışan, **videoyu mağazadaki bilgisayarda işleyen** (mağaza izin verirse ikinci kontrol için şüpheli ana ait, başı kapatılmış birkaç küçük resim şifreli olarak Gemini'ye gider), **60 FPS YOLO26n + 4 katmanlı yapay zekâ destekli** perakende kayıp önleme, milimetrik çift el takibi, SHA-256 özetli olay tutanağı ve 0 TL altyapılı **İnteraktif Telegram Komuta Merkezi** sistemi.

> **Yarı Otomatik ve Etik Güvenlik İlkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketinde mağaza ekibine 10 saniyelik videoyla *"Ürün gizlenmiş olabilir. Videoyu izleyin."* uyarısı iletir; değerlendirme, ödeme kontrolü ve hukuki kararlar yalnızca mağaza işletmecisine ve görevli personele aittir.

---

## İçindekiler

- [Ölçülmüş Gerçek Doğruluk ve Benchmarklar](#ölçülmüş-gerçek-doğruluk-ve-benchmarklar)
- [4 Katmanlı Yapay Zekâ Mimarisi](#4-katmanlı-yapay-zekâ-mimarisi)
- [Kurumsal Özellikler (v2.3.0)](#kurumsal-özellikler-v230)
- [Performans Profilleri ve Eski PC Desteği](#performans-profilleri-ve-eski-pc-desteği)
- [Kurulum, Derleme ve Otomatik Testler](#kurulum-derleme-ve-otomatik-testler)
- [Depo Yapısı](#depo-yapısı)

---

## Ölçülmüş Gerçek Doğruluk ve Benchmarklar

Tüm rakamlar **gerçek CCTV videolarında canlı `ShopliftingDetector` boru hattı** (`eval_false_alarms.py`, `balanced` profil, hassasiyet `0.65`, **yalnızca CPU**, OpenVINO + ONNX Runtime) ile ölçülmüştür. Hiçbir metrik şişirme veya eğitim seti tekrarı değildir. Ayrıntılı doğrulama kayıtları **[GHOST DETECTION/VERIFICATION_REPORT.md](GHOST%20DETECTION/VERIFICATION_REPORT.md)** dosyasındadır.

### 1. Hiç Dokunulmamış Held-Out Canlı Doğrulama (100 Yeni CCTV Klibi, `--offset 25`, Raf Çizmeden)

| Veri Kümesi (Hiç Görülmemiş Dilim) | Klip | Panel Uyarısı (`alarm` + `suspect`) | Telefon Push Alarmı (`alarm`) |
| --- | ---: | ---: | ---: |
| **Görülmemiş Normal Alışveriş** (`test_gorulmemis/normal`) | 20 | `%15,0` (3/20) | **`%5,0` (1/20)** |
| **Gerçek Market Normal** (`SD2/normal`) | 20 | `%5,0` (1/20) | **`%5,0` (1/20)** |
| **Zor Negatif: Ürüne Bakıp Bırakma** (`SD2/see and let`) | 20 | **`%0,0` (0/20)** | **`%0,0` (0/20)** |
| **Toplam Negatif (60 Klip — Yanlış Alarm Oranı)** | **60** | `%6,7` (4/60) | **`%3,3` (2/60)** |
| **Gerçek Market Hırsızlığı** (`SD2/shoplifting`) | 20 | **`%60,0` (12/20)** | **`%60,0` (12/20)** |
| **2 sn Ultra-Geniş Açı Görülmemiş** (`test_gorulmemis/shoplifting`) | 20 | `%15,0` (3/20) | `%5,0` (1/20)\* |

\* *Bilinen fiziksel sınır:* 2 saniyelik çok uzak tavan kamerası kliplerinde kişi 20–30 piksel yüksekliğinde kaldığından, raf bölgesi çizilmeden yapılan testte yakalama düşüktür. Kurulum sihirbazında raf poligonu çizildiğinde **`zone_zoom`** o rafı ham 1080p kareden 3–4× yakınlaştırarak yakalamayı yükseltir.

### 2. Canlı 4-Beyin Füzyon Optimizasyonu: ÖNCE → SONRA (Aynı 100 CCTV Klibi)

| Test Grubu | Klip | ÖNCE (Panel / Telefon) | SONRA (Panel / Telefon) | Sonuç |
| --- | ---: | ---: | ---: | --- |
| **Görülmemiş Normal** (`test_gorulmemis/normal`) | 25 | `%12,0` / `%12,0` | `%16,0` / **`%8,0`** | Telefon yanlış alarmı **-%33 azaldı** |
| **Zor Negatif: Bakıp Bırakma** (`SD2/see and let`) | 25 | `%4,0` / `%4,0` | **`%4,0` / `%4,0`** | Temiz korundu (1/25) |
| **Görülmemiş Hırsızlık** (`test_gorulmemis/shoplifting`) | 25 | `%12,0` / `%12,0` | **`%60,0` / `%56,0`** | **5,0× artış (+48 puan)** |
| **Gerçek Market Hırsızlığı** (`SD2/shoplifting`) | 25 | `%44,0` / `%40,0` | **`%64,0` / `%56,0`** | **+20 puan (+%45 artış)** |

### 3. 50 Epoch Perakende Model Eğitimi ve Görülmemiş A/B Karşılaştırması

Sevk edilen model: 68.657 etiketli perakende/CCTV görüntüsü üzerinde **50 epoch** eğitilen **YOLO26n** (`5,3 MB`, doğrulama kümesinde `mAP50 = %81,58`, `Precision = %82,42`, `Recall = %76,76`; CPU `320px` ≈ `3,4 ms`, `480px` ≈ `6,0 ms`). Eğitimde hiç kullanılmamış **127 görülmemiş video klibi** (`test_gorulmemis`) üzerindeki A/B sonuçları ([night_trainer/ab_yolo26n_holdout_report.json](night_trainer/ab_yolo26n_holdout_report.json), 2026-12-19):

| Model / Aşama | Görülmemiş Klip | F1 Skoru | Yakalama (Recall) | Kesinlik (Precision) | Yanlış Alarm (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eski YOLO (`shoplifting_model`, 43 MB FP32) | 127 | `0.3913` | `%42,9` | `%36,0` | `%15,1` |
| 50 Epoch 22 MB ara aday (önceki modelden ince ayar, sevk edilmedi) | 127 | `0.4348` | `%47,6` | `%40,0` | `%14,1` |
| **Sevk edilen 50 Epoch YOLO26n (`5,3 MB`)** | 127 | **`0.3429`** | **`%28,6`** | **`%42,9`** | **`%7,5`** |
| **4 Katmanlı Birleşik Beyin — sevk edilen YOLO26n ile** | 127 | **`0.5185`** | **`%66,7`** | **`%42,4`** | `%17,9` |
| 4 Katmanlı Birleşik Beyin — 22 MB aday ile (karşılaştırma) | 127 | `0.5455` | `%71,4` | `%44,1` | `%17,9` |

> **Takas notu:** YOLO26n, 22 MB adaya göre CPU'da yaklaşık 4 kat hızlıdır; buna karşılık birleşik sistemde görülmemiş kliplerde yakalama `%71,4 → %66,7` düşer (yanlış alarm aynı). Multimodal ensemble'ı YOLO26n özellikleriyle yeniden eğitmek farkı kapatmadı (en iyi aday F1 0,444 < 0,519); mevcut ensemble korunuyor. Eşikler holdout üzerinde seçildiğinden bu değerler iyimser üst sınırdır.

**Gerçekçi çalışma noktası (2026-12-20):** Yukarıdaki satırlarda eşik holdout üzerinde seçildi. Üretimde kullanılan sabit eşikle (`0,63`) aynı 127 klipte birleşik beyin `%38,1` yakalama / `%8,5` yanlış alarm verir (ayırma gücü AUC `0,764`); yanlış alarm `%5` ile sınırlanınca yakalama `%19`'dur. `%90` yakalama / `%5` yanlış alarm hedefi için yapılan denemeler (UCF'den 1.588 gerçek mağaza klibi eklenerek yeniden eğitim, VideoMAE ve X-CLIP hazır video modelleri) üretim modelini geçemedi; ayrıntılar [night_trainer/fusion_hedef_90_5_report.json](night_trainer/fusion_hedef_90_5_report.json). Sınırlayıcı etken modeller değil veri: tek tek sinyaller bu kliplerde AUC `0,62–0,71` aralığında. Sonraki gerçek kazanç için kendi mağaza görüntüleri (pilot) gerekir.

**YOLO hard-negative denemesi (2026-12-21):** `shoplifting_model.pt`, UCF eğitim bölümündeki hırsızlık içermeyen mağaza videolarından toplanan 530 yanlış alarm karesiyle ince ayarlandı. Canlı motorun kullandığı yolda (kişi kutusu 2× genişletilir, 480 px, eşik `0,45`) ve UCF'nin görülmemiş test videolarında şu sonuç alındı:
- normal karelerde yanlış alarm `%5,6`'dan `%2,2`'ye düştü;
- yakalanan hırsızlık segmenti `5/12`'den `3/12`'ye indi.

Bu yüzden aday terfi edilmedi. Ayrıntılar: [night_trainer/yolo_hn_compare_report.json](night_trainer/yolo_hn_compare_report.json). İki modelin de bu yoldaki kare düzeyi ayırma gücü (AUC `0,51–0,54`) gerçek CCTV'de rastgeleye yakın. Kişi kırpıntısı YOLO skoru tek başına hırsızlık kanıtı sayılmamalı.

### 4. Önceki Standart Veri Kümesi Ölçümleri ve Şeffaflık Notu

| Veri Kümesi | Klip | Kesinlik (Precision) | Yakalama (Recall) | Yanlış Alarm (FPR) | Açıklama |
| --- | ---: | ---: | ---: | ---: | --- |
| `dcsass_shoplifting` (dengeli alt küme) | 304 | **`%92,00`** (`23/25`) | `%15,13` (`23/152`) | **`%1,32`** (`2/152`) | Yüksek kesinlik, çok düşük alarm yorgunluğu |
| `gorulmemis_256` | 256 | — | `%34,7` | `%4,4` | Farklı görülmemiş kamera açıları |
| `PoseLift` (bağımsız 6 tavan kamerası, yalnızca iskelet) | 86 | — | `%2,5` (`1/40`) | `%2,2` (`1/46`) | Kare AUC `0.574` — tek başına iskelet yüksek açıda yetersiz olduğundan 4-katmanlı füzyon kullanılır |
| `kisa_klipler` (geçersiz — eğitim setiyle örtüşüyor) | 182 | ~~%92,39~~ | ~~%92,39~~ | ~~%7,78~~ | **Müşteri sunumlarında kullanılmaz** (MNNIT eğitim videolarıyla örtüşme tespit edildi) |

---

## 4 Katmanlı Yapay Zekâ Mimarisi

```mermaid
flowchart LR
    CAM["RTSP / NVR / USB Kamera"] --> GUARD["Kamera Sabotaj & Otomatik Gece Görüşü (<0.4 ms)"]
    GUARD --> GATE["ROI Uyku/Uyanma Hareket Kapısı"]
    GATE --> POSE["1. YOLO26n-Pose OpenVINO (320px • 13.6 ms)\n17 Eklem + 60 FPS Çift El Gimbal Zoom + Zone-Zoom"]
    POSE --> RULE["Beden / Çanta / Raf Yörünge Kuralı\n+ Kasa/Çıkış Kuralı"]
    POSE --> SHOP["2. 50-Epoch YOLO26n Shoplifting FP16 OpenVINO\n(68.657 Perakende Görüntüsü • %81,6 mAP50 • 5,3 MB)"]
    POSE --> STGCN["3a. ST-GCN İskelet Grafiği\n(298 KB ONNX • 24 kare • <0.8 ms)"]
    POSE --> R21D["3b. R(2+1)D-18 INT8 3D-CNN\n(30 MB ONNX • 16 kare video tüpü)"]
    RULE --> FUSE["4. Multimodal Ensemble (9.1 MB)\n+ Mağaza İçi Kalibrasyon + Hız Sınırı"]
    SHOP --> FUSE
    STGCN --> FUSE
    R21D --> FUSE
    FUSE -->|"Tek Sinyal"| PANEL["Panel Şüpheli Kartı (suspect)"]
    FUSE -->|"Çoklu Mutabakat"| ALARM["Telegram: butonlu kısa video · Panel: 10 sn kayıt + olay dosyası (ZIP)"]
```

| Katman | Model Dosyası | Boyut | CPU Gecikmesi | Görevi |
| --- | --- | ---: | ---: | --- |
| **1. Kişi & Poz (NMS-Free)** | `yolo26n-pose_openvino_model/` | `~6 MB` | `~13,6 ms` (`320px`) | 17 eklem, çift el milimetrik zoom (`90 FPS` tavan), raf çizmeden tam sahne takibi, düşme/bayılma ve ısı haritası |
| **2. Mağaza Görsel Tespit** | `shoplifting_model_openvino_model/` (FP16) & `shoplifting_model.onnx` | `~5–21 MB` | `~8–16 ms` (`320px`) | 50 epoch 68.657 perakende görüntüsüyle eğitilmiş ürün gizleme tespiti |
| **3. İskelet & 3D Video** | `skeleton_stgcn_action.onnx` + `temporal_action_model_int8.onnx` + `temporal_action_model_v3_int8.onnx` | `298 KB` + `2 × 30 MB` | `<0,8 ms` + arka plan | 24 kare el-cep hareketi + 16 kare 3D video akışında *gizleme vs rafa geri koyma* ayrımı |
| **4. Karar & Kalibrasyon** | `multimodal_ensemble.joblib` (çalışırken aynı ağaçların hızlı `.npz` kopyası) + `store_calibrator.py` | `2 × 9 MB` | arka plan | Sıcaklık ölçekli 4-modalite karar başlığı, iki kademeli `alarm`/`suspect` ve mağazaya özel eşik uyumu |

---

## Kurumsal Özellikler (v2.3.0)

- **Windows Arka Plan Servisi (`GhostDetectionService`):** Oturum açılmadan otomatik başlar, çökme durumunda 5 sn içinde kendini kurtarır, yalnızca yerel ağa (LAN `8080`) güvenlik duvarı izni açar.
- **6 Adımlı Web Kurulum Sihirbazı (`/setup`):** Mağaza/lisans aktivasyonu → Yönetici şifresi → ONVIF/RTSP (Hikvision, Dahua, Uniview, XMeye) & USB otomatik kamera keşfi → İsteğe bağlı bölge çizimi (çizmeden tüm alan otomatik izlenir) → Gizlilik (KVKK belgeleri, ikinci kontrol için izin) → **"Chat ID'yi Otomatik Bul"** ile 20 saniyede Telegram bağlantısı.
- **0 TL İnteraktif Telegram Komuta Merkezi (`telegram_bot.py`):**
  - Ek APK kurmadan yakalanan her olayın kısa videosu altında 3 canlı buton: **👁️ Ben İlgileniyorum**, **🚨 Hırsızlık Doğrulandı** (kanıtı kilitler), **❌ Yanlış Alarm** (yerel AI kalibrasyonunu günceller).
  - Port açmadan çalışan grup komutları: `/durum`, `/ozet`, `/sustur 30`, `/ac`.
- **Tek tıkla olay dosyası (ZIP; mağazanın kendi iç kaydı, resmî belge değil):**
  - `GET /alerts/{id}/export.zip` ve `GET /api/cases/{case_id}/export.zip`: 10 sn MP4 + odak fotoğrafı + tam kare + `SHA256_OZETLERI.txt` + yazdırılabilir Türkçe **`OLAY_TUTANAGI.html`** (imza yerleri ve SHA-256 tablosuyla).
- **Kamera Sabotaj / Körleme Koruması + Otomatik Gece Görüşü:**
  - Lens karartma, sprey/bez kapatma ve kablo kopmalarında anlık Telegram sabotaj uyarısı; karanlık/ters ışıklı reyonlarda otomatik adaptif parlaklık (gamma LUT + CLAHE).
- **Başların kapatılması (`kvkk_blur_faces`):**
  - Bütün kayıtlarda (yerel dosyalar, Telegram, ikinci kontrol) herkesin başı kapatılır; kapatılamazsa video yazılmaz. Süreler, silme ve KVKK belgeleri: [GHOST DETECTION/README.md](GHOST%20DETECTION/README.md).
- **Güvenlik, Ödeme & Ghost Defender %50 Çapraz Paket:**
  - Ed25519 HWID lisanslama, PBKDF2-SHA256 RBAC (`admin`/`staff`), Firebase Google giriş, iyzico ile TL satış (Stripe ile dolar satışı hazır ama kapalı) ve aynı e-posta ile **[Ghost Defender](https://github.com/cfrmstf3-ctrl/GHOST-DEFENDER) %50 indirim** köprüsü.

---

## Performans Profilleri ve Eski PC Desteği

| Profil | Hedef Donanım | Aktif Beyinler | Ölçülen CPU Performansı |
| --- | --- | --- | --- |
| **`eco` (Eski PC)** | 2–4 çekirdek eski CPU (SSE2 dahil), 4 GB RAM | YOLO26n-Pose (`320px`, 13.6 ms) + Yörünge/Çanta/Çıkış Kuralı + 50-ep YOLO26n (`320px`) + ST-GCN | Önizleme **60 FPS**, ~13,6 ms/kare |
| **`balanced` (Önerilen)** | 4+ çekirdek Intel/AMD CPU, 8 GB RAM | Tüm 4 beyin (`50-ep YOLO 480px` + arka plan `R(2+1)D INT8` + `Multimodal` + `zone_zoom`) | Canlı akışta 0 ms bloklama, ~1–4 kamera akıcı |
| **`pro` (Yüksek Hassasiyet)** | 6–8+ çekirdek modern CPU / GPU, 16 GB RAM | Tüm 4 beyin + her kare `zone_zoom` + 2-yönlü TTA | 4–8+ kamera yüksek çözünürlüklü analiz |

> Canlı görüntü en çok kameranın verdiği hızda akar (çoğu webcam 30 FPS). Yapay zekâ kamera başına saniyede 5 kez bakar (kurallar bu hızla ölçüldü); Intel ekran kartı daha hızlıysa ağlar onda çalışır. Kişi sayısına göre ölçülen hızlar: `GHOST DETECTION/VERIFICATION_REPORT.md`.

---

## Kurulum, Derleme ve Otomatik Testler

### 1. Otomatik Test Paketi (CI + Canlı Platform)
```bash
cd "GHOST DETECTION/ai_engine"
GHOST_NO_AUTOSTART=1 python -m compileall -q .
GHOST_NO_AUTOSTART=1 python -m pytest -v test_v23_platform.py test_accuracy_pipeline.py test_v21_fast_rule.py
```
Windows tam kabul ve kalite kontrolü:
```powershell
cd "GHOST DETECTION"
.\scripts\run_quality_checks.ps1
```

### 2. Tek Tık Windows Kurulum Paketi (`GhostDetection_Setup.exe`)
```powershell
cd "GHOST DETECTION"
.\scripts\build_release.ps1
# Kod imzalama sertifikasıyla üretmek için:
.\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "<SERTIFIKA_THUMBPRINT>"
```

### 3. Windows Kod İmzalama (Certum SimplySign / EV-OV / Pilot)
```powershell
cd "GHOST DETECTION"
.\scripts\sign_release.ps1 -Thumbprint "<SERTIFIKA_THUMBPRINT>"
.\scripts\sign_release.ps1 -VerifyOnly
```
Ayrıntılı rehber: **[GHOST DETECTION/CODE_SIGNING_REHBERI.md](GHOST%20DETECTION/CODE_SIGNING_REHBERI.md)**

---

## Depo Yapısı

```text
GHOST-DETECTION/
├── docs/                                 # Canlı web sitesi, Adsterra iframe & iyzico/Stripe ödeme API'leri
├── odeme_testi/                          # Siteden satın almanın testleri ve bilgisayarda çalışan deneme dükkânı
├── GHOST DETECTION/
│   ├── VERSION                           # Tek kaynak sürüm numarası (2.5.0)
│   ├── README.md                         # Ürün teknik kılavuzu
│   ├── CODE_SIGNING_REHBERI.md           # Windows SmartScreen & Certum SimplySign imzalama rehberi
│   ├── KURULUM.txt                       # Mağaza kurulum & kullanım kılavuzu
│   ├── VERIFICATION_REPORT.md            # Ayrıntılı ölçüm ve KVKK kanıt raporu
│   ├── ai_engine/                        # FastAPI servisi, YOLO26n 4-beyin motoru, Web UI, Telegram Bot, RBAC
│   │   ├── detector.py                   # 60 FPS canlı 4-beyin analiz, başların kapatılması & sabotaj koruması
│   │   ├── telegram_bot.py               # İnteraktif Telegram butonları & /durum /ozet /sustur komutları
│   │   ├── routers/                      # Modüler API (health, setup, incidents + olay dosyası, billing, admin)
│   │   ├── web_ui/                       # 20-sn Telegram kurulum sihirbazı, canlı konsol, Video Test Lab
│   │   └── yolo26n-pose_openvino_model/  # YOLO26n-Pose OpenVINO FP16 (13.6 ms CPU)
│   ├── ghost_detection_cpp/              # C++17 AVX2 hızlandırıcı DLL ve Windows Service host
│   ├── firebase/                         # Cloud Firestore güvenlik kuralları
│   ├── installer/GhostDetection.iss      # Inno Setup tek tık Windows kurulum betiği (SignedUninstaller)
│   └── scripts/                          # build_release.ps1, sign_release.ps1, sign_linux.sh, run_quality_checks.ps1
└── night_trainer/                        # 4-model eğitim, 50-epoch entegrasyon ve A/B doğrulama betikleri
```

---

## İlgili Belgeler
- **[Ürün Teknik Kılavuzu](GHOST%20DETECTION/README.md)**
- **[Doğrulama ve KVKK Kanıt Raporu](GHOST%20DETECTION/VERIFICATION_REPORT.md)**
- **[Mağaza Kurulum Kılavuzu](GHOST%20DETECTION/KURULUM.txt)**
- **[50 Epoch Entegrasyon A/B Raporu](night_trainer/integration_50epoch_report.json)**
