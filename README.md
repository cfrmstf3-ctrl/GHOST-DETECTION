# Ghost Detection Pro v2.3.0

![Testler](https://img.shields.io/badge/testler-35%2F35%20ge%C3%A7ti-22c55e)
![Sürüm](https://img.shields.io/badge/s%C3%BCr%C3%BCm-v2.3.0-0ea5e9)
![Yapay Zeka](https://img.shields.io/badge/AI-OpenVINO%20FP16%20%7C%20ONNX%20INT8-22c55e)
![Platform](https://img.shields.io/badge/platform-Windows%20Service%20%2B%20Flutter%20Android%2FiOS-6366f1)
![KVKK](https://img.shields.io/badge/KVKK-%25100%20Yerel%20Video%20%C4%B0%C5%9Fleme-10b981)

Mağaza bilgisayarında (eski işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 arka plan servisi olarak çalışan, **%100 yerel video işlemeli (KVKK uyumlu)**, **4 katmanlı yapay zekâ destekli** perakende kayıp önleme, olay inceleme, dijital delil tutanağı ve 0 TL altyapılı uzaktan mobil bildirim sistemi.

> **Yarı Otomatik ve Etik Güvenlik İlkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketi doğrulandığında mağaza ekibine 10 saniyelik odak daireli kanıt klibiyle *"Ürün bedene alındı. Çıkışta kontrol edin."* uyarısı iletir; ödeme kontrolü ve hukuki kararlar yalnızca mağaza işletmecisine ve görevli personele aittir.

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

68.657 etiketli perakende/CCTV görüntüsü üzerinde **50 epoch** eğitilen görsel tespit modeli (`mAP50 = %82,40`, `Precision = %83,26`, `Recall = %77,95`), eğitimde hiç kullanılmamış **127 görülmemiş video klibi** (`test_gorulmemis`, bkz. [night_trainer/integration_50epoch_report.json](night_trainer/integration_50epoch_report.json)) üzerinde ölçülmüştür:

| Model / Aşama | Görülmemiş Klip | F1 Skoru | Yakalama (Recall) | Kesinlik (Precision) | Yanlış Alarm (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eski YOLO (`shoplifting_model`, 43 MB FP32) | 127 | `0.3913` | `%42,9` | `%36,0` | `%15,1` |
| **Yeni 50 Epoch YOLO (`21,5 MB` FP16 OpenVINO)** | 127 | **`0.4348`** | **`%47,6`** | **`%40,0`** | **`%14,1`** |
| **4 Katmanlı Birleşik Beyin (`YOLO + R(2+1)D + ST-GCN + Ensemble`)** | 127 | **`0.5455`** | **`%71,4`** | **`%44,1`** | `%17,9` |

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
    CAM["RTSP / NVR / USB Kamera"] --> GATE["ROI Uyku/Uyanma Hareket Kapısı (<0.4 ms)"]
    GATE --> POSE["1. YOLOv8n-Pose OpenVINO (320px)\nKişi + 17 Eklem + Zone-Zoom + Re-ID"]
    POSE --> RULE["Beden / Çanta / Raf Yörünge Kuralı\n+ Kasa/Çıkış Kuralı"]
    POSE --> SHOP["2. 50-Epoch Shoplifting FP16 OpenVINO\n(21.5 MB • 15.9 ms @ 320px • 29.7 ms @ 480px)"]
    POSE --> STGCN["3a. ST-GCN İskelet Grafiği\n(298 KB ONNX • 24 kare • <0.8 ms)"]
    POSE --> R21D["3b. R(2+1)D-18 INT8 3D-CNN\n(30 MB ONNX • 16 kare video tüpü)"]
    RULE --> FUSE["4. Multimodal Ensemble (9.1 MB)\n+ Mağaza İçi Kalibrasyon + Hız Sınırı"]
    SHOP --> FUSE
    STGCN --> FUSE
    R21D --> FUSE
    FUSE -->|"Tek Sinyal"| PANEL["Panel Şüpheli Kartı (suspect)"]
    FUSE -->|"Çoklu Mutabakat"| ALARM["Telefon FCM Push + 10 sn Yeşil Odak MP4 (alarm)"]
```

| Katman | Model Dosyası | Boyut | CPU Gecikmesi | Görevi |
| --- | --- | ---: | ---: | --- |
| **1. Kişi & Poz** | `yolov8n-pose.onnx` (OpenVINO) | `12,6 MB` | `~18,9 ms` (`320px`) | 17 eklem, çoklu kişi takibi, raf `zone_zoom` kırpması, düşme/bayılma ve ısı haritası |
| **2. Mağaza Görsel Tespit** | `shoplifting_model_openvino_model/` (FP16) & `shoplifting_model.onnx` | `21,5 MB` | `15,9 ms` (`320px`) / `29,7 ms` (`480px`) | 50 epoch 68.657 perakende görüntüsüyle eğitilmiş ürün gizleme tespiti |
| **3. İskelet & 3D Video** | `skeleton_stgcn_action.onnx` + `temporal_action_model_int8.onnx` | `298 KB` + `30 MB` | `<0,8 ms` + arka plan | 24 kare el-cep hareketi + 16 kare 3D video akışında *gizleme vs rafa geri koyma* ayrımı |
| **4. Karar & Kalibrasyon** | `multimodal_ensemble.joblib` + `store_calibrator.py` | `9,1 MB` | arka plan | Sıcaklık ölçekli 4-modalite karar başlığı, iki kademeli `alarm`/`suspect` ve mağazaya özel eşik uyumu |

---

## Kurumsal Özellikler (v2.3.0)

- **Windows Arka Plan Servisi (`GhostDetectionService`):** Oturum açılmadan otomatik başlar, çökme durumunda 5 sn içinde kendini kurtarır, yalnızca yerel ağa (LAN `8080`) güvenlik duvarı izni açar.
- **5 Adımlı Web Kurulum Sihirbazı (`/setup`):** Mağaza/lisans aktivasyonu → Yönetici şifresi → ONVIF/RTSP (Hikvision, Dahua, Uniview, XMeye) & USB otomatik kamera keşfi → Raf/Kasa/Çıkış/Hariç poligon çizimi → Tek kullanımlık QR ile mobil eşleştirme.
- **Hukuki Kanıt & Yönetici Raporları (PDF):**
  - **SHA-256 Dijital Delilli Polis Tutanağı (`GET /api/cases/{case_id}/report`):** Her vaka için MP4/JPEG dosyalarının gerçek SHA-256 bütünlük özetleri, gömülü kanıt kareleri, KVKK uyumluluk beyanı ve 3'lü imza bloğu.
  - **Günlük Yönetici Özet Raporu (`GET /api/reports/daily/print`):** Mağaza ve kamera bazlı uyarı, doğrulama, yanlış alarm, kesinti ve gecikme özeti.
- **Güvenlik Sertleştirmesi:**
  - Ed25519 asimetrik imzalı çevrimdışı HWID lisanslama (yalnızca satıcı anahtarıyla üretilir; saatlik kamera/süre denetimi).
  - PBKDF2-HMAC-SHA256 parola korumalı RBAC (`admin` / `staff`), 5 hatalı denemede brute-force kilidi (HTTP 429) ve SQLite işlem denetim kaydı (`rbac_audit.db`).
  - İmzalı OTA güncelleme + otomatik geri alma (`rollback`), şifreli yedekleme ve yeni PC'ye doğrulanmış geri yükleme.
- **0 TL Altyapılı 4G/5G Mobil Uygulama (`Flutter`):**
  - Kilitli ekran uyandıran **Firebase Cloud Messaging (FCM)** + ekip koordinasyonu (*"Ben İlgileniyorum"* / *"Yanlış Alarm"* — **Cloud Firestore**).
  - 10 sn odak daireli MP4 klipleri buluta yüklenmeden doğrudan mağaza PC'sinden (LAN Wi-Fi veya otomatik **Cloudflare HTTPS Tüneli** ile 4G/5G'den) izlenir.
- **%100 KVKK Uyumu:** Video ve görseller yerel `%ProgramData%\Ghost Detection\` dışında hiçbir sunucuya gönderilmez; yüz kırpıntısı varsayılan **KAPALI**dır; onaylanmayan rutin klipler belirlenen saat sonunda otomatik silinir.

---

## Performans Profilleri ve Eski PC Desteği

| Profil | Hedef Donanım | Aktif Beyinler | Ölçülen CPU Performansı |
| --- | --- | --- | --- |
| **`eco` (Eski PC)** | 2–4 çekirdek eski CPU (SSE2 dahil), 4 GB RAM | YOLOv8n-Pose (`320px`) + Yörünge/Çanta/Çıkış Kuralı + 50-ep YOLO (`320px`) + ST-GCN | Önizleme **41+ FPS**, Analiz **20+ FPS**, ~18,9 ms/kare |
| **`balanced` (Önerilen)** | 4+ çekirdek Intel/AMD CPU, 8 GB RAM | Tüm 4 beyin (`50-ep YOLO 480px` + arka plan `R(2+1)D INT8` + `Multimodal` + `zone_zoom`) | Canlı akışta 0 ms bloklama, ~1–4 kamera akıcı |
| **`pro` (Yüksek Hassasiyet)** | 6–8+ çekirdek modern CPU / GPU, 16 GB RAM | Tüm 4 beyin + her kare `zone_zoom` + 2-yönlü TTA | 4–8+ kamera yüksek çözünürlüklü analiz |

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

### 3. Android Personel Uygulaması (`Flutter`)
```bash
cd "GHOST DETECTION/ghost_mobile_app"
flutter pub get
flutter build apk --release
# Çıktı: build/app/outputs/flutter-apk/app-release.apk
```

---

## Depo Yapısı

```text
GHOST-DETECTION/
├── .github/workflows/ci.yml              # GitHub Actions (Python 35 test + Flutter analyze + Firestore rules)
├── GHOST DETECTION/
│   ├── VERSION                           # Tek kaynak sürüm numarası (2.3.0)
│   ├── README.md                         # Ürün teknik kılavuzu
│   ├── KURULUM.txt                       # Mağaza kurulum & kullanım kılavuzu
│   ├── VERIFICATION_REPORT.md            # Ayrıntılı ölçüm ve KVKK kanıt raporu
│   ├── ai_engine/                        # FastAPI servisi, 4-beyinli AI motoru, Web UI, RBAC, lisans, PDF raporları
│   │   ├── detector.py                   # Canlı 4-beyin analiz & iki kademeli alarm motoru
│   │   ├── routers/                      # Modüler API (health, setup, incidents + PDF tutanak, admin)
│   │   ├── web_ui/                       # Kurulum sihirbazı, canlı konsol, olay inceleme, Video Test Lab
│   │   └── shoplifting_model_openvino_model/  # 50 epoch FP16 OpenVINO IR (21.5 MB)
│   ├── ghost_mobile_app/                 # Flutter Android/iOS personel uygulaması (FCM + Firestore + 4G/5G)
│   ├── ghost_detection_cpp/              # C++17 AVX2 hızlandırıcı DLL ve Windows Service host
│   ├── firebase/                         # Cloud Firestore & RTDB güvenlik kuralları
│   ├── installer/GhostDetection.iss      # Inno Setup tek tık Windows kurulum betiği
│   └── scripts/                          # build_release.ps1, run_quality_checks.ps1, windows_acceptance_check.py
└── night_trainer/                        # 4-model eğitim, 50-epoch entegrasyon ve A/B doğrulama betikleri
```

---

## İlgili Belgeler
- **[Ürün Teknik Kılavuzu](GHOST%20DETECTION/README.md)**
- **[Doğrulama ve KVKK Kanıt Raporu](GHOST%20DETECTION/VERIFICATION_REPORT.md)**
- **[Mağaza Kurulum Kılavuzu](GHOST%20DETECTION/KURULUM.txt)**
- **[50 Epoch Entegrasyon A/B Raporu](night_trainer/integration_50epoch_report.json)**
