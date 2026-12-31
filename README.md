# 🛡️ Ghost Detection Pro v2.7.0

<div align="center">

[![Tests & Golden Benchmark](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml)
[![k6 Load & Stress Test](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/k6-load-test.yml/badge.svg?branch=main)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/k6-load-test.yml)
[![Security & CodeQL Audit](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/security.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/cfrmstf3-ctrl/GHOST-DETECTION/badge)](https://scorecard.dev/viewer/?uri=github.com/cfrmstf3-ctrl/GHOST-DETECTION)
[![SBOM & Code Coverage](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/sbom-and-coverage.yml/badge.svg?branch=main)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/sbom-and-coverage.yml)
[![GitHub Pages](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/pages/pages-build-deployment/badge.svg)](https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/)

[![GitHub Release](https://img.shields.io/github/v/release/cfrmstf3-ctrl/GHOST-DETECTION?style=flat-square&color=0ea5e9)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/releases)
[![License: MIT](https://img.shields.io/github/license/cfrmstf3-ctrl/GHOST-DETECTION?style=flat-square&color=22c55e)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/cfrmstf3-ctrl/GHOST-DETECTION?style=flat-square&color=6366f1)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/commits/main)
[![Dependabot](https://img.shields.io/badge/Dependabot-Enabled-025e8c?style=flat-square&logo=dependabot&logoColor=white)](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/security/dependabot)
![Python](https://img.shields.io/badge/Python-3.12%20(Zero%20PyTorch)-3776AB?style=flat-square&logo=python&logoColor=white)
![Inference](https://img.shields.io/badge/AI-YOLO26n%20OpenVINO%20INT8%20%2B%20Gemini%20VLM-22c55e?style=flat-square)
![Crypto](https://img.shields.io/badge/G%C3%BCvenlik-AES--256--GCM%20%2B%20Ed25519%20TLS-6366f1?style=flat-square)
![KVKK](https://img.shields.io/badge/KVKK%206698-Y%C3%BCz%20Sans%C3%BCr%C3%BC%20%2B%20SHA--256%20Delil-10b981?style=flat-square)

**Hibrit Kenar (Edge) + Bulut VLM Perakende Kayıp Önleme, Merkezi Filo Yönetimi ve KVKK Uyumlu Güvenlik Platformu**

[🌐 Web Sitesi](https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/) · [🔒 Güvenlik Politikası](SECURITY.md) · [📊 Doğrulama Raporu](GHOST%20DETECTION/VERIFICATION_REPORT.md) · [📘 Kurulum Kılavuzu](GHOST%20DETECTION/KURULUM.txt) · [🏗️ Merkezi Sunucu](central_hub/README.md)

</div>

---

> **Yarı Otomatik ve Etik Güvenlik İlkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketinde mağaza ekibine yüzleri bulanıklaştırılmış, hırsızlık anı tam merkezde olan 10 saniyelik videoyla *"Ürün gizlenmiş olabilir. Videoyu izleyin."* uyarısı iletir. Tüm değerlendirme ve kararlar mağaza işletmecisine ve görevli personele aittir.

---

## 📑 İçindekiler

- [v2.7.0 Öne Çıkan Yenilikler](#-v270-öne-çıkan-yenilikler)
- [Sistem Mimarisi (Edge PC + Ghost Central Hub)](#-sistem-mimarisi-edge-pc--ghost-central-hub)
- [4 Katmanlı Yapay Zekâ ve Kendi Eşyası Kalkanı](#-4-katmanlı-yapay-zekâ-ve-kendi-eşyası-kalkanı)
- [Güvenlik, Şifreleme ve KVKK (6698) Garantileri](#-güvenlik-şifreleme-ve-kvkk-6698-garantileri)
- [Ölçülmüş Doğruluk, Golden Benchmark ve k6 Yük Testleri](#-ölçülmüş-doğruluk-golden-benchmark-ve-k6-yük-testleri)
- [Performans Profilleri ve Çok Kameralı Ölçekleme](#-performans-profilleri-ve-çok-kameralı-ölçekleme)
- [Kurulum, Test ve Derleme Komutları](#-kurulum-test-ve-derleme-komutları)
- [Depo Yapısı](#-depo-yapısı)

---

## 🚀 v2.7.0 Öne Çıkan Yenilikler

| Alan | Özellik | Teknik Detay |
| --- | --- | --- |
| **Tespit & Yanlış Alarm Koruması** | **4 Sinyalli Kendi Eşyası Kalkanı (`OwnItemShield`) + Sessiz Gemini VLM** | Çift yönlü cep/karın/mont/çanta döngüsü (`CEPTEN_CIKTI → VUCUDA_DONDU`), baş/bakış açısı + kulak araması koruması, 16-bin HSV el yaması sürekliliği; Bulut Gemini `"own_item"` dediğinde **sıfır kırmızı ışık + sıfır bildirim** (`eco` profil dahil) ve hemen üstüne yapılan hırsızlıkta dışa uzanmada **1 karede anti-bypass kalkan çözülmesi**. |
| **Dinamik Bulut Kota Yönetimi** | **Global Gemini Havuzu & Aktif Lisanslara Otomatik Bölüştürme** | Central Hub toplam günlük Gemini API hakkını (RPD) tüm aktif lisanslar arasında anlık eşit bölüştürür; özel sabit limitli (`pinned`) lisansları korur, yeni lisans açıldığında veya askıya alındığında payları anında yeniden hesaplar ve toplam filo kullanımının havuzu aşmasını atomik SQLite/PostgreSQL advisory kilidiyle engeller. |
| **Kurumsal Ölçekleme (50–500+ Mağaza)** | **Çift-Motor Depolama (`SQLite WAL` ↔ `PostgreSQL 17 MVCC Pool`)** | `HUB_DATABASE_URL` ile sıfır kesintiyle havuzlu PostgreSQL 17'ye geçiş: 24 bağlantılı MVCC havuzu, `FOR UPDATE SKIP LOCKED` çift teslimatsız komut dağıtımı, `pg_advisory_xact_lock` atomik VLM kotası, kriptografik doğrulamalı `migrate_sqlite_to_pg.py` göç aracı ve sıcak şifreli `pg_dump` + `pg_restore` yedeklemesi. |
| **Perspektif Normalizasyonu** | **Dinamik `torso_height` Cetveli** | Tüm el-cep, el-çanta ve bilek hızı eşikleri sabit piksel yerine kişinin omuz-kalça boyuna (`mesafe / torso_height`) bölünür; yakın (`1.0x`) ve uzak tavan kamerasındaki (`0.25x`) hareketler aynı doğrulukta işlenir. |
| **Çok Kameralı Performans** | **OpenVINO INT8 + Dual-Stream RTSP + D3D11 HW Decode** | Hikvision (`101→102`), Dahua (`subtype=0→1`), Uniview, Reolink ve Axis NVR'larda 4+ kamerada otomatik alt akış (sub-stream) analizi, alarmda ana akıştan HD kare çekimi ve INT8 OpenVINO ile CPU'da **%40–60 ek hız**. |
| **Tam Zamanlı Delil Klibi** | **24+ sn Halka Tampon + Wall-Clock Resampling** | 2 FPS boş reyon → 8 FPS aktif reyon geçişlerinde zaman damgası yeniden örneklemesi ile **hırsızlık anı her zaman klibin tam ortasında** kalır; ayna (mirror) değişiminde tampon otomatik temizlenir. |
| **Merkezi Filo & Pilot Raporları** | **Ghost Central Hub v3.0 Pro** | Web yönetici panelinden **tek tıkla Pilot Market Raporu** (bugün/7g doğruluk %, kurtarılan ₺, en riskli 2 saat, kamera sağlığı, en sık yanlış alarm nedenleri), yazdırılabilir **Müşteri PDF Raporu**, **WhatsApp Özeti** ve **CSV/JSON** dışa aktarma. |
| **Lisansa Özel Telegram QR** | **Çevrimdışı ISO/IEC 18004 QR + İzole Sohbet** | Her yeni lisans için benzersiz eşleşme tokenı (`GHOST_...`) ve anlık QR üretilir; müşteri telefonundan okutup Başlat'a bastığında mağaza grubu/sohbeti otomatik izole bağlanır. |
| **Uzaktan Operasyon & Kurtarma** | **Ed25519 İmzalı OTA + Otomatik Rollback + Uzaktan Log** | Web panelden Ed25519 imzalı kod/UI/model paketi dağıtımı (SHA-256 + `py_compile` kapısı + hatada otomatik geri alma), tek tıkla gizli verisiz **Tanı Logu (`🩺 Log`)** çekme ve **günlük şifreli + `PRAGMA integrity_check` doğrulamalı SQLite yedeği**. |

---

## 🏗️ Sistem Mimarisi (Edge PC + Ghost Central Hub)

```mermaid
flowchart LR
    subgraph STORE["🏪 Mağaza Bilgisayarı (7/24 Windows Service — Sıfır PyTorch)"]
        CAM["RTSP / NVR / USB Kameralar\n(Dual-Stream Sub/Main + D3D11 HW Decode)"]
        POSE["1. YOLO26n-Pose OpenVINO INT8\n17 Eklem + torso_height + Çift El Zoom"]
        SHIELD["2. OwnItemShield & Yörünge Kuralı\n(Cep/Karın/Telefon Filtresi <0.12 ms)"]
        BRAIN["3. 50-Epoch Shoplifting INT8 +\nST-GCN + R(2+1)D + Multimodal Head"]
        BLUR["KVKK Yüz Sansürü + 24s Ring Buffer\n+ SHA-256 Delil ZIP"]
        CAM --> POSE --> SHIELD --> BRAIN --> BLUR
    end

    subgraph HUB["☁️ Ghost Central Hub (TLS + Ed25519 Pinning + AES-256-GCM)"]
        API["VLM Proxy & Kalıcı SQLite Kota\n(2 Aşamalı Gemini VLM Doğrulama)"]
        FLEET["Filo Gözcüsü & Pilot Raporları\n(Sıfır Görüntü / KVKK-Uyumlu Telemetri)"]
        OTA["Ed25519 İmzalı OTA Merkezi\n+ Şifreli Günlük SQLite Yedek"]
        TG["Lisansa Özel İzole Telegram QR Bot"]
    end

    BLUR -->|"Yalnızca Şüpheli An\n(Yüzü Sansürlü ~300 KB)"| API
    STORE -->|"60 sn Anonim Telemetri\n& Uzaktan Komut / Tanı Logu"| FLEET
    OTA -->|"İmzalı Kod/Model + Rollback"| STORE
    API -->|"Onaylı Alarm + 10 sn Video"| TG
```

---

## 🧠 4 Katmanlı Yapay Zekâ ve Kendi Eşyası Kalkanı

| Katman | Modül / Model | Boyut | Görevi |
| --- | --- | ---: | --- |
| **1. Kişi, Poz & Perspektif** | `yolo26n-pose_int8_openvino_model/` + [own_item_shield.py](GHOST%20DETECTION/ai_engine/own_item_shield.py) | `~6 MB` | 17 eklem takibi, `torso_height` ölçek normalizasyonu, 4 sinyalli kendi eşyası kalkanı, çift el gimbal zoom ve uzak kamera takviyesi |
| **2. Perakende Görsel Tespit** | `shoplifting_model_int8_openvino_model/` (`50-epoch`, `68.657` görüntü) | `~5 MB` | 2× genişletilmiş kişi kırpıntısı üzerinde gizleme/ürün alma tespiti |
| **3. İskelet & 3D Video Akışı** | `skeleton_stgcn_action.onnx` + `temporal_action_model_v3_int8.onnx` | `298 KB` + `30 MB` | 24 kare iskelet grafiği + 16 kare 3D-CNN ile *gizleme vs rafa geri koyma* ayrımı |
| **4. Karar, Kalibrasyon & Bulut VLM** | `multimodal_ensemble.npz` + `store_calibrator.py` + `vlm_verifier.py` | `~9 MB` + Bulut | Mağaza içi otomatik geri bildirim kalibrasyonu + yalnızca şüpheli olayda 2 aşamalı Gemini VLM insan-seviyesi teyit (~₺0,03/olay) |

---

## 🔐 Güvenlik, Şifreleme ve KVKK (6698) Garantileri

Bu depo **açık incelemeye uygundur**: hiçbir gerçek API anahtarı, VDS şifresi, özel imza anahtarı (`.key`, `.cred`, `.env`, `.dpapi`, `.pfx`) veya müşteri verisi depoda **bulunmaz**; her commit **GitHub CodeQL**, **Gitleaks** ve **Bandit SAST** tarafından otomatik taranır.

| Katman | Koruma Yöntemi |
| --- | --- |
| **Veri İletimi (In-Transit)** | Mağaza ↔ Central Hub arasında zorunlu **TLS 1.2+** ve **Ed25519 sertifika sabitleme** (`hub_link.py` ↔ `hub_tls.py`); alan adı bağlandığında tek komutla otomatik yenilenen Let's Encrypt HTTPS (`enable_domain_tls.sh`). |
| **Diskte Şifreleme (At-Rest)** | Central Hub `hub.db` içindeki tüm hassas sütunlar (lisans anahtarları, mağaza adları, e-postalar, IP adresleri, Telegram sohbet ID'leri, notlar, pilot raporları, tanı logları) sütun AAD bağlamalı **AES-256-GCM** (`hub_vault.py`) ile şifrelenir. |
| **Windows Mağaza PC Sırları** | Yerel token ve yapılandırma sırları **Windows DPAPI** ile korunur; uzaktan çekilen tanı logları gönderilmeden önce RTSP şifresi ve token desenlerinden otomatik arındırılır. |
| **KVKK Yüz Sansürü & İmha** | Tüm yerel ve bulut kayıtlarda baş/yüz bölgesi otomatik bulanıklaştırılır; yerel kayıtlar yapılandırılan sürede (varsayılan 48 saat), isteğe bağlı şifreli sunucu yedeği en geç 30 günde otomatik silinir. |
| **Ed25519 Lisans & OTA** | Hem çevrimdışı/çevrimiçi lisans anahtarları hem de uzaktan OTA kod/model paketleri **Ed25519** ile imzalanır; istemcide yalnızca genel doğrulama anahtarı yer alır. |

Ayrıntılı güvenlik politikası için: **[SECURITY.md](SECURITY.md)**

---

## 📊 Ölçülmüş Doğruluk, Resmî CI Test Matrisi, Golden Benchmark ve k6 Yük Testleri

### 1. Resmî GitHub Actions Otomatik Doğrulama Matrisi (Her Commit'te Çalışır)
Tüm testler her push ve PR'da bağımsız GitHub Actions Ubuntu/Windows sunucularında otomatik çalıştırılır ve canlı rozetlerle doğrulanır ([tüm resmî CI koşularını görüntüle](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions)):

| Doğrulama Paketi | Kapsam & Test Edilen Senaryolar | Resmî Sonuç | Kaynak / İş Akışı |
| --- | --- | :---: | --- |
| **Kendi Eşyası Kalkanı, Gemini Sessiz Doğrulama & Anti-Bypass** | Cep→karın, çapraz el transferi, T+15s telefon bakma, kulak görüşmesi, HSV el yaması sürekliliği, Gemini `own_item` sıfır ışık/bildirim (`balanced` + `eco`), **ard arda kendi eşyası → hemen üstüne hırsızlık (raf poligonsuz) yakalama** | **✅ `10/10` GEÇTİ** | [test_own_item_shield.py](GHOST%20DETECTION/ai_engine/test_own_item_shield.py) · [Testler CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml) |
| **Golden CCTV Çok Açılı Regresyon Kapısı** | `1.0x` yakın, `0.5x` orta, `0.25x` uzak tavan, yan koridor, çanta içi gizleme, telefon sonrası anti-bypass hırsızlık ve 6 normal/kendi eşyası senaryosu | **✅ `12/12` (%100 Recall / %100 Precision)** | [golden_benchmark.py](GHOST%20DETECTION/scripts/golden_benchmark.py) · [Testler CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml) |
| **AI Motoru, KVKK (6698), Clip AI, Çoklu Hırsız & Canlı Öğrenme** | Yüz sansürü, veri imha, DPAPI/gizlilik rızası, yerel geri bildirim kalibrasyonu, çoklu eşzamanlı hırsız, paket/tüketim/kap-kaç/bel gizleme, çift akış RTSP, Ed25519 OTA geri alma | **✅ `417+` Pytest GEÇTİ** | [Testler CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml) |
| **Ghost Central Hub Güvenlik, Dinamik Gemini Havuzu & PostgreSQL 17 MVCC** | AES-256-GCM sütun şifreleme, Ed25519 TLS pinning, kalıcı VLM kotası, global Gemini havuzu otomatik bölüştürme, **PostgreSQL 16/17 16-thread paralel MVCC + advisory lock kotası + `FOR UPDATE SKIP LOCKED` + sıfır-kayıp göç + sıcak şifreli `pg_dump`/`pg_restore`** | **✅ `26/26` (SQLite + PG CI) + `test_kur` GEÇTİ** | [test_hub.py](central_hub/test_hub.py) · [Testler CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/tests.yml) |
| **Grafana k6 Çoklu Mağaza Yük & Stres Testi** | 20 eşzamanlı VU (15 mağaza filosu heartbeat/pilot rapor/lisans + 5 admin paneli), TLS + AES-256-GCM | **✅ `4.022 istek`, `%0,00 hata`, `p95=42,5 ms`** | [hub_load_test.js](tests/k6/hub_load_test.js) · [k6 CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/k6-load-test.yml) |
| **Güvenlik, Gizli Veri & Tedarik Zinciri Denetimi** | GitHub CodeQL v4 (Python+JS), Gitleaks gizli veri taraması, Bandit SAST, OpenSSF Scorecard, CycloneDX v1.6 SBOM + kod kapsaması | **✅ GEÇTİ (0 sızıntı, 0 kritik)** | [Security CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/security.yml) · [SBOM CI](https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/actions/workflows/sbom-and-coverage.yml) |

### 2. Otomatik Golden CCTV Regresyon Kıyaslaması (`scripts/golden_benchmark.py`)
Her kod değişikliğinde GitHub Actions üzerinde otomatik çalışan 12 senaryoluk çok açılı (`1.0x` yakın, `0.5x` orta, `0.25x` uzak tavan) regresyon kapısı:

| Metrik | Sonuç | CI Kapı Eşiği |
| --- | ---: | --- |
| **Yakalama (Recall)** | **`%100,0`** (`6/6` hırsızlık + anti-bypass) | `>= %95,0` |
| **Kesinlik (Precision)** | **`%100,0`** (`0/6` yanlış alarm — cep→karın, kulak telefonu, kasa iade dahil) | `>= %95,0` |
| **F1 Skoru** | **`%100,0`** | `>= %95,0` |
| **Kural + Kalkan Gecikmesi (p50 / p95)** | **`0,10 ms` / `0,17 ms`** | `< 5,0 ms` |

### 3. Grafana k6 Çoklu Mağaza Yük & Stres Testi (`tests/k6/hub_load_test.js`)
Her push'ta GitHub Actions üzerinde gerçek TLS + AES-256-GCM şifreli `Ghost Central Hub` üzerinde **20 eşzamanlı sanal kullanıcı** (15 mağaza filosu heartbeat + pilot rapor + lisans sync ve 5 eşzamanlı yönetici paneli) çalıştırılır:

| k6 Metriği (Resmî GitHub Actions Ölçümü) | Sonuç | SLO Hedefi |
| --- | ---: | --- |
| **Toplam İstek & Verim** | **`4.022 istek`** (`179,9 req/sn`) | 20 eşzamanlı VU |
| **Hata Oranı (`http_req_failed`)** | **`%0,00`** (`0 / 4.022`) | `< %1,0` |
| **Genel Gecikme (`p50` / `p95` / `p99`)** | **`40,5 ms` / `42,5 ms` / `43,9 ms`** | `p95 < 350 ms` |
| **Mağaza Heartbeat + Pilot Rapor (`p95`)** | **`3,1 ms`** (AES-256-GCM şifreli yazma) | `< 300 ms` |
| **Admin Overview Şifreli Okuma (`p95`)** | **`44,9 ms`** | `< 400 ms` |

- Canlı k6 sonuç tablosu ve indirilebilir `k6_summary.json` raporu her çalışmada **Actions → k6 Load & Stress Test** sekmesinde yayınlanır; ayrıca **SBOM & Code Coverage** iş akışı her push'ta resmî **`CycloneDX v1.6` SBOM** (`15` bağımlılık) ve çekirdek test kapsama raporu (**`%70,1`**) üretir.

### 4. Gerçek Saha CCTV Holdout Doğrulaması (Şeffaflık Kaydı)
Aşağıdaki rakamlar eğitimde hiç kullanılmamış gerçek CCTV kliplerinde **yalnızca yerel CPU** (`balanced` profil, bulut Gemini VLM kapalı) ile ölçülmüştür; tam rapor **[GHOST DETECTION/VERIFICATION_REPORT.md](GHOST%20DETECTION/VERIFICATION_REPORT.md)** dosyasındadır:

| Veri Kümesi (Hiç Görülmemiş Dilim) | Klip | Panel Uyarısı (`alarm` + `suspect`) | Telefon Push Alarmı (`alarm`) |
| --- | ---: | ---: | ---: |
| **Görülmemiş Normal Alışveriş** (`test_gorulmemis/normal`) | 20 | `%15,0` (3/20) | **`%5,0` (1/20)** |
| **Gerçek Market Normal** (`SD2/normal`) | 20 | `%5,0` (1/20) | **`%5,0` (1/20)** |
| **Zor Negatif: Ürüne Bakıp Bırakma** (`SD2/see and let`) | 20 | **`%0,0` (0/20)** | **`%0,0` (0/20)** |
| **Toplam Negatif (60 Klip — Yanlış Alarm)** | **60** | `%6,7` (4/60) | **`%3,3` (2/60)** |
| **Gerçek Market Hırsızlığı** (`SD2/shoplifting`) | 20 | **`%60,0` (12/20)** | **`%60,0` (12/20)** |

> *Not:* Bulut 2 aşamalı Gemini VLM doğrulaması aktif edildiğinde, yerel düşük eşikli şüpheli adayların (uzak kamera, arka dönme, bel/mont şişkinliği, çoklu sinyal) görsel teyidi bulutta yapılarak gerçek yakalama oranı belirgin biçimde yükselirken yanlış alarmlar elenir.

---

## ⚡ Performans Profilleri ve Çok Kameralı Ölçekleme

| Profil | Hedef Donanım | Aktif Mimariler | Önerilen Kamera Sayısı |
| --- | --- | --- | --- |
| **`eco`** | 2–4 çekirdek eski PC, 4 GB RAM | YOLO26n-Pose INT8 (`320px`) + `OwnItemShield` + ST-GCN | 1–4 kamera |
| **`balanced`** | 4+ çekirdek Intel/AMD CPU, 8 GB RAM | 4-katmanlı INT8 motor + Dual-Stream RTSP + D3D11 HW Decode + Bulut VLM | 4–12 kamera |
| **`pro` + Multi-Process Sharding** | 8+ çekirdek modern PC / NVR Sunucu, 16 GB+ RAM | `fleet_worker.py` çoklu süreç bölme + Dual-Stream + GPU Twin (OpenVINO iGPU/NPU) | 16–50+ kamera |

---

## 🛠️ Kurulum, Test ve Derleme Komutları

### 1. Tüm Otomatik Testler & Golden Benchmark
```bash
# Golden CCTV Regresyon Kıyaslaması
python "GHOST DETECTION/scripts/golden_benchmark.py" --min-recall 0.95 --min-precision 0.95

# Yapay Zekâ Motoru & KVKK Testleri
cd "GHOST DETECTION"
GHOST_NO_AUTOSTART=1 python -m pytest -rs

# Central Hub Şifreleme, TLS, Yedekleme & Filo Testleri
cd central_hub
python test_hub.py
python test_kur.py

# Ödeme Akışı Testleri (Mock iyzico & Stripe)
node --test odeme_testi/odeme.test.js
```

### 2. Grafana k6 Yük Testini Yerelde Çalıştırma
```bash
k6 run -e HUB_URL=https://127.0.0.1:18443 tests/k6/hub_load_test.js
```

### 3. Windows Tek Tık Kurulum Paketi (`GhostDetection_Setup.exe`)
```powershell
cd "GHOST DETECTION"
.\scripts\build_release.ps1
# Kod imzalama sertifikasıyla üretmek için:
.\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "<SERTIFIKA_THUMBPRINT>"
```

---

## 📂 Depo Yapısı

```text
GHOST-DETECTION/
├── .github/
│   ├── dependabot.yml                    # Otomatik haftalık pip & GitHub Actions güvenlik güncellemeleri
│   └── workflows/
│       ├── tests.yml                     # CI: Compile, Ruff, Golden Benchmark, 415+ Pytest, Central Hub, Node Ödeme
│       ├── k6-load-test.yml              # Grafana k6 20-VU TLS + AES-256-GCM Central Hub Yük & Stres Testi
│       ├── security.yml                  # CodeQL v4 (Python + JS), Gitleaks Gizli Veri Koruması & Bandit SAST
│       ├── scorecard.yml                 # Linux Foundation OpenSSF Scorecard (Resmî Güvenlik Rozeti + SARIF)
│       ├── sbom-and-coverage.yml         # CycloneDX 1.5 SBOM + Core Test Kapsama (Coverage) Raporu
│       └── windows-release.yml           # Otomatik Windows Inno Setup (.exe) Derleme ve Release Yayını
├── tests/k6/hub_load_test.js             # Grafana k6 çoklu mağaza + yönetici paneli yük senaryosu
├── central_hub/                          # Ghost Central Hub (VDS Komuta Merkezi)
│   ├── hub_server.py                     # TLS/HTTPS sunucu, VLM proxy, OTA manifest, tanı logu & filo API'leri
│   ├── db_backend.py                     # Çift-motor veritabanı katmanı (SQLite WAL + PostgreSQL MVCC bağlantı havuzu)
│   ├── hub_db.py                         # Sütun bazlı AES-256-GCM şifreli mağaza/lisans/kota/rapor deposu
│   ├── migrate_sqlite_to_pg.py           # Kriptografik doğrulamalı sıfır-kayıp SQLite -> PostgreSQL göç aracı
│   ├── hub_ui.py                         # Yönetici Paneli v3.0 Pro (Pilot Raporları, PDF/WP, QR, Loglar, OTA, Yedek)
│   ├── hub_vault.py & hub_tls.py         # AES-256-GCM kasa & Ed25519 sertifika sabitleme + Let's Encrypt hot-reload
│   ├── backup_hub.py                     # Otomatik şifreli sıcak yedekleme (SQLite backup & PostgreSQL pg_dump + pg_restore)
│   ├── enable_domain_tls.sh              # Tek komutla ücretsiz Let's Encrypt alan adı HTTPS kurulumu
│   └── test_hub.py & test_kur.py         # 26+ uçtan uca şifreleme, PostgreSQL MVCC, dinamik VLM havuz & kurulum testi
├── GHOST DETECTION/
│   ├── VERSION                           # Tek kaynak sürüm numarası (2.7.0)
│   ├── ai_engine/                        # FastAPI servisi, OpenVINO INT8 4-beyin motoru, Dual-Stream, Telegram QR
│   │   ├── detector.py                   # Ana çok kameralı analiz orkestratörü
│   │   ├── own_item_shield.py            # 4 sinyalli kendi eşyası kalkanı + torso_height perspektif normalizasyonu
│   │   ├── pose_track_manager.py         # Re-ID takip yaşam döngüsü ve uzak kamera köprüleme
│   │   ├── camera_adapter.py             # Dual-Stream RTSP (Sub/Main), D3D11 HW decode, 24s ring buffer
│   │   ├── update_manager.py             # Ed25519 imzalı OTA kod/model uygulayıcı + otomatik rollback
│   │   ├── ops_scheduler.py              # Pilot rapor telemetrisi, tanı logu temizleme/gönderimi, KVKK temizliği
│   │   └── web_ui/                       # Mağaza canlı izleme, kurulum sihirbazı, kasa ve mobil arayüzler
│   ├── ghost_detection_cpp/              # C++17 AVX2 hızlandırıcı DLL ve Windows Service host
│   ├── installer/GhostDetection.iss      # Inno Setup tek tık Windows kurulum betiği (INT8 modeller dahil)
│   └── scripts/golden_benchmark.py       # 12 senaryoluk çok açılı Golden CCTV Regresyon Kıyaslama Motoru
├── docs/                                 # Web sitesi, KVKK belgeleri ve ödeme entegrasyonu
├── odeme_testi/                          # Ödeme doğrulama testleri
└── SECURITY.md                           # Güvenlik ve KVKK şeffaflık politikası
```
