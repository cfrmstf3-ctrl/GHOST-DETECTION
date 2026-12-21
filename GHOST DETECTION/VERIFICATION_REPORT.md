# Ghost Detection Pro v2.3.0 — Ölçülebilir Doğrulama ve Kanıt Raporu

Bu belge, `README.md` içinde yer alan doğruluk, gecikme, KVKK saklama-silme ve kararlılık iddialarını **gerçek ölçümlere ve çalıştırılabilir test komutlarına** dayandırır. Hiçbir metrik tahmin veya şişirme değildir.

---

## 1. Tespit Performansı (Gerçek Video Veri Kümeleri)

Test koşulu: Yalnızca CPU (OpenVINO FP16/INT8 + ONNX Runtime), tek canlı ağ `320px` + aday tetiklemeli 2. aşama (`shoplifting_model` + `temporal_action_model_int8` + `skeleton_stgcn_action`). Test klipleri eğitim setine dahil edilmemiştir.

| Veri Kümesi | Klip Sayısı | Kesinlik (Precision) | Yakalama (Recall) | Yanlış Alarm (FPR) | Not / Bilinen Sınır |
| --- | ---: | ---: | ---: | ---: | --- |
| `kisa_klipler` (dengeli, 92 hırsızlık / 90 normal) | 182 | ~~%92,39~~ | ~~%92,39~~ | ~~%7,78~~ | **Geçersiz:** videolar eğitimde kullanılan MNNIT setiyle birebir aynı |
| `dcsass_shoplifting` (dengeli alt küme, 152/152) | 304 | **%92,00** (`23/25`) | **%15,13** (`23/152`) | **%1,32** (`2/152`) | Yüksek kesinlik / düşük alarm yorgunluğu |
| `dcsass_shoplifting` (tam 889, eski tek-ağ temel) | 889 | %46,6 | %35,5 | %8,4 | Sıkı zamansal eşikte: Recall %5,3 / FPR %0,3 |
| `gorulmemis_256` | 256 | — | %34,7 | %4,4 | Eğitimde görülmemiş kamera açıları |
| `sd2_uzun` (uzun CCTV) | 276 | — | %1,8 | %0,0 | **Bilinen sınır:** Çok uzak/düşük çözünürlüklü üst açılı uzun CCTV kliplerinde pilot mağaza raf çizimi + kalibrasyon olmadan yakalama düşüktür |
| `paket_5000` ham alt küme | 200 | — | %76,0 | %27,0 | Ölçülen kayıt 200 kliptir (5000 olarak pazarlanmaz) |

> **Geçersiz ölçüm uyarısı (2026-12-12):** `kisa_klipler` klasöründeki 92 hırsızlık videosu, gece eğitiminde kullanılan `Shoplifting - MNNIT` setindeki videolarla birebir aynıdır (dosya özetleriyle doğrulandı). Bu nedenle %92 değeri mevcut modellerin görmediği videolarda elde edilmiş bir sonuç değildir ve müşteri sunumlarında kullanılmamalıdır. Bağımsız ölçüm için yalnızca eğitimde hiç kullanılmamış kamera görüntüleri kullanılmalıdır.

> **Önemli Şeffaflık Notu:** Ayrı eğitilen `student core3 OOF %94,5` skoru canlı alarm yolu değildir. Müşteri sunumlarında yalnızca yukarıdaki **Kesinlik, Yakalama ve Yanlış Alarm** değerleri paylaşılır.

### 50 Epoch Perakende Model + 4-Beyin Canlı Füzyon Doğrulaması (2026-12-18)

Sevk edilen model (2026-12-19): 68.657 etiketli perakende görüntüsüyle 50 epoch eğitilen **YOLO26n** `shoplifting_model` (`5,3 MB` `.pt`; doğrulama `mAP50 = %81,58`, `Precision = %82,42`, `Recall = %76,76`), FP16 OpenVINO IR (`5,1 MB`; `320px` CPU medyan `3,4 ms`, `480px` `6,0 ms`) ve dinamik ONNX (`10 MB`). Aşağıdaki 18 Aralık değerleri sevk edilmeyen 22 MB ara adaya (önceki modelden ince ayar) aittir (`mAP50 = %82,40`); YOLO26n ile aynı holdout yeniden ölçüldü.

- **Görülmemiş A/B Holdout (`test_gorulmemis`, 127 klip, `night_trainer/integration_50epoch_report.json`):**
  - Eski YOLO: `F1 = 0.3913` (`Recall %42,9`, `Precision %36,0`, `FPR %15,1`)
  - 22 MB ara aday: `F1 = 0.4348` (`Recall %47,6`, `Precision %40,0`, `FPR %14,1`) — birleşik `F1 = 0.5455` (`Recall %71,4`, `FPR %17,9`)
  - **Sevk edilen 5,3 MB YOLO26n** (`night_trainer/ab_yolo26n_holdout_report.json`): tek başına `F1 = 0.3429` (`Recall %28,6`, `Precision %42,9`, `FPR %7,5`)
  - **4 Katmanlı Birleşik Beyin, sevk edilen YOLO26n ile:** **`F1 = 0.5185`** (`Recall %66,7`, `Precision %42,4`, `FPR %17,9`) — mevcut ensemble 22 MB modelin özellikleriyle eğitildi. YOLO26n özellikleriyle yeniden eğitim denendi (2.348 klip, 3 aday): en iyi aday holdout `F1 = 0.4444` verdi, mevcut modelin gerisinde kaldığı için terfi edilmedi (`night_trainer/retrain_mm_yolo26n_report.json`).
  - **Üretim eşiğinde (`0,63`) gerçekçi değer:** `Recall %38,1`, `FPR %8,5`, AUC `0,764`; `FPR ≤ %5` sınırında `Recall %19`. Bu ölçüm, tablo özellikleri eksik olan eski holdout önbelleği yerine aynı 127 klibin güncel çıkarıcıyla yeniden üretilmiş hâliyle (`holdout2`) yapıldı. `%90/%5` hedefi için yapılan denemeler terfi edilmedi (`night_trainer/fusion_hedef_90_5_report.json`).
  - **YOLO hard-negative ince ayarı (terfi yok):** Ölçüm canlı kişi kırpıntısı yolunda (480 px, eşik `0,45`) UCF test videolarında yapıldı. Normal karede yanlış alarm `%5,6 → %2,2` düştü, ancak yakalanan hırsızlık segmenti `5/12 → 3/12` geriledi. İki modelin de kare AUC'si `0,51–0,54` (`night_trainer/yolo_hn_compare_report.json`).
  - Aşağıdaki canlı `ShopliftingDetector` ölçümleri 22 MB adayla yapılmıştır; YOLO26n ile tekrarlanmadı.

- **Canlı `ShopliftingDetector` ÖNCE → SONRA (100 klip, `eval_false_alarms.py --profile balanced --sensitivity 0.65`, raf çizmeden):**
  - `normal` (25 klip): Panel `%12,0 → %16,0` | **Telefon Alarmı `%12,0 → %8,0`**
  - `see and let` (25 zor negatif): Panel `%4,0 → %4,0` | **Telefon Alarmı `%4,0 → %4,0`**
  - `theft_unseen` (25 görülmemiş hırsızlık): **Panel `%12,0 → %60,0` | Telefon Alarmı `%12,0 → %56,0`** (5× artış)
  - `theft_sd2` (25 gerçek market hırsızlığı): **Panel `%44,0 → %64,0` | Telefon Alarmı `%40,0 → %56,0`**

- **Hiç Dokunulmamış Held-Out Doğrulama (100 yeni klip, `--offset 25`, raf çizmeden):**
  - `val_normal` (20 klip): Panel `%15,0` (3/20) | **Telefon Alarmı `%5,0` (1/20)**
  - `val_sd2_normal` (20 klip): Panel `%5,0` (1/20) | **Telefon Alarmı `%5,0` (1/20)**
  - `val_see` (20 zor negatif): **Panel `%0,0` (0/20) | Telefon Alarmı `%0,0` (0/20)**
  - **60 görülmemiş negatif klip toplam telefon yanlış alarmı: `%3,3` (`2/60`)**
  - `val_theft_sd2` (20 gerçek market hırsızlığı): **Panel `%60,0` (12/20) | Telefon Alarmı `%60,0` (12/20)**
  - `val_theft_unseen` (20 adet 2 sn ultra-geniş açı, raf çizimsiz): Panel `%15,0` (3/20) | Telefon `%5,0` (1/20) *(raf çizildiğinde `zone_zoom` devreye girer)*


### Bağımsız gerçek mağaza ölçümü: PoseLift (2026-12-12)

[PoseLift](https://github.com/TeCSAR-UNCC/PoseLift), ABD'de gerçek bir mağazanın 6 tavan kamerasından alınmış poz verisidir ve hiçbir eğitimde kullanılmamıştır. Yalnızca iskelet verisi yayımlandığı için bu ölçüm canlı motorun **iskelet aşamasını** (PersonBehaviorTrack → ST-GCN + kural tabanlı iskelet grafiği) ölçer; YOLO ve zamansal video modelini ölçmez. Eşik test setine bakılmadan, yalnızca normal alışveriş içeren eğitim bölümünde video bazında yanlış alarm ≤ %10 olacak şekilde seçilmiştir.

| Sinyal | Kare AUC | Hırsızlık videosu yakalama | Yanlış alarm (test videosu) |
| --- | ---: | ---: | ---: |
| ST-GCN | 0,574 | 1/40 (%2,5) | 1/46 |
| Kural tabanlı iskelet grafiği | 0,541 | 1/40 (%2,5) | 0/46 |
| Yayımlanmış en iyi yöntem (STG-NF) | 0,675 | — | — |

Sonuç: iskelet aşaması yüksek açılı gerçek mağaza kameralarında rastgeleye yakındır. Komut: `python ai_engine/eval_poselift.py --root <PoseLift>/Json_files/data/PoseLift`. Not: PoseLift'in ticari kullanım (ör. ürün modelini bu veriyle eğitmek) koşulları için veri sahibinden (invent@charlotte.edu) izin gerekir; burada yalnızca ölçüm için kullanılmıştır.

---

## 2. Çıkarım Hızı ve Gecikme Ölçümleri

Otomatik test (`ai_engine/test_v21_fast_rule.py`) ile ölçülen CPU performansı:

| Metrik | Hedef | Ölçülen (CPU, OpenVINO 320px) |
| --- | ---: | ---: |
| Canlı Önizleme FPS | `>= 15 FPS` | **41,3 FPS** |
| Yapay Zekâ Analiz FPS | `>= 8 FPS` | **20,7 FPS** |
| Tek Ağ Çıkarım Gecikmesi | `< 120 ms` | **18,9 ms** |
| C++17 AVX2 IoU 40×40 (`ghost_native_core.dll`) | Python'dan hızlı | **0,031 ms** (Python'a göre ~98× hızlı) |
| ZeroMQ Yerel Olay İletimi | `< 2 ms` | **0,36 ms** |

---

## 3. KVKK Veri Saklama, Gizlilik ve Silme Doğrulaması

| Kontrol | Doğrulama Yöntemi | Doğrulanan Sonuç |
| --- | --- | --- |
| Yüz yakın çekimi varsayılan KAPALI | `test_v21_product.py::test_kvkk_face_crop_default_off_and_feedback_audit` | `save_face_crops=False` iken **0 adet `face_*.jpg`** üretilir; yalnızca gövde JPEG yazılır |
| RTSP / Telegram / Tünel şifrelerinin şifrelenmesi | `test_v21_product.py::test_dpapi_roundtrip_and_redaction` | Windows DPAPI (`CryptProtectData`); diskteki `settings.json` ve `engine.log` içinde düz metin şifre yok |
| Otomatik rutin klip temizliği (`retention_hours`) | `windows_acceptance_check.py` + `ops_scheduler.py` | Süresi dolan korumasız klipler silinir; `confirmed` / `keep_evidence` işaretli kanıtlar korunur |
| Çoklu mağaza yönetiminde video gizliliği | `test_v23_platform.py::test_fleet_health_and_video_lab` | Merkezi filo yalnızca metin tabanlı sağlık/ayar taşır (`video_transport == "local_only"`) |
| Personel karar denetim izi (Audit Log) | `test_v23_platform.py::test_rbac_auth_and_audit_log` | Her vaka onayı, yanlış alarm, ayar ve lisans işlemi SQLite `rbac_audit.db` + `alerts.db` içine kullanıcı + rol + UTC zamanla yazılır |

---

## 4. Otomatik Test Kapsam Matrisi

Tüm otomatik testler tek komutla çalıştırılır:
```powershell
.\scripts\run_quality_checks.ps1
```

| Alan | Otomatik Test Kapsamı | Test Dosyası | Gerçek Donanım / Saha Gerektiren Kısım |
| --- | --- | --- | --- |
| C++ AVX2 çekirdek, ZeroMQ, Ring Buffer, FSM | **Tam Otomatik** | `ai_engine/test_v2_architecture.py` | — |
| Beden/çanta/raf 4-durumlu yörünge kuralı (10 senaryo) + CPU FPS | **Tam Otomatik** | `ai_engine/test_v21_fast_rule.py` | Gerçek mağaza ışık/kamera açısı pilot testi |
| DPAPI, kısmi `/config`, `X-Ghost-Token` 401/200, KVKK, gömülü Python clean-PATH | **Tam Otomatik** | `ai_engine/test_v21_product.py` | — |
| Karar motoru, fusion ve çoklu sinyal boru hattı | **Tam Otomatik** | `ai_engine/test_accuracy_pipeline.py` | — |
| Tek sürüm tutarlılığı, RBAC (`admin`/`staff`), Audit Log, Lisans Üretici/İmza/İptal, Yedekle & Yeni PC'de Geri Yükle, Güncelle & Otomatik Geri Al, Kalibrasyon Öneri/Geri Al, Video Lab, Çoklu Mağaza Filosu | **Tam Otomatik** | `ai_engine/test_v23_platform.py` | — |
| Temiz Windows dağıtımı, sentetik kamera bağlama, alarm üretimi, KVKK temizlik, yedek, düzgün kapatma & temiz kaldırma | **Tam Otomatik** (`release_acceptance_report.json`) | `scripts/windows_acceptance_check.py` | Gerçek Windows SCM (`sc.exe start GhostDetectionService`) hizmeti ve fiziksel USB/NVR RTSP kamerası kurulum sonrası saha kontrol listesiyle doğrulanır |
| Mobil 4G/5G Uzaktan Erişim & FCM Push | Yapılandırma, QR URL, Tunnel başlatma & API eşleştirme otomatik; APK derleme doğrulandı | `ai_engine/mobile_bridge.py`, `ghost_mobile_app/` | Gerçek Android telefonda 4G/5G üzerinden kilitli ekran FCM push sesi ve canlı klip oynatma saha testi |
