# Ghost Detection Pro v2.3.0 — Ölçülebilir Doğrulama ve Kanıt Raporu

Bu belge, `README.md` içinde yer alan doğruluk, gecikme, KVKK saklama-silme ve kararlılık iddialarını **gerçek ölçümlere ve çalıştırılabilir test komutlarına** dayandırır. Hiçbir metrik tahmin veya şişirme değildir.

---

## 1. Tespit Performansı (Gerçek Video Veri Kümeleri)

Test koşulu: Yalnızca CPU (OpenVINO FP16/INT8 + ONNX Runtime), tek canlı ağ `320px` + aday tetiklemeli 2. aşama (`shoplifting_model` + `temporal_action_model_int8` + `skeleton_stgcn_action`). Test klipleri eğitim setine dahil edilmemiştir.

| Veri Kümesi | Klip Sayısı | Kesinlik (Precision) | Yakalama (Recall) | Yanlış Alarm (FPR) | Not / Bilinen Sınır |
| --- | ---: | ---: | ---: | ---: | --- |
| `kisa_klipler` (dengeli, 92 hırsızlık / 90 normal) | 182 | **%92,39** (`85/92`) | **%92,39** (`85/92`) | **%7,78** (`7/90`) | **Düzeltme (Aralık 2026):** bu satır `uygulama_testi.py` ile `mode="custom"` yolunda ölçülmüştür, canlı `pose` yolu değildir. Canlı yol ölçümü için bkz. Bölüm 1.1 |
| `dcsass_shoplifting` (dengeli alt küme, 152/152) | 304 | **%92,00** (`23/25`) | **%15,13** (`23/152`) | **%1,32** (`2/152`) | Yüksek kesinlik / düşük alarm yorgunluğu |
| `dcsass_shoplifting` (tam 889, eski tek-ağ temel) | 889 | %46,6 | %35,5 | %8,4 | Sıkı zamansal eşikte: Recall %5,3 / FPR %0,3 |
| `gorulmemis_256` | 256 | — | %34,7 | %4,4 | Eğitimde görülmemiş kamera açıları |
| `sd2_uzun` (uzun CCTV) | 276 | — | %1,8 | %0,0 | **Bilinen sınır:** Çok uzak/düşük çözünürlüklü üst açılı uzun CCTV kliplerinde pilot mağaza raf çizimi + kalibrasyon olmadan yakalama düşüktür |
| `paket_5000` ham alt küme | 200 | — | %76,0 | %27,0 | Ölçülen kayıt 200 kliptir (5000 olarak pazarlanmaz) |

### 1.1 Canlı `pose` yolu: eski ve yeni el yörüngesi kuralı (Aralık 2026)

Yöntem: Uygulamanın canlı kullandığı `ShopliftingDetector._analyze_frame` (`mode="pose"`) her klibe kare kare uygulandı. İlk alarmda klip "alarm" sayıldı. Orta hassasiyet (`0.65`), çizili raf bölgesi yok, CPU. Klip başına sonuç: alarm var / yok. Aynı 240 CCTV klibi (her veri kümesinden 40 hırsızlık + 40 normal) eski ve yeni motorla ölçüldü.

| Veri Kümesi | Eski: Yakalama | Eski: Normal klipte alarm | Yeni: Yakalama | Yeni: Normal klipte alarm |
| --- | ---: | ---: | ---: | ---: |
| `shop_dataset` (704×576 geniş açı) | %27,5 (11/40) | %5,0 (2/40) | **%37,5** (15/40) | %17,5 (7/40) |
| `s3_cctv` (yakın plan) | %97,5 (39/40) | %50,0 (20/40) | %97,5 (39/40) | %60,0 (24/40) |
| `dcsass_shoplifting` | %30,0 (12/40) | %15,0 (6/40) | **%32,5** (13/40) | %27,5 (11/40) |
| **Toplam** | %51,7 (62/120) | %23,3 (28/120) | **%55,8** (67/120) | %35,0 (42/120) |

Yeni kural: eski motorun yakaladığı hırsızlıkların hiçbirini kaybetmedi, 5 yeni hırsızlık yakaladı ve 14 normal klipte yeni alarm verdi.

Değişen davranışlar:
- Gövde yakınında başlayıp uzağa uzanan el artık "Kendi eşyası" sayılmıyor. Örnek: çantadan dolaba, oradan tekrar çantaya. Raf/dolap kavraması olarak izleniyor.
- Ürün başka ele geçse de izleniyor.
- Ürün çantada kaybolsa da izleniyor.
- Düşük FPS'te (3 fps) de çalışıyor.
- Yeni yanlış alarm frenleri:
  - Yürürken savrulan kol kısa sürede kavrama sayılmıyor.
  - Yüze veya kulağa giden el (telefon) kavrama sayılmıyor.
  - Bayat gizleme pencereleri birleştirilmiyor.
  - Gövdesi tam görünmeyen kişide "elin kaybolması" kuralı uygulanmıyor.

Yeni yanlış alarmların çoğu, ürünü göğse veya bele yakın tutup inceleyen ya da geri koyan kişilerdir. Bu, hırsızlık kliplerindeki "montun içine sokma" hareketine görüntüde çok benzer. Ürün tercihi gereği bu tarafta hassas bırakıldı. "Düşük" hassasiyet (`0.50`) bu 14 yeni yanlış alarmın 5'ini kaldırır, ancak kazanılan 5 yakalamanın 2'sini de kaybettirir.

Bilinen sınırlar:
- Sırtı kameraya dönük gizleme el iskeletinde görünmez.
- Çok küçük görünen kişilerde el noktaları güvenilmezdir.

Kural testleri: `ai_engine/test_v21_fast_rule.py`. 10 eski senaryoya ek olarak 11, 11b ve 12–23 numaralı senaryolar var.

> **Önemli Şeffaflık Notu:** Ayrı eğitilen `student core3 OOF %94,5` skoru canlı alarm yolu değildir. Müşteri sunumlarında yalnızca yukarıdaki **Kesinlik, Yakalama ve Yanlış Alarm** değerleri paylaşılır.

### 1.2 Görülmemiş kameralar, 256 px ürün modeli ve yeni kapı eşikleri (Aralık 2026)

Yöntem: `ai_engine/canli_yol_olcum.py`. Canlı `pose` yolu (`_analyze_frame`) her klibe uygulanır, raf çizimi yok, hareket kapısı kapalı, CPU. Klip, en az bir uyarı verdiyse "alarm" sayılır. Eşik eğrileri `--gate-scores` ile tek koşuda çıkarılır. İki küme kullanıldı:

- **Görülmemiş kameralar** (`dcsass_bolunmus/test_gorulmemis`, 49 hırsızlık / 207 normal): zamansal model bu kümeyi eğitimde hiç görmedi. **Gerçek performansın en dürüst ölçüsü budur.**
- **Shoplifting Dataset 2.0** (109 hırsızlık / 167 normal): zamansal model bu kümenin ~%85'i ile **eğitilmiştir**; kapı ve ürün modelinin eğitim verisi bilinmiyor (kapının eğitim kodu repoda yok). Buradaki sonuçlar iyimser kabul edilmelidir.

**Ürün kırpıntısı modeli düzeltmesi:** Kod bu modeli 256 px'te çalıştıracak şekilde yazılmıştı ama paketteki IR statik 480 dışa aktarılmıştı; yeniden boyutlandırma hatası sessizce yutuluyor ve her çağrı ~3,5 kat işlem yapıyordu. Model dinamik dışa aktarıldı; 256 px'te skorlar aşağı kaydığı için kapı eşikleri eşit yanlış alarm noktasından yeniden seçildi (Düşük/Orta/Yüksek: 0,88/0,70/0,40 → 0,60/0,40/0,20). Sonuç: 4 kamerada kamera başına %20–35 daha fazla analiz.

| Küme / ayar | Eski (480 px) yakalama | Eski normalde alarm | Yeni (256 px) yakalama | Yeni normalde alarm |
| --- | ---: | ---: | ---: | ---: |
| Görülmemiş — Düşük | 2/49 | 4/207 | 5/49 | 2/207 |
| **Görülmemiş — Orta (varsayılan)** | **4/49 (%8,2)** | **7/207 (%3,4)** | **8/49 (%16,3)** | **4/207 (%1,9)** |
| Görülmemiş — Yüksek | 10/49 | 11/207 | 12/49 | 12/207 |
| Shoplifting Dataset 2.0 — Orta | 61/109 (%56) | 10/167 (%6,0) | 61/109 (%56) | 10/167 (%6,0) |

"Görülmemiş — Orta, yeni" satırı paketteki model ve eşiklerle normal alarm modunda uçtan uca ölçülmüştür; diğer satırlar kapı skorlarından eşik uygulanarak hesaplanmıştır.

**Bilinen sınır (açık söylenmesi gereken):** Eğitimde görülmemiş kameralarda varsayılan ayar hırsızlıkların yalnızca ~%16'sını yakalar. Eşik ayarı veya hızlandırma bunu çözmez; hedef mağazanın kendi kameralarından etiketli veriyle yeniden eğitim (pilot mağaza) gerekir.

Aynı çalışmada ölçülüp **varsayılana alınmayanlar**:

- **Raf çizimi** (Shoplifting Dataset 2.0, eski model, eşik 0,70): yakalama %56 → %68, ama normal kliplerde alarm %6,0 → %19,8. Kapı raf bilgisiyle eğitilmediği için yeniden eğitilene kadar önerilmez.
- **Zamansal nöbetçi** (R(2+1)D'nin her kişiyi izleyip doğrudan aday üretmesi, `GHOST_TEMPORAL_DIRECT`): Shoplifting Dataset 2.0'da neredeyse kusursuz görünür ama bu küme modelin eğitim verisidir. Görülmemiş kameralarda tepe skor ≥0,70 hırsızlıkların %12'sinde ve normal kliplerin de %12'sinde görülür, yani ayırt etmez; kapıyla birlikte açılınca yakalama 4→5, yanlış alarm 7→18. **Kapalıdır.**

**Hareket kapısı düzeltmesi:** Bu bölümdeki ve önceki ölçümler hareket kapısı kapalıyken yapılmıştır. Sahada açık olan kapı, uzak/yavaş kişilerde kamerayı hiç uyandırmıyordu (kişi sayısı ancak analizle bulunduğu için). Artık her kamera saniyede en az bir kez yoklanır ve kişi görüldükten sonra 3 sn uyanık kalır (`test_motion_gate_never_sleeps_blind`). Düzeltme öncesi sahadaki gerçek yakalama bu tablolardan da düşük olabilirdi.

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
| Beden/çanta/raf 4-durumlu yörünge kuralı (10 + 14 senaryo: dolaptan çantaya, el değiştirme, yürüme, telefon, düşük FPS) + CPU FPS | **Tam Otomatik** | `ai_engine/test_v21_fast_rule.py` | Gerçek mağaza ışık/kamera açısı pilot testi |
| DPAPI, kısmi `/config`, `X-Ghost-Token` 401/200, KVKK, gömülü Python clean-PATH | **Tam Otomatik** | `ai_engine/test_v21_product.py` | — |
| Karar motoru, fusion ve çoklu sinyal boru hattı | **Tam Otomatik** | `ai_engine/test_accuracy_pipeline.py` | — |
| Tek sürüm tutarlılığı, RBAC (`admin`/`staff`), Audit Log, Lisans Üretici/İmza/İptal, Yedekle & Yeni PC'de Geri Yükle, Güncelle & Otomatik Geri Al, Kalibrasyon Öneri/Geri Al, Video Lab, Çoklu Mağaza Filosu | **Tam Otomatik** | `ai_engine/test_v23_platform.py` | — |
| Temiz Windows dağıtımı, sentetik kamera bağlama, alarm üretimi, KVKK temizlik, yedek, düzgün kapatma & temiz kaldırma | **Tam Otomatik** (`release_acceptance_report.json`) | `scripts/windows_acceptance_check.py` | Gerçek Windows SCM (`sc.exe start GhostDetectionService`) hizmeti ve fiziksel USB/NVR RTSP kamerası kurulum sonrası saha kontrol listesiyle doğrulanır |
| Mobil 4G/5G Uzaktan Erişim & FCM Push | Yapılandırma, QR URL, Tunnel başlatma & API eşleştirme otomatik; APK derleme doğrulandı | `ai_engine/mobile_bridge.py`, `ghost_mobile_app/` | Gerçek Android telefonda 4G/5G üzerinden kilitli ekran FCM push sesi ve canlı klip oynatma saha testi |
