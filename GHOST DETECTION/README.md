# Ghost Detection Pro v2.3.0

Tek mağaza bilgisayarında (eski SSE2 işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 çalışan, **%100 yerel video işlemeli (KVKK uyumlu)** yarı otomatik mağaza güvenlik uyarısı, olay inceleme, interaktif **Telegram Komuta Merkezi** ve çoklu mağaza yönetim sistemi.

> **Yarı otomatik güvenlik ilkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketi algılandığında mağaza ekibine kanıt klibiyle *"Ürün bedene alındı. Çıkışta kontrol edin."* uyarısı iletir; durdurma, ödeme kontrolü ve hukuki kararlar yalnızca mağaza işletmecisine ve görevli personeline aittir.

---

## Neler Yeni? (v2.3.0)

1. **İnteraktif Telegram Komuta Merkezi & KVKK Yüz Maskeleme (0 TL, Port Açmadan):**
   - Mağaza ekibi ek APK kurmadan doğrudan **Telegram** üzerinden olayın kısa, yeşil odaklı videosunu alır.
   - Her uyarının altında 3 canlı buton bulunur: **👁️ Ben İlgileniyorum**, **🚨 Hırsızlık Doğrulandı** (kanıtı kilitler) ve **❌ Yanlış Alarm** (yerel AI kalibrasyonunu günceller).
   - Grup komutları: `/durum`, `/ozet`, `/sustur 30`, `/ac`.
   - **KVKK Yüz Bulanıklaştırma (`kvkk_blur_faces`):** YOLO26n-Pose kafa noktalarıyla Telegram'a giden videoda yüzler otomatik bulanıklaşır; orijinal net kayıt yalnızca yerel mağaza bilgisayarında saklanır.
   - **60 FPS Motor + Milimetrik Çift El Zoom + Kamera Sabotaj & Gece Görüşü Koruması** + tek tıkla SHA-256 doğrulamalı **Resmi Polis/Tutanak ZIP Paketi** (`RESMI_VAKA_TUTANAGI.html`).
2. **Yönetici Paneli, Canlı Video Hırsızlık Test Laboratuvarı ve Müşteri Lisans Üretici:**
   - **Rol Tabanlı Yetkilendirme (RBAC) & İşlem Kaydı (Audit Log):** `admin` (Yönetici) ve `staff` (Mağaza Personeli) rolleri; PBKDF2-HMAC-SHA256 parola koruması ve SQLite işlem günlüğü (`rbac_audit.db`).
   - **Canlı Video Hırsızlık Test Laboratuvarı:** Yönetici panelinden herhangi bir `.mp4/.avi/.mov` hırsızlık videosu yükleyip yapay zekânın kare kare tespitini MJPEG canlı yayın + sinyal zaman çizelgesiyle gözünüzün önünde izleyebilirsiniz.
   - **Müşteri Lisans Anahtarı Üretici (`license_manager.py`):** Müşterilerinize tek tıkla kriptografik (HMAC-SHA256) imzalı, çevrimdışı doğrulanabilen (`GP-PRO-YYYYMMDD-08C-ID-SIG`) lisans anahtarı ve hazır WhatsApp kurulum mesajı üretin, takip edin veya iptal edin.
3. **Modern, Kolay ve Erişilebilir Arayüz (`ai_engine/web_ui/`):**
   - 3 adımlı kolay kurulum sihirbazı (`/setup`), **A+ Büyük Yazı Modu**, klavye kısayolları (`Alt+1..6`), odak çerçeveleri ve **6 Adımlı Bağlantı Tanılama Ekranı**.
   - **Servis ve Kamera Sağlığı Ekranı:** Kamera bağlı/kopuk durumu, son kare yaşı, FPS, kopma sayısı, boş disk alanı ve model durumu.
   - **Olay İnceleme Zaman Çizelgesi:** Her uyarının hangi sinyallerle (görsel model, zamansal video, iskelet, karar motoru) oluştuğunu kanıt videosu ve personel kararıyla aynı ekranda gösterir.
   - **Mağaza & Kamera Performans Raporu + Önerili/Geri Alınabilir Kalibrasyon:** Yanlış alarm, kaçırılan olay, kesinti ve ortalama gecikme raporu; personel geri bildiriminden sonra eşik değişikliği önce **öneri** olarak sunulur, tek tıkla uygulanır ve istenirse **geri alınır**.
   - **Yedekleme & Yeni PC'de Doğrulanmış Geri Yükleme + Sürüm/Model Güncelleme ve Geri Alma (Rollback) + Çoklu Mağaza Filo Yönetimi (video taşımadan).**
4. **Modüler Mimari & Tek Kaynak Sürüm (`VERSION` = `2.3.0`):**
   - `detector.py` içinden `camera_adapter.py`, `detector_models.py`, `evidence_pipeline.py` ayrıştırıldı.
   - `server.py` 1.329 satırdan ~315 satıra indirilerek `server_state.py` ve `ai_engine/routers/` (`health_router.py`, `setup_router.py`, `incidents_router.py`, `admin_router.py`) altına bölündü.
   - Sürüm numarası tek kaynaktan (`VERSION` → `ai_engine/version.py`) okunur ve otomatik testle tüm bileşenlerde doğrulandığı kanıtlanır.
5. **Kendi eşyasına ve boş ele uyarı yok (`hand_state.py`):** Program iki elin ne tuttuğunu izler. Kendi cebinden ya da çantasından çıkardığı eşyayı aynı yere geri koyduğunu gördüğü kişi için uyarı vermez; ellerini boş gördüğü kişi için de yalnız hareketine bakarak uyarı vermez. Raftan ya da masadan alınıp cebe veya çantaya giren eşya eskisi gibi haber verilir. Şüphede uyarı verilir.

---

## Güvenlik Modeli

- **Varsayılan şifre yoktur.** İlk açılışta `admin` ve `personel` için rastgele şifre üretilir; yalnızca mağaza bilgisayarının kendi ekranında (kurulum sihirbazı 3. adım / Yönetici Paneli giriş kartı) gösterilir. İlk girişte şifre değiştirmek zorunludur (en az 10 karakter).
- **Kaba kuvvet koruması:** Aynı kullanıcı/IP için 5 hatalı denemede 15 dk kilit (HTTP 429). Uzaktan denemeler yerel konsoldaki yöneticiyi kilitleyemez.
- **Lisanslar Ed25519 ile imzalanır.** Üründe yalnızca açık anahtar bulunur; lisans yalnızca satıcı bilgisayarında (özel anahtar `~/.ghost_vendor/vendor_signing.key` veya `GHOST_VENDOR_PRIVATE_KEY`) üretilebilir. İmzasız "legacy" anahtarlar artık kabul edilmez.
- **Güncellemeler imzalı manifest + HTTPS** gerektirir: `python scripts/sign_update_manifest.py manifest.json`.
- **Filo heartbeat'i** mağaza başına `X-Fleet-Token` ister (mağaza filoya eklenirken bir kez gösterilir; uzak mağazada `heartbeat_token` ayarına girilir).
- **Mobil eşleştirme kodu tek kullanımlık** ve 24 saat geçerlidir. Cihaz/oturum anahtarları URL'de taşınmaz; video/görsel bağlantıları 10 dakikalık cihaz bilet (`ticket`) kullanır.
- **Firestore:** Telefonlar anonim Firebase Auth ile oturum açar; mağaza PC eşleştirmede `stores/{id}/members/{uid}` kaydı oluşturur ve yalnızca üyeler okuyabilir. Firebase Console → Authentication → **Anonymous** sağlayıcısı açık olmalı ve `firebase deploy --only firestore:rules` ile kurallar yayınlanmalıdır.
- **Kod İmzalama:** Windows SmartScreen ve ticari kurulum imzalaması için [CODE_SIGNING_REHBERI.md](CODE_SIGNING_REHBERI.md) ve `scripts/sign_release.ps1` kullanılır.

## Müşteriye Lisans Anahtarı Nasıl Verilir?

1. Kendi (satıcı) bilgisayarınızda paneli açın: **Yönetim → Lisanslar**.
2. "Satıcı imza anahtarı" kartı *Lisans üretilebilir* göstermiyorsa `~/.ghost_vendor/vendor_signing.key` içindeki satırı bir kez yapıştırıp **Anahtarı yükle**'ye basın (bu bilgisayarda şifreli saklanır, yedeklere girmez; müşteri bilgisayarlarına asla yüklemeyin).
3. Müşteriden kurulum ekranındaki **cihaz kimliğini** (`GHOST-XXXX-XXXX-XXXX`) alın, paket / süre / kamera sınırını seçip **Lisans anahtarı üret**'e basın.
4. **Müşteri mesajını kopyala** ile anahtarı ve kurulum adımlarını gönderin.

Lisans müşteri bilgisayarında saatlik denetlenir: süre dolunca analiz durur ve panelde uyarı çıkar; kamera sayısı lisanstaki sınırla kesilir. 14 günlük deneme bir bilgisayarda yalnızca bir kez başlatılabilir.

## Kurulum Akışı

`GhostDetection_Setup.exe` kurulduktan sonra servis açılır, USB kameraları ve şifresiz ağ kameralarını arka planda kendisi bağlar, ardından kurulum ekranı beş adımda ilerler:

1. **Mağaza ve lisans** — mağaza adı, mağaza türü, lisans anahtarı veya 14 günlük deneme.
2. **Yönetici şifresi** — yönetici (ve isteğe bağlı personel) şifresi burada belirlenir.
3. **Kameralar** — USB, IP kamera ve NVR/DVR kanalları otomatik taranır; kamera kullanıcı adı/şifresi bir kez girilince tüm kayıt cihazı kanalları (Hikvision, Dahua, Uniview, XMeye ve genel RTSP) bulunur. Analiz için düşük çözünürlüklü alt akış tercih edilir. Şifre tahmini yapılmaz; yalnızca girilen bilgiler denenir.
4. **Bölgeler (İsteğe Bağlı)** — raf çizmek zorunlu değildir; çizmeden devam edilirse tüm kamera otomatik izlenir. İsteğe bağlı olarak kasiyer/yasak alan, özel odak rafı, kasa ve çıkış bölgeleri çizilebilir.
5. **Telegram Bildirim & Komuta Merkezi** — Bot Token girilir, **"Chat ID'yi Otomatik Bul"** ile 20 saniyede bağlanır ve KVKK yüz bulanıklaştırma açılır.

**"Raftan aldı, kasaya uğramadan çıktı" kuralı:** Raf bölgesinde 1 saniyeden uzun kalan kişi için zamansal video modeli ilk aşamayı beklemeden kişi başına 3 saniyede bir çalışır. Kişi rafta şüpheli skor aldıktan sonra kasaya uğramadan çıkış bölgesine girerse uyarı verilir. Şüpheli skor yoksa (alışveriş yapmadan çıkan müşteri) uyarı verilmez. Şimdilik tek kamera içinde çalışır: raf, kasa ve çıkış aynı kamerada görünmelidir.

## Ölçülmüş Gerçek Doğruluk ve Performans

Tüm ayrıntılar, veri kümesi koşulları, KVKK doğrulamaları ve test kapsam matrisi **[VERIFICATION_REPORT.md](VERIFICATION_REPORT.md)** dosyasında dokümante edilmiştir:

### 1. Canlı 4-Beyinli Motor — 50 Epoch Model + Güncel Füzyon (200 Gerçek CCTV Klibi, CPU, Raf Çizmeden)

| Test Dilimi (Balanced profil, hassasiyet `0.65`) | Klip | Panel Uyarısı | Telefon Alarmı (`alarm`) | Not |
| --- | ---: | ---: | ---: | --- |
| **Held-Out Normal** (`test_gorulmemis/normal`, `--offset 25`) | 20 | `%15,0` (3/20) | **`%5,0` (1/20)** | Hiç dokunulmamış doğrulama dilimi |
| **Held-Out Market Normal** (`SD2/normal`, `--offset 25`) | 20 | `%5,0` (1/20) | **`%5,0` (1/20)** | Hiç dokunulmamış doğrulama dilimi |
| **Held-Out Bakıp Bırakma** (`SD2/see and let`, `--offset 25`) | 20 | **`%0,0` (0/20)** | **`%0,0` (0/20)** | Zor negatif (ürün inceleyip geri bırakma) |
| **Held-Out Toplam Negatif (Telefon Yanlış Alarmı)** | **60** | `%6,7` (4/60) | **`%3,3` (2/60)** | 60 görülmemiş negatif klipte yalnızca 2 telefon alarmı |
| **Held-Out Gerçek Market Hırsızlığı** (`SD2/shoplifting`, `--offset 25`) | 20 | **`%60,0` (12/20)** | **`%60,0` (12/20)** | Tuning (`%64`) ile tutarlı — overfit yok |
| **ÖNCE → SONRA Görülmemiş Hırsızlık** (`test_gorulmemis/shoplifting`) | 25 | `%12,0` → **`%60,0`** | `%12,0` → **`%56,0`** | 50-ep + 4-beyin füzyonu ile 5× sıçrama |
| **50 Epoch A/B Holdout (4-Beyin Birleşik)** (`test_gorulmemis`) | 127 | — | — | Eski YOLO `F1=0.3913` → sevk edilen YOLO26n `0.3429` → 4-Beyin **`F1=0.5185` (Recall `%66,7`)** (22 MB adayla `0.5455`) |

### 2. Önceki Standart Ölçümler ve Şeffaflık Kaydı

| Veri Kümesi | Klip | Kesinlik (Precision) | Yakalama (Recall) | Yanlış Alarm (FPR) |
| --- | ---: | ---: | ---: | ---: |
| `kisa_klipler` (eğitim verisiyle örtüşüyor — geçersiz) | 182 | ~~%92,39~~ | ~~%92,39~~ | ~~%7,78~~ |
| `dcsass_shoplifting` (dengeli alt küme) | 304 | **%92,00** (`23/25`) | **%15,13** (`23/152`) | **%1,32** (`2/152`) |
| `dcsass_shoplifting` (tam, eski temel) | 889 | %46,6 | %35,5 | %8,4 |
| `gorulmemis_256` | 256 | — | %34,7 | %4,4 |
| `sd2_uzun` (uzun uzak CCTV, raf çizimsiz) | 276 | — | %1,8 | %0,0 |

> **Geçersiz ölçüm uyarısı (2026-12-12):** `kisa_klipler` klasöründeki 92 hırsızlık videosu, gece eğitiminde kullanılan `Shoplifting - MNNIT` setindeki videolarla birebir aynıdır (dosya özetleriyle doğrulandı). Bu nedenle %92 değeri mevcut modellerin görmediği videolarda elde edilmiş bir sonuç değildir ve müşteri sunumlarında kullanılmamalıdır. Bağımsız ölçüm için yalnızca eğitimde hiç kullanılmamış kamera görüntüleri kullanılmalıdır.

- **Ölçülen CPU Hızı (`OpenVINO FP16`):** Tek ağ `320px` **19–26 ms** (saniyede 35 görüntü veren test kamerasında önizleme **34,3**; program kamera başına saniyede 5 kez bakar, sınır kaldırılınca **17,1** bakış yapabildi); sevk edilen 50 epoch YOLO26n `shoplifting_model` FP16 IR boyutu **`5,1 MB`**, `320px` **`3,4 ms`**, `480px` kırpıntı gecikmesi **`6,0 ms`**.
- **Hukuki Kanıt & PDF Raporlar:** Olaylar ekranından tek tıkla **SHA-256 dijital delil özetli Polis Tutanağı (PDF)** (`GET /api/cases/{case_id}/report`) ve Raporlar ekranından **Günlük Yönetici Raporu (PDF)** (`GET /api/reports/daily/print`) alınabilir.
- **Kanıt Klibi:** Varsayılan **10 sn** (`clip_pre_seconds=5` + `clip_post_seconds=5`, `8 FPS`) RAM halka tamponundan yazılır.
- **KVKK ve Veri Yolu:** Tüm ayarlar, veritabanları, günlükler ve kanıtlar kurulum klasörü dışında `%ProgramData%\Ghost Detection\` altında tutulur. Yüz kırpması varsayılan **KAPALI**dır.

---

## Kalite, Test ve Derleme Komutları

### 1. Tüm Otomatik Testler ve Windows Kabul Kontrolü
```powershell
cd "GHOST DETECTION"
.\scripts\run_quality_checks.ps1
```
Bu komut `compileall` + (varsa) `ruff` + tüm 5 Python test paketini (`test_v2_architecture.py`, `test_v21_product.py`, `test_v21_fast_rule.py`, `test_accuracy_pipeline.py`, `test_v23_platform.py`) + temiz Windows dağıtım kabul testini (`scripts/windows_acceptance_check.py`) çalıştırır.

### 2. Windows Kurulum Paketi (`dist\GhostDetection_Setup.exe`)
```powershell
cd "GHOST DETECTION"
.\scripts\build_release.ps1
# C++ bileşenlerini yeniden derleyip imzalamak için:
.\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "<SERTIFIKA_THUMBPRINT>"
```

### 3. Windows Kod İmzalama (Certum SimplySign / EV-OV / Pilot)
```powershell
cd "GHOST DETECTION"
.\scripts\sign_release.ps1 -Thumbprint "<SERTIFIKA_THUMBPRINT>"
.\scripts\sign_release.ps1 -VerifyOnly
```
Ayrıntılı adımlar için: [CODE_SIGNING_REHBERI.md](CODE_SIGNING_REHBERI.md).
