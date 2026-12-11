# Ghost Detection Pro v2.3.0

Tek mağaza bilgisayarında (eski SSE2 işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 çalışan, **%100 yerel video işlemeli (KVKK uyumlu)** yarı otomatik mağaza güvenlik uyarısı, olay inceleme, uzaktan mobil bildirim (4G/5G destekli) ve çoklu mağaza yönetim sistemi.

> **Yarı otomatik güvenlik ilkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketi algılandığında mağaza ekibine kanıt klibiyle *"Ürün bedene alındı. Çıkışta kontrol edin."* uyarısı iletir; durdurma, ödeme kontrolü ve hukuki kararlar yalnızca mağaza işletmecisine ve görevli personeline aittir.

---

## Neler Yeni? (v2.3.0)

1. **Aynı Wi-Fi Şartı Olmadan Uzaktan Mobil Erişim (4G/5G):**
   - Kurulum paketi resmi `cloudflared.exe` ile birlikte gelir. Sistem açılışta otomatik ücretsiz **Cloudflare HTTPS Tüneli** oluşturur ve QR koda hem yerel ağ hem de uzaktan HTTPS bağlantısını gömer.
   - Flutter Android uygulaması (`GhostDetection_Mobile.apk`) hem QR kod tarama hem de WhatsApp'tan paylaşılan **"Uzaktan Bağlantı Linki Yapıştır"** ile farklı ağdan / 4G-5G'den anında bağlanır; PC yeniden başlarsa Firestore üzerinden yeni tünel adresini otomatik keşfeder.
2. **Yönetici Paneli, Canlı Video Hırsızlık Test Laboratuvarı ve Müşteri Lisans Üretici:**
   - **Rol Tabanlı Yetkilendirme (RBAC) & İşlem Kaydı (Audit Log):** `admin` (Yönetici) ve `staff` (Mağaza Personeli) rolleri; PBKDF2-HMAC-SHA256 parola koruması ve SQLite işlem günlüğü (`rbac_audit.db`).
   - **Canlı Video Hırsızlık Test Laboratuvarı:** Yönetici panelinden herhangi bir `.mp4/.avi/.mov` hırsızlık videosu yükleyip yapay zekânın kare kare tespitini MJPEG canlı yayın + sinyal zaman çizelgesiyle gözünüzün önünde izleyebilirsiniz.
   - **Müşteri Lisans Anahtarı Üretici (`license_manager.py`):** Müşterilerinize tek tıkla kriptografik (HMAC-SHA256) imzalı, çevrimdışı doğrulanabilen (`GP-PRO-YYYYMMDD-08C-ID-SIG`) lisans anahtarı ve hazır WhatsApp kurulum mesajı üretin, takip edin veya iptal edin.
3. **Modern, Kolay ve Erişilebilir Arayüz (`ai_engine/web_ui/`):**
   - 3 adımlı kolay kurulum sihirbazı (`/setup`), **A+ Büyük Yazı Modu**, klavye kısayolları (`Alt+1..6`), odak çerçeveleri ve **6 Adımlı Bağlantı Tanılama Ekranı**.
   - **Servis ve Kamera Sağlığı Ekranı:** Kamera bağlı/kopuk durumu, son kare yaşı, akış FPS'i ve kamera başına gerçek AI analiz FPS'i, kopma sayısı, boş disk alanı ve model durumu.
   - Yerel kamera keşfi Windows DirectShow/MSMF, macOS AVFoundation ve Linux V4L2 backend'lerini sırayla dener; 32 yerel kamera indeksine kadar tarar ve açılışta kayıtlı kameralar yanıt vermiyorsa yeniden keşfi dener.
   - **Olay İnceleme Zaman Çizelgesi:** Her uyarının hangi sinyallerle (görsel model, zamansal video, iskelet, karar motoru) oluştuğunu kanıt videosu ve personel kararıyla aynı ekranda gösterir.
   - **Mağaza & Kamera Performans Raporu + Önerili/Geri Alınabilir Kalibrasyon:** Yanlış alarm, kaçırılan olay, kesinti ve ortalama gecikme raporu; personel geri bildiriminden sonra eşik değişikliği önce **öneri** olarak sunulur, tek tıkla uygulanır ve istenirse **geri alınır**.
   - **Yedekleme & Yeni PC'de Doğrulanmış Geri Yükleme + Sürüm/Model Güncelleme ve Geri Alma (Rollback) + Çoklu Mağaza Filo Yönetimi (video taşımadan).**
4. **Modüler Mimari & Tek Kaynak Sürüm (`VERSION` = `2.3.0`):**
   - `detector.py` içinden `camera_adapter.py`, `detector_models.py`, `evidence_pipeline.py` ayrıştırıldı.
   - `server.py` 1.329 satırdan ~315 satıra indirilerek `server_state.py` ve `ai_engine/routers/` (`health_router.py`, `setup_router.py`, `incidents_router.py`, `admin_router.py`) altına bölündü.
   - Sürüm numarası tek kaynaktan (`VERSION` → `ai_engine/version.py`) okunur ve otomatik testle tüm bileşenlerde doğrulandığı kanıtlanır.

---

## Güncel Güvenlik ve Kamera İyileştirmeleri

`copilot/direct-bag-insertion` dalındaki güncel değişiklikler:

- **Açılışta çalışma:** Windows kurulum paketi AI motorunu otomatik başlayan Windows servisi olarak kaydeder; servis çökerse otomatik yeniden başlatma ayarlıdır. Uygulama başlangıcında yerel kamera bulunamazsa sonraki başlangıçta keşif tekrar denenir.
- **Kamera bağlantısı:** Yerel kamerayı işletim sistemine uygun yakalama backend'leriyle açmayı dener; kamera geçerli kare verene kadar kısa tekrar denemeleri yapar ve diğer backend'lere geçer.
- **Yönetici için acil uyarı:** Yeni güvenlik olayı geldiğinde panelde belirgin bir uyarı bandı gösterilir. Olaylar mevcut mobil bildirim hattına da iletilir.
- **Olay videosu:** Varsayılan kanıt aralığı olay öncesi 15 saniye ve olay sonrası 15 saniyedir. MP4 RAM halka tamponundan oluşturulur; disk yazımı sürekli kayıt şeklinde yapılmaz.
- **Yangın belirtisi:** Kamera görüntüsündeki renk ve zamansal değişimlerden yalnızca *olası yangın belirtisi* uyarısı üretilir. Bu deneysel yöntem yangın alarmı değildir, yangını doğrulamaz ve sertifikalı duman/ısı dedektörlerinin veya profesyonel yangın sisteminin yerine kullanılamaz. Gerçek yangın güvenliği için bağımsız, sertifikalı alarm sistemi kullanılmalıdır.
- **Performans ve doğruluk:** Tespit kuralları mevcut kamera/model/ROI ayarlarıyla çalışır; gerçek mağaza kamerası ve etiketli görüntülerle ayrıca doğruluk testi yapılmadan belirli bir hata oranı ya da her PC'de belirli FPS garantisi verilmez.

Bu değişiklikler feature dalında bulunur; `main` dalına alınmış oldukları anlamına gelmez.

---

## Müşteriye Lisans Anahtarı Nasıl Verilir?

1. Tarayıcıdan `http://localhost:8080/` panelini açın ve sol menüden **🔐 Yönetici Paneli** sekmesine girin.
2. Yönetici hesabınızla oturum açın (`admin`).
3. **🔑 Müşteri Lisans Üretici** sekmesinde Müşteri Adı, Mağaza Adı, Paket (`Deneme`, `Standart`, `Pro`, `Kurumsal`, `Ömür Boyu`), Süre (Gün) ve Kamera Limitini seçin (isteğe bağlı olarak müşterinin HWID kodunu girip tek PC'ye kilitleyebilirsiniz).
4. **✨ Lisans Anahtarı Üret** butonuna basın.
5. **💬 Müşteri Kurulum Mesajını Kopyala (WhatsApp)** butonuyla hazır anahtar ve 3 adımlı kurulum talimatını müşterinize gönderin. Müşteri bu anahtarı kurulum sihirbazına girdiğinde internet olmasa bile kriptografik imza doğrulamasıyla aktive olur.

---

## Ölçülmüş Gerçek Doğruluk ve Performans

Tüm ayrıntılar, veri kümesi koşulları, KVKK doğrulamaları ve test kapsam matrisi **[VERIFICATION_REPORT.md](VERIFICATION_REPORT.md)** dosyasında dokümante edilmiştir:

| Veri Kümesi | Klip | Kesinlik (Precision) | Yakalama (Recall) | Yanlış Alarm (FPR) |
| --- | ---: | ---: | ---: | ---: |
| `kisa_klipler` (canlı v2.2+ motor) | 182 | **%92,39** | **%92,39** (`85/92`) | **%7,78** (`7/90`) |
| `dcsass_shoplifting` (dengeli alt küme) | 304 | **%92,00** (`23/25`) | **%15,13** (`23/152`) | **%1,32** (`2/152`) |
| `dcsass_shoplifting` (tam, eski temel) | 889 | %46,6 | %35,5 | %8,4 |
| `gorulmemis_256` | 256 | — | %34,7 | %4,4 |
| `sd2_uzun` (uzun uzak CCTV) | 276 | — | %1,8 | %0,0 |

- **Ölçülen CPU Hızı (`320px` OpenVINO):** Önizleme **41,3 FPS**, Analiz **20,7 FPS**, tek ağ gecikmesi **18,9 ms**.
- **Kanıt Klibi:** Varsayılan **30 sn** (`clip_pre_seconds=15` + `clip_post_seconds=15`, `8 FPS`) RAM halka tamponundan yazılır.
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

### 3. Android Personel Uygulaması (`GhostDetection_Mobile.apk`)
```powershell
cd "GHOST DETECTION\ghost_mobile_app"
flutter pub get
flutter build apk --release
# Çıktı: build\app\outputs\flutter-apk\app-release.apk
```
