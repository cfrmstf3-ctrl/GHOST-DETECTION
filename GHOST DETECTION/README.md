# Ghost Detection Pro v2.2.0

Tek mağaza bilgisayarında (eski SSE2 işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 çalışan, **%100 yerel video işlemeli (0 TL bulut video maliyeti, KVKK uyumlu)** ticari mağaza hırsızlık tespit, vaka yönetimi ve mobil bildirim sistemi.

> **Yarı otomatik güvenlik ilkesi:** Sistem yüz tanıma yapmaz ve kimseyi otomatik suçlu ilan etmez. Şüpheli gizleme hareketi doğrulandığında mağaza personeline 10 saniyelik yeşil odak daireli video klibiyle *"Ürün bedene alındı. Çıkışta kontrol edin."* uyarısı iletir; müdahale ve doğrulama mağaza ekibine aittir.

---

## Mimari Özet (v2.2.0)

### 1. Windows Arka Plan Servisi ve Kurulum Paketi (`ghost_detection_cpp/`, `installer/`, `scripts/`)
- **`core_engine.exe`** (`src/service_host.cpp`): SSE2 x64 uyumlu Windows Hizmeti (`GhostDetectionService`). Kullanıcı oturum açmasa bile başlar, çökme durumunda 5 saniyede otomatik yeniden başlar (`sc failure ... restart/5000`).
- **`updater_service.exe`** (`src/updater_service.cpp`): Servisi başlatır, `/health` hazır olunca tarayıcıda ilk kurulumda `http://localhost:8080/setup`, sonrasında `http://localhost:8080/` yönetim panelini açar.
- **`GhostDetection.exe`** (`src/main.cpp`): İsteğe bağlı yerel Win32 masaüstü yedek arayüzü.
- **Güvenlik Duvarı & Yetki:** Kurulumda Windows Firewall üzerinden **yalnızca LAN (`LocalSubnet`)** için 8080 portu açılır. Yönetim paneli (`/`, `/setup`) sadece `localhost` üzerinden erişilebilir; eşleştirilmiş personel telefonları yalnızca kendi cihaz token'larıyla (`/clips/{id}.mp4`, `/alerts`, `/ws/mobile`) bağlanır.

### 2. Katmanlı Yerel Yapay Zekâ ve Oxania Analitik Motoru (`ai_engine/`)
- **Donanım Profilleyici & Kurulum (`system_setup.py`):** CPU/AVX2/VNNI/RAM taraması (`eco` / `balanced` / `pro` profil seçimi), HWID (`GHOST-XXXX-XXXX-XXXX`), sektör ön tanımları, ONVIF WS-Discovery + paralel LAN RTSP (554/8554) Hikvision/Dahua/Uniview/XMeye keşfi ve çift modlu QR cihaz eşleştirme.
- **Canlı Karar Motoru (`detector.py`, `fast_backend.py`):**
  - **ROI-Aware Uyku/Uyanma:** Çizili reyon alanında hareket yoksa AI uyku modunda kalır; işlemci boşa harcanmaz.
  - **Otomatik Yüksek Çözünürlüklü Kişi Kırpması (ROI-Zoom):** Uzaktaki küçük müşteriler ham 1080p/720p kareden kırpılıp `yolov8n-pose` OpenVINO modeline tam netlikte verilir.
  - **Ultra Hafif İskelet Zaman Serisi (`skeleton_temporal.py`):** Saf NumPy `< 0.5 ms` COCO-17 eklem grafiği + telefon, yürüme ve rafa geri bırakma (hard-negative) süzgeçleri.
  - **Aday Tetiklemeli 2. Aşama Doğrulama:** Şüpheli aday çıktığında `temporal_action_model_int8.onnx` (30 MB) ve `multimodal_ensemble.joblib` (9 MB) devreye girer.
  - **Oxania Görsel Analitik (`smart_analytics.py`, `ops_runtime.py`):** 10 saniyelik (5 sn önce + 5 sn sonra) RAM halka tamponundan MP4 kesiti üzerine yeşil odak dairesi ve yakınlaştırılmış pencere işler; düşme/bayılma tespiti (`FallDetector`) ve yoğunluk ısı haritası (`StoreHeatmap`) içerir.
- **Mağaza İçi Kalibrasyon (`store_calibrator.py`):** Personelin *"Doğrulandı / Yanlış Alarm"* işaretlemeleriyle yerel PC'de kamera başına eşik + L2 lojistik kalibrasyon yapar ve `alerts/hard_negatives/` arşivi biriktirir.
- **Vaka Gruplama & Gece Bakımı (`incident_manager.py`, `ops_scheduler.py`):**
  - Aynı oturumdaki mükerrer hareketleri tek Vaka Dosyasında (`VAKA-YYYYMMDD-NNN`) toplar, tek tıkla tutanak/polis ZIP paketi üretir.
  - Her gece korumasız rutin klipleri (24/48/72 saat) KVKK gereği kalıcı siler, günlük özet rapor üretir, 5 dakikada bir metin tabanlı sağlık sinyali (`Heartbeat` → HTTP veya Firebase Firestore `stores/{storeId}/health/latest`) gönderir ve gece SHA-256 doğrulamalı sessiz model güncellemesi kontrol eder.

### 3. Sıfır Maliyetli Mobil Uygulama Altyapısı (`ai_engine/mobile_bridge.py`, `ghost_mobile_app/`)
- **Video Sunumu (0 TL):** Mağaza Wi-Fi'ında doğrudan `http://<LAN_IP>:8080/clips/{id}.mp4`, dışarıda (4G/5G) port açmadan ücretsiz **Cloudflare Tunnel** (`cloudflared.exe`).
- **Push & Ekip Senkronizasyonu (0 TL):** **Firebase Cloud Messaging (FCM HTTP v1)** kilitli ekran uyandırma + **Cloud Firestore Spark** metin tabanlı `"Ben İlgileniyorum"` eşitleme (sıfır bayt video yüklemesi).
- **3 Ekranlı Flutter Mobil Uygulaması (`ghost_mobile_app/`):**
  1. `qr_setup_screen.dart` — Kayıt/şifre yok, 1 saniyelik QR eşleştirme.
  2. `live_feed_screen.dart` — 10 sn yeşil odak döngüsel MP4 oynatıcı + **Ben İlgileniyorum** + **Yanlış Alarm**.
  3. `cases_history_screen.dart` — Doğrulanmış vakalar + **Videoyu İndir / WhatsApp ile Paylaş**.
- **Kurulumsuz Web Yedeği (`ai_engine/web_ui/mobile.html`):** Uygulama indirmeden mağaza Wi-Fi'ından tarayıcıyla açılan PWA personel ekranı.

---

## Tek Tıkla Derleme ve Paketleme Komutları

### 1. Windows Kurulum Paketi (`dist\GhostDetection_Setup.exe`)
Windows 10/11 üzerinde PowerShell'i açıp tek komut çalıştırmanız yeterlidir (gömülü Python 3.12, `requirements_runtime.txt`, `ffmpeg.exe`, `cloudflared.exe` ve Inno Setup derlemesini otomatik yapar):

```powershell
cd "GHOST DETECTION"
.\scripts\build_release.ps1
# İsteğe bağlı: C++ kaynaklarını da yeniden derleyip Authenticode ile imzalamak için:
.\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "<SERTIFIKA_THUMBPRINT>"
```

### 2. Flutter Personel Mobil Uygulaması (`Android APK / iOS`)
Firebase SDK yapılandırmaları (`google-services.json`, `GoogleService-Info.plist`, `firebase_options.dart`), LAN HTTP izni (`network_security_config.xml`) ve `ghost_alerts_high` yüksek öncelikli push kanalı projede hazır olarak yapılandırılmıştır:

```bash
cd "GHOST DETECTION/ghost_mobile_app"
flutter pub get
flutter build apk --release
# Çıktı: build/app/outputs/flutter-apk/app-release.apk
```

### 3. Firebase Güvenlik Kuralları (`firebase/`)
Cloud Firestore ve Realtime Database kuralları `firebase/firestore.rules` ve `firebase/database.rules.json` dosyalarında tutulur (`ghost-detection-d7425`).

---

## Veri Yolları ve KVKK
- **Windows:** `%ProgramData%\Ghost Detection\` (`config\`, `logs\`, `alerts\`)
- **Linux (Geliştirme):** `~/.local/share/Ghost Detection/`
- RTSP şifreleri, Telegram tokenı ve Cloudflare tünel tokenı Windows **DPAPI (`CryptProtectData`)** ile şifrelenir.
- Ayrıntılı kurulum adımları için [KURULUM.txt](KURULUM.txt), lisans bildirimleri için [LICENSE.txt](LICENSE.txt) ve [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) dosyalarına bakın.
