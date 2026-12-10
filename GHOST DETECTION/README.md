# Ghost Detection Pro v2.1.0

Tek mağaza bilgisayarında sistem Python kurulumu gerektirmeden çalışan, tamamen yerel (buluta görüntü göndermeyen) **yarı otomatik** Windows masaüstü market güvenlik ve kanıt kayıt uygulaması.

> **Yarı otomatik çalışma ilkesi:** Uygulama kimseyi hırsız ilan etmez. Yalnızca *"Urun bedene alindi. Cikista kontrol edin."* uyarısı üretir; ödeme ve çıkış kontrolü güvenlik personeline aittir. Kasaya bırakılan (çizili kasa bölgesi) veya bedenden/cepten çıkıp rafa geri konan eşya için uyarı vermez.

## Mimari ve Dosya Ağacı

- **Masaüstü Arayüzü (Native Win32 C++17 + GDI+ + WinHTTP):**
  - `ghost_detection_cpp/src/main.cpp` — DPI uyumlu ana pencere, gerçek JSON ayrıştırıcı (`nlohmann/json`), WebSocket (`/ws/alerts`) anlık uyarı alımı, MJPEG (`/video_feed`) canlı akış (bağlantı koparsa `/snapshot.jpg` yedek), çift FPS göstergesi (önizleme FPS + analiz FPS/ms), otomatik kamera durum şeridi (`Bagli`/`Gelmiyor`, `Tekrar dene`, tek kutu `Adres yapistir`), **Raf Ciz** / **Kasa Ciz** çokgen araçları, 3 kademeli ayarlar, Hakkında penceresi ve düzgün `/shutdown` kapatma.
  - `ghost_detection_cpp/src/http_client.cpp` — WinHTTP REST + WebSocket + MJPEG istemcisi ve Windows DPAPI token okuyucu.
  - `ghost_detection_cpp/src/alert_sound.c` — Çok iş parçacıklı uyarı sesi.
- **Yerel Yapay Zekâ Motoru (`ai_engine/`, yalnızca `127.0.0.1:8765`):**
  - `ai_engine/server.py` — FastAPI + WebSocket + MJPEG yerel sunucu. Açılışta DirectShow `0..7` kameraları paralel tarar; `/health` hariç tüm uçlar DPAPI ile korunan 32 baytlık `X-Ghost-Token` ister; tarayıcı wildcard CORS kapalıdır.
  - `ai_engine/fast_backend.py` — Sevkiyat sürümünde `ultralytics` import etmeden doğrudan **OpenVINO CPU (`LATENCY`, tek stream, `çekirdek - 1` iş parçacığı)** çıkarımı yapar (`ultralytics` yalnızca `GHOST_DEV_ULTRALYTICS=1` geliştirme modunda aktiftir).
  - `ai_engine/body_intake_rule.py` — Yarı otomatik dışarı→içeri beden/cep/çanta alım kuralı (bedenden rafa sessiz, çizili kasaya bırakma sessiz, 20 sn takip başına bekleme süresi).
  - `ai_engine/camera_discovery.py` — Paralel DirectShow `0..7` otomatik kamera bulma (kamera başına en fazla 1,5 sn) ve kesintisiz 3 sn tek adres önizleme (`Adres yapistir`).
  - `ai_engine/detector.py` — Canlıda tek ağ (`imgsz=320`, `process_every_n=2`), yalnızca aday anında bir kez 160 px el kırpıntısı kontrolü, çok kamerada sırayla (round-robin) tek ağ çıkarımı, tek kamera okuyucu iş parçacığı (`LegacyCameraAdapter`), duvarı reyon/duranı kasa sayan eski `StoreScene` devre dışı, **30 saniyelik (15 sn önce + 15 sn sonra, 8 FPS)** RAM halka tamponu + en fazla 2 eşzamanlı MP4 yazıcı kuyruğu ve isteğe bağlı Telegram bildirimi (yalnızca gövde fotoğrafı, yüz fotoğrafı gönderilmez).
  - `ai_engine/app_storage.py` — `%ProgramData%\Ghost Detection\` depolama, Windows DPAPI (`CryptProtectData`) şifreleme, kısmi `/config` birleştirme ve dönen günlük (`5 MB × 3`).
  - `ai_engine/ghost_native_core.dll` — C++17 AVX2 IoU, takip eşleştirme, NMS, One-Euro poz filtresi ve zamansal oylama çekirdeği.
- **Gömülü Çalışma Zamanı (`runtime/`):**
  - Windows için gömülü CPython 3.12 (`python-3.12.10-embed-amd64`), sistem PATH'inde Python aramadan doğrudan `GhostDetection.exe` yanından başlar.

## Ölçülmüş Gerçek Performans (Canlı Karar Yolu)

Aşağıdaki değerler proje test kayıtlarında ölçülen gerçek canlı karar yolu sonuçlarıdır (sıfır şişirme):

| Test Kümesi | Yakalama (Recall) | Yanlış Alarm (FPR) | Kesinlik (Precision) |
|---|---:|---:|---:|
| Kısa 182 klip | %89,1 | %18,9 | — |
| DCSASS 889 klip | %35,5 | %8,4 | %46,6 |
| DCSASS 889 (sıkı zamansal eşik) | %5,3 | %0,3 | — |
| Görülmemiş 256 klip | %34,7 | %4,4 | — |
| SD2 uzun 276 klip | %1,8 | %0,0 | — |
| 200 klip ham (`paket_5000` içindeki ölçülen kayıt) | %76,0 | %27,0 | — |

> **Önemli notlar:**
> - Ayrı olarak raporlanan `student` / çevrimdışı `core3` OOF (%94,5) canlı alarm yolu değildir.
> - %82–%84 genel "doğruluk" oranları çoğunlukla sessiz/normal kliplerin doğru geçilmesinden kaynaklanır; saha değerlendirmesi yalnızca **yakalama**, **kesinlik** ve **yanlış alarm** üzerinden yapılmalıdır.
> - **Bilinen sınır:** Uzun süreli geniş açı CCTV kayıtlarında (SD2 uzun) canlı yakalama oranı düşüktür (%1,8); sistem tek başına değil, güvenlik personeline karar destek aracı olarak kullanılmalıdır.

## Veri Yolları, KVKK ve Kanıt Saklama

Kurulum klasörüne (`Program Files`) hiçbir çalışma verisi yazılmaz. Tüm kalıcı veriler:

- `%ProgramData%\Ghost Detection\config\settings.json` — Kalıcı ayarlar (RTSP şifreleri ve Telegram tokenı DPAPI ile şifreli).
- `%ProgramData%\Ghost Detection\config\api_token.dpapi` — Yerel API oturum anahtarı (32 bayt rastgele, DPAPI şifreli).
- `%ProgramData%\Ghost Detection\logs\engine.log` — Dönen günlük (`5 MB × 3` dosya, şifre/token maskeli).
- `%ProgramData%\Ghost Detection\alerts\` — Gövde JPEG, **30 sn (15+15 sn, 8 FPS) MP4** kanıt videosu, `alerts.db` (geri bildirimler Windows kullanıcı adı ve UTC zamanı ile kaydedilir) ve `feedback\` arşivi.
- **Yüz yakın çekim kaydı (`save_face_crops`)** KVKK gereği varsayılan olarak **KAPALIDIR**.
- **Saklama süresi:** 14 gün veya toplam 2 GB sınırını aşan ham kanıt medyası otomatik silinir; `feedback\` arşivine dokunulmaz.

## Kurulum, Kaldırma ve Veri Silme

1. **Kurulum:** `dist\GhostDetection_Setup.exe` (veya proje kökündeki `GhostDetection_Setup.exe`) dosyasını çalıştırın. Ayrıntılar için [KURULUM.txt](KURULUM.txt) dosyasına bakın.
2. **Kaldırma:** Windows *Uygulamalar ve Özellikler* ekranından **Ghost Detection Pro** uygulamasını kaldırın. Kaldırma işlemi `%ProgramData%\Ghost Detection\alerts\` kanıtlarınızı silmez.
3. **Veri Silme (KVKK):** Kaldırma sonrası tüm ayar, log ve kanıtları kalıcı silmek için `C:\ProgramData\Ghost Detection` klasörünü silin.

## Geliştirici Derleme ve Test Komutları

Aşağıdaki tüm komutlar bu depoda doğrudan mevcuttur:

```powershell
# 1) C++17 AVX2 çekirdek DLL derleme
cd "ai_engine\native_core"
.\build_native.bat

# 2) Win32 C++ masaüstü uygulaması derleme
cd "..\..\ghost_detection_cpp"
.\build.bat

# 3) Birim testleri (mevcut + v2.1.0 güvenlik/hız/kural testleri)
cd "..\ai_engine"
.\.venv\Scripts\python.exe test_accuracy_pipeline.py
.\.venv\Scripts\python.exe test_v2_architecture.py
.\.venv\Scripts\python.exe test_v21_product.py
.\.venv\Scripts\python.exe test_v21_fast_rule.py

# 4) Kurulum paketi derleme (Inno Setup 6)
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" "..\installer\GhostDetection.iss"

# 5) Opsiyonel Authenticode imzalama (gerçek sertifika gerekir)
..\scripts\sign.ps1 -Target "..\dist\GhostDetection_Setup.exe" -Thumbprint "<SERTIFIKA_THUMBPRINT>"
```

Üçüncü parti lisanslar ve `ultralytics` AGPL-3.0 uyarısı için [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) ve [LICENSE.txt](LICENSE.txt) dosyalarını inceleyin.
