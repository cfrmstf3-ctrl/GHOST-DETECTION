# Ghost Detection Pro — Sorun Giderme Rehberi

Kurulum adımları için `KURULUM.txt`, tespitin nasıl çalıştığı için `README.md` dosyasına bakın. Bu belge, kurulumdan sonra bir şey ters gittiğinde **nereye bakılacağını** anlatır.

## 1. İlk bakılacak yerler

| Ne | Nerede |
| --- | --- |
| Servis ve kamera sağlığı (kare yaşı, FPS, kopma sayısı, disk, model durumu) | Yönetici Paneli → *Servis ve Kamera Sağlığı* (`/api/health/detailed`) |
| 6 adımlı bağlantı tanılama | Yönetici Paneli → *Bağlantı Tanılama* (`/api/diagnostics`) |
| Motor günlüğü (şifreler otomatik maskelenir, 5 MB × 3 dönen dosya) | `%ProgramData%\Ghost Detection\logs\engine.log` |
| Ayarlar, raf/kasa bölgeleri | `%ProgramData%\Ghost Detection\config\` |
| Kanıt klipleri, `alerts.db`, vakalar | `%ProgramData%\Ghost Detection\alerts\` |
| Kullanıcı/rol işlem kaydı | `rbac_audit.db` (Yönetici Paneli → *İşlem Kaydı*, `/api/admin/audit`) |

Veri klasörü `GHOST_DATA_DIR` ortam değişkeniyle değiştirilebilir.

## 2. Panel açılmıyor

1. Hizmet çalışıyor mu? Yönetici komut isteminde:
   ```
   sc query GhostDetectionService
   ```
   `STOPPED` ise `sc start GhostDetectionService`. Hizmet çökerse 5 sn içinde kendini yeniden başlatır; sürekli çöküyorsa `engine.log` dosyasının son satırlarına bakın.
2. Aynı PC'den `http://localhost:8080` açılıyor mu? Açılıyor ama başka PC'den açılmıyorsa sorun ağdadır (madde 3).
3. Port başka bir programla çakışıyorsa: `GHOST_PORT` ortam değişkeniyle portu değiştirin, güvenlik duvarı kuralını da aynı porta güncelleyin.

## 3. Telefon bağlanmıyor

- **Aynı Wi-Fi:** Kurulum, güvenlik duvarında 8080'i yalnızca yerel ağa açar. Misafir Wi-Fi'leri cihazlar arası trafiği çoğu zaman engeller; personel telefonları mağaza PC'siyle aynı ağda olmalı.
- **4G/5G (uzaktan):** QR koddaki ikinci adres Cloudflare tünelidir. PC yeniden başlarsa tünel adresi değişir; uygulama yeni adresi Firestore üzerinden kendisi bulur. Bulamıyorsa Yönetici Paneli'nden QR kodu yeniden okutun ya da *Uzaktan Bağlantı Linki Yapıştır* ile yeni linki girin.
- **Bildirim gelmiyor ama uygulama açılınca uyarılar görünüyor:** Telefonun pil tasarrufu uygulamayı arka planda öldürüyordur. Android ayarlarında Ghost Detection için pil kısıtlamasını kaldırın.

## 4. Kamera görüntüsü gelmiyor / kopuyor

- *Servis ve Kamera Sağlığı* ekranında **son kare yaşı** birkaç saniyeyi geçiyorsa görüntü akmıyordur.
- RTSP adresini VLC ile aynı PC'den açmayı deneyin. VLC de açamıyorsa sorun kamera/NVR veya kullanıcı adı/şifrededir.
- NVR'lerde ana akış (main stream) yerine alt akış (sub stream) kullanmak CPU yükünü ve kopmaları azaltır.
- **Kopma sayısı** sürekli artıyorsa kablo/switch, NVR'nin eşzamanlı akış sınırı veya Wi-Fi kamera sinyali kontrol edilmeli.

## 5. Çok fazla yanlış alarm

Ölçülen gerçek değerler `VERIFICATION_REPORT.md` içindedir; raf çizimi ve kalibrasyon olmadan normal kliplerde de alarm çıkması beklenen bir durumdur. Sırasıyla:

1. **Raf & Kasa Bölgelerini çizin.** Kamerada görünen her raf grubunu ayrı ayrı "Raf Çiz" ile ekleyin (her kayıt yeni bir raf alanı ekler; baştan çizmek için "Temizle"). Kasa bölgesine bırakılan ürün için uyarı verilmez.
2. **Personel geri bildirimi verin.** Her uyarıda *Doğrulandı / Yanlış Alarm* işaretlenmesi kalibrasyon önerilerinin kaynağıdır. Yönetici Paneli → *Rapor & Kalibrasyon* ekranında öneri tek tıkla uygulanır, istenirse geri alınır.
3. **Hassasiyeti düşürün.** "Düşük" (`0.50`) bazı yanlış alarmları keser ama bazı gerçek olayları da kaçırır.
4. Kamera açısını kontrol edin: kişinin elleri ve rafın önü görünmeli; kişi görüntüde çok küçükse el noktaları güvenilmez.

## 6. Gerçek olay kaçırıldı

- *Olay İnceleme Zaman Çizelgesi*'nde o ana yakın aday var mı bakın. Aday var ama onaylanmamışsa alarm kapısı (`models/alarm_gate.json`) elemiştir; hassasiyeti "Yüksek" yapmak kapının eşiğini düşürür.
- Hiç aday yoksa kişi kameraya sırtı dönük olabilir ya da görüntüde çok küçük kalıyordur. Bunlar bilinen sınırlardır (`README.md` → *Tespit Nasıl Çalışır*).
- Kaçırılan olayı *Rapor & Kalibrasyon* ekranındaki *Kaçırılan Olay Kaydet* ile kaydedin (`/api/missed-events`); performans raporunda ve kalibrasyonda kullanılır.

## 7. Yavaşlık / yüksek CPU

- *Servis ve Kamera Sağlığı* ekranında **Analiz FPS** 8'in altına düşüyorsa PC yetişemiyordur.
- Performans profilini *Dengeli*'ye alın (Pro profil 512 px ağ çalıştırır).
- Kamera sayısını azaltın veya kameraları alt akışa (sub stream) alın.
- Çıkarım iş parçacığı sayısı `GHOST_INFER_THREADS` ile sınırlanabilir (aynı PC'de başka ağır yazılım çalışıyorsa).
- Kalabalık taraması çözünürlüğü `GHOST_CROWD_SCAN_PX` ile düşürülebilir.

## 8. "Model yükleme hatası" / "Aday 2. ağ yüklenemedi"

`engine.log` içinde bu satırlar görünüyorsa kurulum klasöründe model dosyaları eksiktir. `{app}\ai_engine\` altında şunlar olmalı:

- `yolo26n-pose_openvino_model\` (canlı poz ağı)
- `yolo26n.onnx` (aday 2. ağ ve kalabalık taraması)
- `shoplifting_model_openvino_model\`, `temporal_action_model_int8.onnx`, `multimodal_ensemble.joblib`, `models\alarm_gate.json`

Eksikse `GhostDetection_Setup.exe` dosyasını aynı klasöre yeniden çalıştırın; ayarlar ve kanıtlar `%ProgramData%` altında olduğu için korunur. Geliştirici tarafında modellerin nasıl üretildiği `docs/MODEL_GUNCELLEME.md` dosyasındadır.

## 9. Destek için ne gönderilmeli

Yönetici Paneli → *Bağlantı Tanılama* çıktısı ve `engine.log`. Günlükte şifreler maskelenir. **Kanıt videolarını ve yüz görüntülerini** destek talebine eklemeyin (KVKK).

## Gelişmiş: ortam değişkenleri

| Değişken | Etki |
| --- | --- |
| `GHOST_PORT` | Panel portu (varsayılan `8080`) |
| `GHOST_BIND_HOST` | Dinlenen adres (varsayılan `0.0.0.0`) |
| `GHOST_DATA_DIR` | Veri klasörü (varsayılan `%ProgramData%\Ghost Detection`) |
| `GHOST_ALARM_GATE=0` | Öğrenen alarm kapısını kapatır, eski tek aşamalı karara döner |
| `GHOST_INFER_THREADS` | Çıkarım iş parçacığı sayısı |
| `GHOST_CROWD_SCAN_PX` | Kalabalık taraması giriş boyutu (`0` kapatır) |
| `GHOST_DISABLE_INT8=1` | INT8 model varyantlarını kullanmaz |
