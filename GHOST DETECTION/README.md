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
   - **Müşteri Lisans Anahtarı (`vendor_tools/license_issuer.py`, yalnızca satıcıda):** Ed25519 imzalı, çevrimdışı doğrulanabilen (`GP2-PRO-YYYYMMDD-08C-ID-İMZA`) lisans anahtarı ve hazır WhatsApp kurulum mesajı üretin, takip edin veya iptal edin.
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

---

## Müşteriye Lisans Anahtarı Nasıl Verilir?

Lisanslar **Ed25519** ile imzalanır. Özel imza anahtarı yalnızca satıcı bilgisayarında (`%USERPROFILE%\.ghost_vendor\license_signing_key.hex`) durur; müşteri kurulumunda yalnızca açık anahtar bulunur. Bu yüzden müşteri, kodu okusa bile lisans üretemez. Lisans üretici müşteri paneline **dahil değildir**.

```powershell
cd "GHOST DETECTION"
python vendor_tools\license_issuer.py issue --customer "Yılmaz Market" --store "Kadıköy" --tier PRO --days 365 --cameras 8 [--hwid GHOST-XXXX-XXXX-XXXX]
python vendor_tools\license_issuer.py list
python vendor_tools\license_issuer.py revoke <LISANS_ID>
```

`issue` komutu `GP2-...` anahtarını ve WhatsApp'a yapıştırılacak kurulum mesajını yazdırır. Müşteri anahtarı kurulum sihirbazına girdiğinde internet olmadan doğrulanır. Özel anahtar dosyasını güvenli bir yere yedekleyin: kaybolursa yeni lisans üretilemez, sızarsa anahtar çifti değiştirilmelidir.

## Geliştirici (Vendor) Ana Yönetici Girişi

Her kuruluma giden, yalnızca sizin bildiğiniz bir yönetici hesabı tanımlayabilirsiniz. Şifre yalnızca **PBKDF2-HMAC-SHA256 hash** olarak `ai_engine/vendor_admin.json` içine yazılır; açık şifre ne kaynak kodda, ne mağazanın veritabanında, ne de mağaza personeline görünen kullanıcı listesinde bulunur. Hesap, mağazanın kendi `admin` kullanıcısına ek olarak çalışır.

```powershell
cd "GHOST DETECTION"
python vendor_tools\set_vendor_admin.py            # kullanıcı adı + şifre (getpass; ekranda görünmez) -> hash yazar
python vendor_tools\set_vendor_admin.py --remove    # vendor girişini paketten kaldır
```

Şifreyi değiştirmek için komutu tekrar çalıştırıp kurulum paketini yeniden derleyin; dağıtılmış bir paket uzaktan değiştirilemez. **Önemli:**
- Kaynakta, sohbette veya e-postada geçmiş bir şifreyi kullanmayın (örn. eski varsayılan `Sm107138uu` kodda herkese açıktır ve araç onu reddeder).
- Bu hesap mağaza CCTV paneline tam erişim verdiğinden, KVKK gereği varlığını sözleşmede/aydınlatma metninde mağaza işletmecisine bildirin. Gizli bir arka kapı olarak kullanmayın.
- `vendor_admin.json` yoksa vendor girişi tamamen kapalıdır (varsayılan).

## İlk Kurulumda Yönetici Şifresi

Varsayılan şifre yoktur. İlk açılışta yönetici şifresi **yalnızca mağaza bilgisayarının kendisinden** (`http://localhost:8080` → Yönetici Paneli) belirlenir; LAN veya Cloudflare tüneli üzerinden belirlenemez. Eski sürümlerin herkese açık varsayılan şifreleri güncellemede otomatik olarak devre dışı bırakılır. Yöneticinin başkası için belirlediği şifreler ilk girişte değiştirilmek zorundadır. Hatalı girişlerde geçici kilit uygulanır.

---

## Tespit Nasıl Çalışır ve Nasıl En İyi Sonuç Alınır?

- **El yörüngesi kuralı:** Raf, dolap veya buzdolabına uzanıp ürün alan el, ürünü çantaya, cebe, montun içine ya da diğer ele verip gizlerse uyarı verilir. El daha önce kendi cebinde ya da çantasında olsa bile, uzanıp mağaza ürünü aldığında **"Kendi eşyası" sayılmaz**.
- **Raf ve dolapları çizin:** "Raf & Kasa Bölgeleri" ekranında raf, dolap ve buzdolaplarını çizdiğinizde oraya uzanan el en hızlı yakalanır. Bir kamerada birden fazla raf varsa (duvar rafı, orta ada, teşhir masası) her birini ayrı ayrı "Raf Çiz" ile ekleyin. Çizilmeyen yerlere uzun uzanmalar da sayılır. Kasa bölgesine bırakılan ürün için uyarı verilmez.
- **İki aşamalı karar (öğrenen alarm kapısı):** Kural, çanta/ürün ve görüntü modelleri geniş tutulur ve her şüpheli anı *aday* olarak işaretler. Aday 1 saniye bekletilir; ardından öğrenen bir model kişinin olaydan önceki 4 ve sonraki 1 saniyelik hareketine (uzanma, elin gövdeye/çantaya dönüşü, ürünün rafa geri bırakılması vb.) bakarak uyarıyı onaylar ya da eler. Model `ai_engine/models/alarm_gate.json` dosyasındadır; dosya yoksa (veya `GHOST_ALARM_GATE=0`) eski tek aşamalı davranış kullanılır.
- **Hassasiyet:** Düşük / Orta / Yüksek ayarı, alarm kapısının onay eşiğini seçer. "Yüksek" daha fazla olayı yakalar; karşılığında daha fazla uyarı gelebilir.
- **Uzaktaki kişiler:** Dengeli profil ağı `448px`, Pro profil `512px` çalıştırır. Görüntüde küçük kalan kişiler ayrıca yakınlaştırılmış kırpıntıda yeniden analiz edilir (Dengeli: kare başına en fazla 2 kişi, Pro: 3).
- **Kamera açısı:** Kişinin elleri ve rafın önü görünmelidir. Kişi görüntüde çok küçük kalıyorsa (uzak, düşük çözünürlüklü kamera) el hareketi güvenilir izlenemez. Sırtı kameraya dönük gizleme hâlâ en zor durumdur.

Ölçüm ayrıntıları ve test kapsam matrisi geliştirici belgesi **VERIFICATION_REPORT.md** dosyasındadır. Kurulum sonrası sorunlar için **docs/SORUN_GIDERME.md**, model dosyalarını yeniden üretmek için **docs/MODEL_GUNCELLEME.md**.

- **Ölçülen CPU Hızı (`320px` OpenVINO):** Önizleme **41,3 FPS**, Analiz **20,7 FPS**, tek ağ gecikmesi **18,9 ms**.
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

### 3. Android Personel Uygulaması (`GhostDetection_Mobile.apk`)
```powershell
cd "GHOST DETECTION\ghost_mobile_app"
flutter pub get
flutter build apk --release
# Çıktı: build\app\outputs\flutter-apk\app-release.apk
```
