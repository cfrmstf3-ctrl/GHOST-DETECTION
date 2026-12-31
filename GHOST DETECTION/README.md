# Ghost Detection Pro v2.5.0

Tek mağaza bilgisayarında (eski SSE2 işlemcili PC'ler dahil) sistem Python kurulumu gerektirmeden 7/24 çalışan, **videoyu mağazadaki bilgisayarda işleyen** (mağaza izin verirse ikinci kontrol için şüpheli ana ait, başı kapatılmış birkaç küçük resim şifreli olarak Gemini'ye gider) yarı otomatik mağaza güvenlik uyarısı, olay inceleme, interaktif **Telegram Komuta Merkezi** ve çoklu mağaza yönetim sistemi.

> **Yarı otomatik güvenlik ilkesi:** Ghost Detection Pro yüz tanıma yapmaz ve kimseyi suçlu ilan etmez. Şüpheli gizleme hareketi algılandığında mağaza ekibine 10 saniyelik bir videoyla *"Ürün gizlenmiş olabilir. Videoyu izleyin."* uyarısı iletir; değerlendirme, ödeme kontrolü ve hukuki kararlar yalnızca mağaza işletmecisine ve görevli personeline aittir.

---

## Neler Yeni? (v2.5.0)

1. **Daha az hırsızlık kaçar.** 28 Aralık'taki hızlandırmada seyrekleşen hırsızlık modeli yine her anda bakar. Her kamera, saniyede kaç kare verirse versin ve kaç kamera olursa olsun, bilgisayar yetiştikçe saniyede 5 kez incelenir (iki ve daha çok kamerada en çok 3,3'tü). El üç saniye cepte ya da çantada kalıyor ve iki model hırsızlık diyorsa not düşer. Kasa bölgesi çizili kamerada kasada bekleyen biri varken analizin durması, birden çok kamerada düşen kişinin fark edilmemesi, iki kameralı mağazada uzaktaki kişilere yakından bakışın hep aynı kameraya düşmesi, bir kameradaki uyarının öbür kameranın canlı görüntüsünde başka birini işaretlemesi, aynı adı taşıyan iki kameranın karışması ve kamera ayarı değişince video ile Telegram mesajının kesilmesi düzeltildi.
2. **Sarı notlar telefona da gelir:** sesi olmayan mesaj olarak, yalnız yetkili kişiye. Ayarlar'dan kapatılabilir.
3. **İkinci kontrol (Gemini):** aynı olay tekrar tekrar sorulmaz, yeni soru ancak daha güçlü bir belirtide gider. Cevap gelmezse güçlü olay silinmez, sarı not olarak kalır. Gönderilen küçük resimlerde kişilerin başı tamamen kapatılır. Resimler yalnız şifreli gider; merkez sunucu kendini kanıtlayamazsa hiç gönderilmez (`hub_link.py`, `central_hub/hub_tls.py`).
4. **Kamera denemesi:** Sistem durumu sayfasında her kameranın önünde 10 saklama denenir; az yakalayan kameranın yeri değiştirilir.
5. **Tespit sınavı (`scripts/theft_exam.py`):** etiketli videolarda önceki sürümün yakaladığı bir hırsızlığı kaçıran sürümün kurulum dosyası hazırlanmaz. Aynı video her seferinde aynı sonucu verir.
6. **KVKK ve gizlilik:**
   - İkinci kontrol, satıcının sunucusunda kopya ve reklam ağı yalnız mağaza izin verirse çalışır. Telegram'a video yerine yalnız yazı gönderilebilir.
   - Kayıtlarda herkesin başı kapatılır; kapatılamazsa video hiç yazılmaz. Yakın çekim yüz resmi artık alınmaz. "Gizlilik maskesi" çizilen yer canlı görüntüde, kayıtlarda ve gönderilen resimlerde siyahtır.
   - Onaylanmayan uyarıların görüntüsü 2 gün, "Doğru" denenlerinki 180 gün sonra silinir (ayarlanır). Olay sayfasından tek tek silinebilir ya da "Kanıtı sakla" ile tutulabilir. Program kaldırılırken kayıtların da silinip silinmeyeceği sorulur.
   - Panel artık kendiliğinden internete açılmaz (eski sürümler Cloudflare tüneliyle açıyordu); mağazanın dışında uyarılar Telegram'dan gelir.
   - Panel ve kasa ekranı şifre sorabilir; kimin hangi videoya baktığı kaydedilir. Veri klasörünü yalnız Windows yöneticileri açabilir, şifre ve anahtarlar DPAPI ile, yedekler kullanıcının şifresiyle (AES-256-GCM) şifrelenir.
   - Hazır belgeler `docs/` klasöründedir: `KVKK_KONTROL_LISTESI.html` başlangıç sayfasıdır; kamera levhası, müşteri ve çalışan aydınlatma metni, personel rehberi ve satıcı ile veri işleme sözleşmesi taslağı oradan açılır.
7. **İptal edilen lisans kapanır:** parası iade edilen lisansı satıcı merkez sunucunun panelinden ya da sitedeki listeden iptal eder. Program önce haber verir, bir gün sonra analizi durdurur. Lisansın süresi dolduğunda da artık Telegram'a mesaj gelir.
8. **Yeni bilgisayarda da açılır:** programın gerek duyduğu Microsoft Visual C++ bileşeni kurulumla gelir ve yalnız eksik ya da eski olduğu bilgisayara kurulur. Önceki kurulum dosyaları bunu getirmiyordu; bileşenin olmadığı bir Windows'ta program açılmazdı.

## Önceki Sürüm (v2.3.0)

1. **İnteraktif Telegram Komuta Merkezi & KVKK Yüz Maskeleme (0 TL, Port Açmadan):**
   - Mağaza ekibi ek APK kurmadan doğrudan **Telegram** üzerinden olayın kısa, yeşil odaklı videosunu alır.
   - Her uyarının altında 3 canlı buton bulunur: **👁️ Ben İlgileniyorum**, **🚨 Hırsızlık Doğrulandı** (kanıtı kilitler) ve **❌ Yanlış Alarm** (yerel AI kalibrasyonunu günceller).
   - Grup komutları: `/durum`, `/ozet`, `/sustur 30`, `/ac`.
   - **KVKK Yüz Bulanıklaştırma (`kvkk_blur_faces`):** Baş noktaları ve yüz bulucu ile bütün kayıtlarda herkesin başı kapatılır (2.5.0'a kadar yalnız Telegram'a giden videoda).
   - **60 FPS Motor + Milimetrik Çift El Zoom + Kamera Sabotaj & Gece Görüşü Koruması** + tek tıkla SHA-256 özetli **olay dosyası** (ZIP, `OLAY_TUTANAGI.html`): mağazanın kendi iç kaydıdır, resmî belge değildir.
2. **Yönetici Paneli, Canlı Video Hırsızlık Test Laboratuvarı ve Müşteri Lisans Üretici:**
   - **Rol Tabanlı Yetkilendirme (RBAC) & İşlem Kaydı (Audit Log):** `admin` (Yönetici) ve `staff` (Mağaza Personeli) rolleri; PBKDF2-HMAC-SHA256 parola koruması ve SQLite işlem günlüğü (`rbac_audit.db`).
   - **Canlı Video Hırsızlık Test Laboratuvarı:** Yönetici panelinden herhangi bir `.mp4/.avi/.mov` hırsızlık videosu yükleyip yapay zekânın kare kare tespitini MJPEG canlı yayın + sinyal zaman çizelgesiyle gözünüzün önünde izleyebilirsiniz.
   - **Müşteri Lisans Anahtarı Üretici (`license_manager.py`):** Müşterilerinize tek tıkla kriptografik (Ed25519) imzalı, çevrimdışı doğrulanabilen (`GP-PRO-YYYYMMDD-08C-ID-SIG`) lisans anahtarı ve hazır WhatsApp kurulum mesajı üretin, takip edin veya iptal edin.
3. **Modern, Kolay ve Erişilebilir Arayüz (`ai_engine/web_ui/`):**
   - 3 adımlı kolay kurulum sihirbazı (`/setup`), **A+ Büyük Yazı Modu**, klavye kısayolları (`Alt+1..6`), odak çerçeveleri ve **6 Adımlı Bağlantı Tanılama Ekranı**.
   - **Servis ve Kamera Sağlığı Ekranı:** Kamera bağlı/kopuk durumu, son kare yaşı, FPS, kopma sayısı, boş disk alanı ve model durumu.
   - **Olay İnceleme Zaman Çizelgesi:** Her uyarının hangi sinyallerle (görsel model, zamansal video, iskelet, karar motoru) oluştuğunu kanıt videosu ve personel kararıyla aynı ekranda gösterir.
   - **Mağaza & Kamera Performans Raporu + Önerili/Geri Alınabilir Kalibrasyon:** Yanlış alarm, kaçırılan olay, kesinti ve ortalama gecikme raporu; personel geri bildiriminden sonra eşik değişikliği önce **öneri** olarak sunulur, tek tıkla uygulanır ve istenirse **geri alınır**.
   - **Yedekleme & Yeni PC'de Doğrulanmış Geri Yükleme + Sürüm/Model Güncelleme ve Geri Alma (Rollback) + Çoklu Mağaza Filo Yönetimi (video taşımadan).**
4. **Modüler Mimari & Tek Kaynak Sürüm (`VERSION`):**
   - `detector.py` içinden `camera_adapter.py`, `detector_models.py`, `evidence_pipeline.py` ayrıştırıldı.
   - `server.py` 1.329 satırdan ~315 satıra indirilerek `server_state.py` ve `ai_engine/routers/` (`health_router.py`, `setup_router.py`, `incidents_router.py`, `admin_router.py`) altına bölündü.
   - Sürüm numarası tek kaynaktan (`VERSION` → `ai_engine/version.py`) okunur ve otomatik testle tüm bileşenlerde doğrulandığı kanıtlanır.
5. **Kendi eşyasına ve boş ele uyarı yok (`hand_state.py`):** Program iki elin ne tuttuğunu izler. Kendi cebinden ya da çantasından çıkardığı eşyayı aynı yere geri koyduğunu gördüğü kişi için uyarı vermez; ellerini boş gördüğü kişi için de yalnız hareketine bakarak uyarı vermez. Raftan ya da masadan alınıp cebe veya çantaya giren eşya eskisi gibi haber verilir. Şüphede uyarı verilir.

---

## Güvenlik Modeli

- **Varsayılan şifre yoktur.** İlk açılışta `admin` ve `personel` için rastgele şifre üretilir; yalnızca mağaza bilgisayarının kendi ekranında (Yönetim sayfası) gösterilir; yönetici şifresi kurulum sihirbazının 2. adımında belirlenir. İlk girişte şifre değiştirmek zorunludur (en az 10 karakter). Unutulan şifre: `docs/SORUN_GIDERME.md`, bölüm 2.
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

Lisans müşteri bilgisayarında saatlik denetlenir: süre dolunca analiz durur ve panelde uyarı çıkar; kamera sayısı lisanstaki sınırla kesilir. Program ayrıca günde bir kez satıcıya sorar: parası iade edilip iptal edilen lisansta önce haber verir, bir gün sonra analizi durdurur ([nasıl iptal edilir](docs/ODEME_KURULUM.md), 5. bölüm). İnternet yoksa hiçbir şey değişmez. 14 günlük deneme bir bilgisayarda yalnızca bir kez başlatılabilir.

## Kurulum Akışı

`GhostDetection_Setup.exe` kurulduktan sonra servis açılır, USB kameraları ve şifresiz ağ kameralarını arka planda kendisi bağlar, ardından kurulum ekranı altı adımda ilerler:

1. **Mağaza ve lisans** — mağaza adı, mağaza türü, lisans anahtarı veya 14 günlük deneme.
2. **Yönetici şifresi** — yönetici (ve isteğe bağlı personel) şifresi burada belirlenir; panelin açılırken şifre sorup sormayacağı da.
3. **Kameralar** — USB, IP kamera ve NVR/DVR kanalları otomatik taranır; kamera kullanıcı adı/şifresi bir kez girilince tüm kayıt cihazı kanalları (Hikvision, Dahua, Uniview, XMeye ve genel RTSP) bulunur. Analiz için düşük çözünürlüklü alt akış tercih edilir. Şifre tahmini yapılmaz; yalnızca girilen bilgiler denenir.
4. **Bölgeler (İsteğe Bağlı)** — raf çizmek zorunlu değildir; çizmeden devam edilirse tüm kamera otomatik izlenir. İsteğe bağlı olarak kasiyer/yasak alan, özel odak rafı, kasa ve çıkış bölgeleri ile gizlilik maskesi (sokak, PIN tuşları) çizilebilir.
5. **Gizlilik (KVKK)** — hazır belgeler ve internetteki ikinci kontrol için "Evet" ya da "Hayır"; cevap verilmeden kurulum bitmez.
6. **Telegram (isteğe bağlı)** — Bot Token girilir, **"Chat ID'yi Otomatik Bul"** ile bağlanır.

Kurulumdan sonra **Sistem durumu → Kamera denemesi** (`camera_trial.py`): her kameranın önünde 10 kez bir ürün saklanır, program kaç tanesi için uyarı verdiğini sayar. 9'dan az gören kameranın yeri değişir. Mağaza bilgisayarı için 16 GB bellek önerilir.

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
- **Tutanak & PDF Raporlar:** Olaylar ekranından tek tıkla **SHA-256 özetli olay tutanağı (PDF)** (`GET /api/cases/{case_id}/report`; mağazanın kendi iç kaydı) ve Raporlar ekranından **Günlük Yönetici Raporu (PDF)** (`GET /api/reports/daily/print`) alınabilir.
- **Kanıt Klibi:** Varsayılan **10 sn** (`clip_pre_seconds=5` + `clip_post_seconds=5`, `8 FPS`) RAM halka tamponundan yazılır.
- **KVKK ve Veri Yolu:** Tüm ayarlar, veritabanları, günlükler ve kanıtlar kurulum klasörü dışında `%ProgramData%\Ghost Detection\` altında tutulur ve yalnız Windows yöneticilerine açıktır. Yakın çekim yüz resmi alınmaz.

---

## Kalite, Test ve Derleme Komutları

### 1. Tüm Otomatik Testler ve Windows Kabul Kontrolü
```powershell
cd "GHOST DETECTION"
.\scripts\run_quality_checks.ps1
```
Bu komut `compileall` + (varsa) `ruff` + Python test paketlerini (`ai_engine/test_*.py`) + temiz Windows dağıtım kabul testini (`scripts/windows_acceptance_check.py`) çalıştırır.

### 2. Windows Kurulum Paketi (`dist\GhostDetection_Setup.exe`)
```powershell
cd "GHOST DETECTION"
.\scripts\build_release.ps1
# C++ bileşenlerini yeniden derleyip imzalamak için:
.\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "<SERTIFIKA_THUMBPRINT>"
```
Paketten önce **tespit sınavı** (`scripts/theft_exam.py`) yapılır: program etiketli kısa videoları izler ve önceki sürümün yakaladığı bir hırsızlığı kaçırırsa paket hazırlanmaz. Videolarda gerçek insanlar olduğu için depoda değil, deponun yanındaki `TESPIT-SINAVI` klasöründedir; klasör yoksa (CI) sınav atlanır. Bilerek yapılan bir değişikliğin sonucu `theft_exam.py --accept` ile kabul edilir.

### 3. Windows Kod İmzalama (Certum SimplySign / EV-OV / Pilot)
```powershell
cd "GHOST DETECTION"
.\scripts\sign_release.ps1 -Thumbprint "<SERTIFIKA_THUMBPRINT>"
.\scripts\sign_release.ps1 -VerifyOnly
```
Ayrıntılı adımlar için: [CODE_SIGNING_REHBERI.md](CODE_SIGNING_REHBERI.md).
