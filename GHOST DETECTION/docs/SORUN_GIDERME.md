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

Bu klasörü yalnız Windows yöneticileri açabilir (içinde kamera kayıtları ve şifreler vardır): Dosya Gezgini "izniniz yok" derse *Devam*'a basın ya da programı yönetici olarak açın. Günlük dosyası herkese açıktır, içinde görüntü ve şifre yoktur. Veri klasörü `GHOST_DATA_DIR` ortam değişkeniyle değiştirilebilir.

## 2. Panel açılmıyor

Program panelden kapatılmış olabilir (*Ayarlar → Hesap ve program → Programı kapat*). Masaüstündeki *Ghost Detection Pro* simgesi programı yeniden başlatır ve paneli açar. Kapalıyken izleme yapılmaz; bilgisayar yeniden açıldığında program da kendiliğinden başlar. Program yalnız kurulu olduğu bilgisayarın kendisinden kapatılabilir, telefondan ya da başka bir bilgisayardan kapatılamaz.

1. Hizmet çalışıyor mu? Yönetici komut isteminde:
   ```
   sc query GhostDetectionService
   ```
   `STOPPED` ise `sc start GhostDetectionService`. Hizmet çökerse 5 sn içinde kendini yeniden başlatır; sürekli çöküyorsa `engine.log` dosyasının son satırlarına bakın.
2. Aynı PC'den `http://localhost:8080` açılıyor mu? Açılıyor ama başka PC'den açılmıyorsa sorun ağdadır (madde 3).
3. Port başka bir programla çakışıyorsa: `GHOST_PORT` ortam değişkeniyle portu değiştirin, güvenlik duvarı kuralını da aynı porta güncelleyin.

**Panel şifre soruyor:** *Ayarlar → Gizlilik → Panel açılırken şifre sor* açıktır. Yönetici her sayfaya, personel hesabı yalnız kasa ekranına girer.

**Yönetici şifresi unutuldu:** Windows yöneticisi olarak açılan PowerShell'de:

```powershell
New-Item "C:\ProgramData\Ghost Detection\config\sifre_sifirla.txt"
Restart-Service GhostDetectionService
```

Sonra programı açın: *Yönetim* sayfası yeni, geçici bir yönetici şifresi gösterir. Onunla girip kendi şifrenizi belirleyin. Kayıtlar ve ayarlar silinmez; sıfırlama işlem kaydına yazılır.

## 3. Telefona uyarı gelmiyor

- Uyarılar telefona **Telegram** ile gelir. Telefonun internete bağlı olması yeter, mağazanın Wi-Fi ağında olması gerekmez.
- *Ayarlar → Telegram → Kaydet ve dene* düğmesine basın. Deneme mesajı gelmiyorsa bot anahtarı veya Chat ID yanlıştır ya da bota hiç yazılmamıştır: Telegram'da botu açın, **Başlat**'a basın ve yeniden deneyin.
- Deneme mesajı geliyor ama uyarı gelmiyorsa bildirimler susturulmuş olabilir: bota `/ac` yazın.
- 🟡 işaretli mesajlar bilerek sessiz gelir, yalnız 🚨 kesin alarmlar çalar. 🚨 de sessizse telefonun Telegram bildirim ayarına ve pil tasarrufuna bakın.
- **Panel mağazanın dışından açılmaz.** 2.5.0'dan önceki sürümler paneli kendiliğinden Cloudflare üzerinden internete açıyordu; güncelleme bunu kapatır. Yalnız kendi Cloudflare tünelinin anahtarını girmiş mağazada açık kalır.

## 4. Kamera görüntüsü gelmiyor / kopuyor

- **USB kameranın ışığı yanmıyor, görüntü hiç gelmiyor:** kamera sürücüsü yanıt vermiyordur. Program bunu kendisi fark eder ve kamerayı yeniden açar; kamera daha önce çalışıp sonra takıldıysa kendini de yeniden başlatır. Bir dakika içinde düzelmezse kamerayı kullanan başka program var mı bakın (Zoom, Teams, OBS, tarayıcıdaki görüntülü görüşme), kamerayı çıkarıp takın.
- *Servis ve Kamera Sağlığı* ekranında **son kare yaşı** birkaç saniyeyi geçiyorsa görüntü akmıyordur.
- RTSP adresini VLC ile aynı PC'den açmayı deneyin. VLC de açamıyorsa sorun kamera/NVR veya kullanıcı adı/şifrededir.
- NVR'lerde ana akış (main stream) yerine alt akış (sub stream) kullanmak CPU yükünü ve kopmaları azaltır.
- **Kopma sayısı** sürekli artıyorsa kablo/switch, NVR'nin eşzamanlı akış sınırı veya Wi-Fi kamera sinyali kontrol edilmeli.

## 5. Çok fazla yanlış alarm

Ölçülen gerçek değerler `VERIFICATION_REPORT.md` içindedir; raf çizimi ve kalibrasyon olmadan normal kliplerde de alarm çıkması beklenen bir durumdur. Sırasıyla:

1. **Raf & Kasa Bölgelerini çizin.** Kamerada görünen her raf grubunu *Canlı izleme → Görüntü ve bölge ayarları → Bölge çiz* ile ayrı ayrı ekleyin (her kayıt yeni bir alan ekler; aynı yerdeki "Sil" çizimi kaldırır). Kasa bölgesine bırakılan ürün için uyarı verilmez.
2. **Personel geri bildirimi verin.** Her "Doğru / Yanlış" kararı aynı kamerada hemen geçerli olur: "Yanlış" denen hareketin aynısı artık uyarı vermez, bu yüzden "Yanlış"a yalnız gerçekten yanlışsa basın; "Doğru" denene benzeyen biraz daha kolay yakalanır, benzemeyenlere dokunulmaz. Öğrenilenler yalnız o bilgisayarda kalır, başka mağazaya gitmez. "Yanlış" işareti olan kamerada uyarı bu karşılaştırma için en çok 5 saniye bekler; çoğu zaman 1–2 saniye sürer. Bilgisayar çok sıkışıksa (iki oyun birden açıksa) "Yanlış" denen hareket yine haber verilebilir. Düşme, bölge ve kamera kapatma uyarılarındaki kararlar yalnız kaydedilir; "Eski bilgisayar" profilinde öğrenme yoktur. Büyük modeller yeniden eğitilmez. Ayrıca her uyarıda *Doğrulandı / Yanlış Alarm* işaretlenmesi kalibrasyon önerilerinin kaynağıdır. Yönetici Paneli → *Rapor & Kalibrasyon* ekranında öneri tek tıkla uygulanır, istenirse geri alınır.
3. **Elleri gösteren bir açı seçin ve kamerayı yerinden oynatmayın.** Program her bakışta ellere bakar. Eller görünüyor ve boşsa uyarı ancak video modelleri hırsızlık derse ya da eldeki bir ürünün kaybolduğu görülürse gelir. Elin arkasında ne olduğunu, orada kimse yokken gördüğü görüntüden öğrenir. Eldeki kâğıt, bardak ya da kablo ise gerçekten bir eşyadır; onlar için uyarı yine gelebilir.
   - **Kendi eşyası:** program, kendi cebinden ya da çantasından çıkardığı eşyayı aynı yere geri koyduğunu gördüğü kişi için uyarı vermez. Eşya başka bir cebe ya da çantaya girerse, masaya bırakılıp yeniden alınırsa ya da kişi görüntüye elinde eşyayla girerse uyarı gelebilir: görüntüden kimin malı olduğu anlaşılmaz. Öteki elde de bir eşya varsa yine gelebilir.
   - Bunun için elin cebe ya da çantaya girip çıktığı görünmeli ve kişi en az bir saniyedir izleniyor olmalıdır. Emin olamadığında program uyarır. Kişinin sırtı dönükse, el görüntünün alt kenarındaysa ya da çok küçük görünüyorsa program eskisi gibi uyarır. Kamera siyah-beyaz gece görüntüsüne geçtiğinde de öyledir. Görüntüde aynı anda üçten çok kişi varsa yalnız kameraya en yakın kişinin elleri okunur; ötekiler için de eskisi gibi uyarır.
4. **Hassasiyeti düşürün.** "Düşük" (`0.50`) bazı yanlış alarmları keser ama bazı gerçek olayları da kaçırır.
5. Kamera açısını kontrol edin: kişinin elleri ve rafın önü görünmeli; kişi görüntüde çok küçükse el noktaları güvenilmez.

## 6. Gerçek olay kaçırıldı

- **Önce kamerayı deneyin:** *Sistem durumu → Kamera denemesi* ile kameranın önünde 10 kez bir ürün saklayın. Program kaç tanesi için uyarı verdiğini sayar. 9'dan azsa ayarlarla uğraşmayın, kamerayı elleri, cepleri ve rafın önünü daha yakından gören bir yere alıp yeniden deneyin. Kamera yerinden oynadığında da yineleyin.
- *Olay İnceleme Zaman Çizelgesi*'nde o ana yakın aday var mı bakın. Aday var ama uyarıya dönüşmemişse zamansal video modeli 3 saniye içinde onaylamamıştır (`ai_engine/alert_decision.py`); hassasiyeti "Yüksek" yapmak görsel ve birleşik model eşiklerini düşürür.
- Uyarı panelde var ama Telegram'a gelmediyse *Ayarlar → Uyarılar → Şüpheli hareketler de Telegram'a gelsin* kapalıdır ya da bildirimler susturulmuştur. Açıkken kesin olmayanlar 🟡 işaretiyle, **telefonu çaldırmadan** ve yalnız mağaza sahibine gelir; 🚨 kesin alarmlar çalar ve personel grubuna da gider. Kapalıyken yalnız kesin alarmlar gelir: bunun için ya ürünün elde görülüp cepte kaybolması ya da zamansal modelin birkaç saniye boyunca yüksek kalması gerekir. Bu ayar güncellemeyle bir kez açılır; sonra kapatırsanız kapalı kalır.
- Aynı kişinin arka arkaya yaptığı her hareket ayrı olay sayılır. İki cebe koyma arasında en az 3, diğer belirtilerde en az 5 saniye olmalıdır; daha erken gelen hareket önceki olayın videosunda görünür.
- Çok kalabalık bir kamera sürekli 🟡 olay üretiyorsa Telegram'a art arda en çok 30 tanesi gider, sonra 2 dakikada bir tanesi; mesajda da yazar. Hepsi Olaylar sayfasındadır, 🚨 kesin alarmlar bu sınıra girmez. Kamerayı kasaya ya da daha sakin bir reyona çevirmek veya mesajdaki "Yanlış Alarm" düğmesini kullanmak sayıyı azaltır.
- İnternetteki ikinci kontrol kapalıysa (*Ayarlar → Gizlilik*) program daha az şeyi fark eder: emin olamadığı anları soracak kimse yoktur.
- Hiç aday yoksa kişi kameraya sırtı dönük olabilir ya da görüntüde çok küçük kalıyordur: görüntünün yüksekliğinin en az üçte birini doldurmalıdır, beşte birinden küçük kişi hiç fark edilmeyebilir. Bunlar bilinen sınırlardır (`README.md` → *Tespit Nasıl Çalışır*).
- Kaçırılan olayı *Rapor & Kalibrasyon* ekranındaki *Kaçırılan Olay Kaydet* ile kaydedin (`/api/missed-events`); performans raporunda ve kalibrasyonda kullanılır.

- **Cebe koyma uyarısı** elin dışarıdan gelip cebin, montun ya da çantanın içinde en az 0,4 saniye durmasını ister; ürünü cebe yaklaştırmak uyarı vermez. Bunun için kamera omuzları, elleri ve beli birlikte görmelidir. Masa başında yalnız göğüsten yukarısı görünüyorsa pantolon cebi izlenemez.
- **Cebe koyunca telefon çalmadı, yalnız sessiz bir 🟡 "şüpheli" mesajı geldi:** Telefonun çalması için elin cebe girmesi yetmez. Ya elde görülen ürün elle birlikte kaybolmalı ya da iki video modeli birden hırsızlık demeli. Ürün modeli yalnız yaygın eşyaları tanır (şişe, bardak, kitap, kumanda, makas gibi); çakmak ya da küçük kutu gibi ürünlerde karar video modellerine kalır. Rafta duran bir ürün eldeki ürün sayılmaz.
- **Ürün hiç görünmediyse** (avucun içinde saklı, ten ya da kıyafet renginde, çok hızlı) el boş sanılabilir. O zaman uyarı ancak video modelleri hırsızlık derse gelir.
- **Program yeni açıldıysa** hırsızlık modelleri ilk görüntüyle birlikte arka planda yüklenir. Bu sürede kişi takip edilir ama hırsızlık uyarısı gelmez. Bilgisayarda oyun gibi ağır bir program açıksa daha uzun sürer.
- Görüntü ters (ayna gibi) görünüyorsa *Canlı izleme → Görüntü ve bölge ayarları → Görüntüyü aynala* düğmesini kullanın.

## 7. Yavaşlık / yüksek CPU

- Canlı görüntü en çok kameranın verdiği hızda akar. Webcam'lerin çoğu saniyede 30, karanlıkta 15 görüntü verir; panel bunun üstüne çıkamaz.
- *Servis ve Kamera Sağlığı* ekranındaki **bakış** sayısı yapay zekânın saniyede kaç görüntüyü incelediğidir. Kamera başına 5'tir, çünkü kurallar bu hızla ölçüldü. 3'ün altına düşüyorsa PC yetişemiyordur ve cebe koyma kaçabilir. Kişi sayısı arttıkça düşer.
- Sol altta **Bilgisayar yetişemiyor** yazıyorsa görüntüde kişi varken 3 bakışa ulaşılamıyordur. En sık nedeni dolu bellektir: iki oyun birden açıkken bakış saniyede 0,4'e düştü. Oyunları ve ağır programları kapatın.
- *Ayarlar → Görüntü ve kayıt → Ekran kartıyla hızlandır* açık olsun. Intel ekran kartı olan bilgisayarlarda analiz 2,5–3 kat hızlanır. Program iki tarafı sürekli ölçer ve yavaş kalanı kullanmaz. Aynı bilgisayarda oynanan oyun ya da film takılırsa kapatın.
- Performans profilini *Dengeli*'ye alın (Pro profil 512 px ağ çalıştırır).
- Kamera sayısını azaltın veya kameraları alt akışa (sub stream) alın.
- Çıkarım iş parçacığı sayısı `GHOST_INFER_THREADS` ile sınırlanabilir (aynı PC'de başka ağır yazılım çalışıyorsa).
- Kalabalık taraması çözünürlüğü `GHOST_CROWD_SCAN_PX` ile düşürülebilir.

## 8. "Model yükleme hatası" / "Aday 2. ağ yüklenemedi"

`engine.log` içinde bu satırlar görünüyorsa kurulum klasöründe model dosyaları eksiktir. `{app}\ai_engine\` altında şunlar olmalı:

- `yolo26n-pose_openvino_model\` (canlı poz ağı)
- `yolo26n.onnx` (aday 2. ağ ve kalabalık taraması)
- `shoplifting_model_openvino_model\`, `temporal_action_model_int8.onnx`, `temporal_action_model_v3_int8.onnx`, `multimodal_ensemble.joblib`, `multimodal_ensemble.npz` (bu eksikse program çalışır ama analiz yavaşlar)
- `temporal_action_model_int8_emb.onnx`, `hand_look.onnx` (elde eşya olup olmadığını okur; bunlar eksikse program çalışır ama kendi eşyasını cebine geri koyan ya da eli boş olan kişi için de uyarı verebilir)

Eksikse `GhostDetection_Setup.exe` dosyasını aynı klasöre yeniden çalıştırın; ayarlar ve kanıtlar `%ProgramData%` altında olduğu için korunur. Geliştirici tarafında modellerin nasıl üretildiği `docs/MODEL_GUNCELLEME.md` dosyasındadır.

## 9. Destek için ne gönderilmeli

Yönetici Paneli → *Bağlantı Tanılama* çıktısı ve `engine.log`. Günlükte şifreler maskelenir. **Kamera görüntülerini, olay videolarını ve yedek dosyalarını** destek talebine eklemeyin (KVKK).

## Gelişmiş: ortam değişkenleri

| Değişken | Etki |
| --- | --- |
| `GHOST_PORT` | Panel portu (varsayılan `8080`) |
| `GHOST_BIND_HOST` | Dinlenen adres (varsayılan `0.0.0.0`) |
| `GHOST_DATA_DIR` | Veri klasörü (varsayılan `%ProgramData%\Ghost Detection`) |
| `GHOST_INFER_THREADS` | Çıkarım iş parçacığı sayısı |
| `GHOST_CROWD_SCAN_PX` | Kalabalık taraması giriş boyutu (`0` kapatır) |
| `GHOST_OV_DEVICE` | `CPU`: ekran kartı hiç kullanılmaz; `GPU`: yavaş kalsa da kullanılır (yalnız ölçüm için) |
| `GHOST_ENABLE_INT8=1` | Varsa INT8 model varyantlarını kullanır. Kapalı gelir: işlemciyi daha az yorarlar ama etiketli 24 hırsızlıktan 2'sini kaçırdılar |

## 10. Hırsızlık algılanmıyor

- **Kişinin üstünde "Kameraya cok yakin - analiz edilmiyor" yazıyorsa:** kamera yalnızca göğüs üstünü görüyordur. Eller ve bel görünecek kadar uzaklaşın ya da kamerayı yukarı alın. Masadaki web kamerasıyla yapılan denemelerde en sık neden budur.
- **Raf bölgesi yanlış yerdeyse** *Canlı izleme → Görüntü ve bölge ayarları* altındaki "Sil" ile (veya kurulum sihirbazındaki "Bu bölgeyi sil" ile) kaldırıp yeniden çizin. Raftan uzaktaki kişiler de izlenir, ama onlar için uyarı video modelinin onayını bekler. Kasa bölgesindeki kişiler için hırsızlık uyarısı verilmez.
- **Denemeyi telefonla yapıyorsanız:** elde tutulup bakılan ya da kulağa götürülen telefon hırsızlık sayılmaz. Aşağıda taşınıp cebe konan telefon ise başka bir ürün gibi izlenir. Bu yüzden telefonunu elinde getirip cebine koyan bir müşteri de 🟡 olay üretebilir.
- **Denemeyi kendi cebinizden ya da çantanızdan çıkardığınız eşyayla yapıyorsanız** uyarı gelmez: aynı yere geri konan eşya kişinin kendisinindir. Eşyayı raftan ya da masadan alın.
- **Kamera yalnız göğüsten yukarısını görüyorsa** (masa başı) göğüs hizasında duran el cebe konmuş sayılmaz: yemek, içmek ve telefona bakmak da öyle görünür. Cebe koymanın yakalanması için kalça da görünmelidir.

## 11. Alttaki reklam bandı boş

Reklam ağının reklamları ancak siz izin verirseniz yüklenir (*Ayarlar → Gizlilik*). İzin vermediyseniz, internet yoksa ya da tarayıcı reklamı engelliyorsa bant boş kalır; program bundan etkilenmez, kameralar izlenir ve uyarılar gelir.

Reklam ağı izin verilince tarayıcıya kendi çerezlerini koyar ve bilgisayarın internet adresini görür. Kamera görüntüsü ona hiç gitmez. İzni aynı yerden geri alabilirsiniz.

Video reklamlar alttaki reklamın yanında sessiz ve peş peşe oynar. Reklam ağında o an video yoksa ya da pencere 1180 pikselden darsa yalnız alttaki reklam görünür. Pencere simge durumundayken ve panele 10 dakika dokunulmadıysa video bekler: boş odaya oynayan reklam için ağ para ödemez, hesabı da kapatabilir.
## 12. Yanlış düşme / bayılma uyarısı

Uyarı için kişinin önce ayakta görülmesi, sonra gövdesinin yatay ve başının zemine yakın kalması gerekir. Omuz veya kalça görünmüyorsa (tezgâh arkası, masa başı) düşme uyarısı verilmez.

## 13. Kayıt bulunamıyor

- Onaylanmayan uyarıların görüntüsü 2 gün, "Doğru" denenlerinki 180 gün sonra kendiliğinden silinir (*Ayarlar → Gizlilik*). Silinen kayıt geri gelmez. Polise ya da mahkemeye gidecek kayıt için olayda **Kanıtı sakla** düğmesine basın.
- Yalnız uyarının tarihi, kamerası ve verilen karar kalır; o da 90 gün sonra silinir.
- Yedek dosyası (`.ghostyedek`) yalnız alınırken belirlenen şifreyle açılır. Bu şifreyi kimse geri getiremez.
