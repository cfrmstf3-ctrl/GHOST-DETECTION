# Ghost Detection Pro v2.5.0 — Ölçülebilir Doğrulama ve Kanıt Raporu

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

### Canlı geri bildirim turu: cebe koyma anı, iskelet, anında öğrenme (2026-12-23)

Aynı videolar aynı gün kurulan önceki sürümle (`v2`) ve bu sürümle çalıştırıldı (5 kare/sn, `balanced`, hassasiyet `0,65`, raf çizilmeden). "Panel" yalnız ekrandaki şüpheli notudur, "telefon" Telegram alarmıdır.

| Ölçüm | `v2` | bu sürüm |
|---|---|---|
| 7 hırsızlık videosu: fark edilen (panel) | 5 | 6 |
| 7 hırsızlık videosu: telefon alarmı | 0 | 0 |
| 18 normal klip: yanlış panel notu / yanlış telefon alarmı | 2 / 0 | 1 / 0 |
| 5 DCSASS kamerası (384 sn, 10 hırsızlık dizisi): fark edilen dizi | 6 | 5 |
| 5 kamera: telefonla haber verilen dizi | 2 | 3 |
| 5 kamera: telefon alarmı doğru / yanlış | 2 / 1 | 3 / 1 |
| 5 kamera: panel notu doğru / yanlış | 5 / 4 | 4 / 4 |

Altıncı kamera (021, 96 sn, 1 dizi) son kuralla yeniden ölçülmedi. `v2` orada 1, bu sürümün bir ara hâli 2 yanlış panel notu verdi; ikisi de diziyi kaçırdı ve telefonu çaldırmadı.

Hırsızlık dizisi, arka arkaya gelen hırsızlık parçalarının bütünüdür; uyarı dizinin 2 sn öncesi ile 6 sn sonrası arasında gelirse sayılır. 7 video, 6 normal klip ve 010, 013, 036 kameraları `0,75` sınırıyla çalıştırıldı ve kaydedilen karar girdileri `0,82` ile programın kendi karar koduyla yeniden hesaplandı. Aynı hesap `0,75` ile 14 kaydın 14'ünde gerçek koşunun uyarılarını birebir verdi. 022 ve 038 kameraları ile 12 klip doğrudan `0,82` ile çalıştırıldı. En son eklenen "iki kişi üst üste" kuralı ölçümden sonra geldi; yalnız kırpıntı modeline dayanan panel notunu kaldırabilir. Tabloda bu türden iki not var (`hırsızlık3`, `hırsızlık4`); ikisi de son kodla yeniden çalıştırıldı ve yerinde kaldı.

Sınırlar: 18 normal klip `kisa_klipler` klasöründendir ve video modelleri bu sahneleri eğitimde gördü (yukarıdaki geçersiz ölçüm uyarısı); bu satır iyimserdir. 7 videonun eğitimde kullanılıp kullanılmadığı bilinmiyor. Tarafsız satırlar yalnız DCSASS kameralarıdır; oradaki 10 dizi, bir iki olaylık farkı anlamlı saymaya yetmez.

- **Cebe koyma anı (`InsertionTracker`):** Elin dışarıdan gelip cep, mont ya da çanta içinde en az 0,4 sn durması gerekir. Ürünü cebe yaklaştırmak sessizdir. Eğitimden bağımsız olan bu geometrik karar, sahnelenmiş 23 hırsızlık klibinin 20'sinde, 23 normal klibin 9'unda oluştu; bu yüzden tek başına uyarı vermez.
- **Kural bakış sıklığından bağımsız hâle getirildi:** İlk hâli, iki bakış arasındaki hızı ölçüyordu. Bilgisayar hızlıyken iskeletin titremesi "el hâlâ hareket ediyor" sayılıyor, an kaçıyordu. Kaydedilmiş eklem akışlarının yeniden oynatılması (7 hırsızlık videosunda olay bulunan video sayısı, farklı başlangıçların ortalaması):

| Saniyedeki bakış | 15 | 7,5 | 5 | 3,75 | 3 | 2,1 |
|---|---|---|---|---|---|---|
| İlk kural | 3,0 | 2,5 | 3,0 | 2,8 | 3,4 | 2,7 |
| Yeni kural | 4,0 | 4,0 | 4,0 | 4,2 | 4,0 | 3,6 |

- **Telefon alarmı koşulu:** cebe koyma anında iki video modeli birden (`t_shop ≥ 0,50` ve `mm ≥ 0,82`). Yalnız zamansal model eğilim gösterirse panele not düşer. İlk sınır `0,75` idi; kalabalık 036 kamerasında sıradan müşteriler `0,81`'e kadar çıktı, bir yanlış telefon alarmı verdi ve dakikada bir alarm sınırı yüzünden 35 sn sonraki gerçek alarmı da engelledi. Doğru olaylar `0,83` ve üstündeydi. Sınır, ölçümün yapıldığı kayıtlara bakılarak seçildi; yeni kameralarda bu kadar iyi ayırmayabilir. Ölçümde 51 cebe koyma olayı oluştu (videolarda 13, normal kliplerde 11, kameralarda 27): biri telefon alarmına, biri panel notuna dönüştü, ikisi de doğruydu; "ürün kayboldu" kararı hiç çıkmadı.
- **Olay sırasında daha sık soru:** cebe koyma anından sonra video modellerine 1,25 sn yerine 0,35 sn arayla soruluyor; `hrısızlık` videosundaki an 14,2. saniyede panele düşüyor (olay 13,8).
- **İki kişi üst üste (`PERSIST_VISUAL_MAX_COVERED`):** kullanıcının masa kamerasında, oturan kişinin arkasından geçen biri `0,76` kırpıntı puanıyla yanlış panel notu aldı. O sırada kutusunun `%55–60`'ını öndeki kişi kaplıyordu; model iki kişilik karışık resme bakıyordu. Kutusunun `%40`'ından fazlasını başkası kaplayan kişiye, bu durum sürerken ve sonraki 3 sn içinde, yalnız kırpıntı modeline dayanan not verilmiyor. Tek başına duran kişi etkilenmez. Kural tek bir örneğe dayanıyor. Önce denenen "zamansal model hayır derse sustur" kuralı bırakıldı: o model iki gerçek hırsızlığa da `0,02–0,07` veriyor.
- **Telegram ayarı:** bu turda yalnız iki modelin de emin olduğu olaylar Telegram'a gidiyordu, kesin olmayanlar için kapalı gelen bir ayar (`notify_pocket_notes`) vardı. Ertesi gün yerini, açık gelen `notify_suspects` aldı (aşağıdaki bölüm).
- **"Ürün kayboldu" hatası bulundu ve düzeltildi:** 46 sahnelenmiş klipteki 3 "ürün kayboldu" kararının üçü de masada duran şişe ya da kutudan geliyordu; kullanıcının bir videosundaki telefon alarmı da aynı hatadandı. Artık ürün, el uzaklaştıktan sonra yerinde duruyorsa eldeki ürün sayılmaz: aynı kliplerde 3 → 0. Elde tanınan bir ürünün gerçekten cebe girdiği bir kayıt bulunmadığı için bu yolun yakalama oranı ölçülemedi; yalnız çizilmiş test sahneleriyle doğrulandı.
- **Canlı döngü, oyun açıkken** (Core 5 120U; aynı anda bir oyun ve kurulu `v2` hizmeti çalışıyordu; video 30 kare/sn yerel kamera olarak yayınlandı):
  - İlk kişi görününce iki kırpıntı modeli analiz iş parçacığında yükleniyor, takip 3–4 sn duruyordu. Artık arka planda ve kameradan gelen ilk görüntüyle yükleniyor; video modelleri de onlarla birlikte hazırlanıyor. Oyun ve kurulu `v2` hizmeti çalışırken beş açılışta yükleme 10,6–32,4 sn sürdü; bu süre dolmadan hırsızlık uyarısı gelmez. Kullanıcının bilgisayarında oyun açıkken `v4` açılışında ilk görüntüden sonra yaklaşık 30 sn sürdü. Boş dükkân görüntüsüyle denemede modeller kimse gelmeden hazırdı; önceki hâlde ilk kişi görünmeden hiç yüklenmiyor, o kişi bu süre boyunca yalnız takip ediliyordu.
  - Video modellerinin hesap iş parçacıkları bir alt önceliğe alındı; cebe koyma anı yanıt beklerken normal önceliğe dönüyor. Yalıtılmış ölçümde iskelet modeli, video modeli çalışırken saniyede 4,0 yerine 7,7 kez çalıştı.
  - Aynı yükte dönüşümlü denemede analiz hızı saniyede 2,7 ve 3,4'ten 4,0'a, bakışlar arası ortanca süre 0,32 sn'den 0,18 sn'ye geldi. Daha hafif yükte 5,1 ve 6,4 ölçüldü.
  - **Son paketle canlı deneme (oyun açık):** 013 kamerasında cebe koyma 51,8. saniyede yakalandı, telefon alarmı 54,4. saniyede çıktı. Puanı sınırda olan `hrısızlık` videosunda an iki kez yakalandı ama uyarı çıkmadı; aynı video saniyede 5 bakışla ölçümde panel notu veriyor.
  - **Kalan sınır:** aynı 8 saniyelik bölümün üç denemesinin ikisinde asıl an yakalandı, birinde kaçtı. Oyun açıkken yakalama kesin değildir ve modellerin yanıtı olaydan 1–5 sn sonra gelebilir. Mağaza bilgisayarında oyun çalıştırılmamalıdır.
- **Hız testi:** `test_real_cpu_fps_single_and_dual_camera` oyun açıkken geçmiyor: saniyede en az 8 analiz ister, bu sürüm 5,0 ve 6,1, GitHub'daki değişmemiş kod 6,6–7,7 verdi. Test analizi görüntü döngüsünün içinde çalıştırır. Programın gerçek düzeninde (analiz ayrı iş parçacığında) iki sürüm eşit: görüntü 26–28 kare/sn, analiz 6–8/sn. Diğer 125 test geçti.
- **Yük azaltma:** işlemci dolduğunda her n'inci kare yerine geçen süreye bakılıyor; yavaş kameralar gereksiz yere seyreltilmiyor.
- **İskelet (4 gerçek video, ara karelerin gerçek pozla karşılaştırması):** analiz saniyede 1 kareye düştüğünde görünürlük `%31 → %100`, ortanca kayma kişi boyunun `%5,9 → %2,7`'si. Saniyede 3 karede görünürlük `%100 → %100`, kayma `%3,6 → %1,9`. Maliyet kare başına yaklaşık 2 ms.
- **Masa başı (göğüsten yukarısı görünen kişi):** iskelet çizilen kare `v2` ile 12/214, bu sürümle 209/214; iki sürümde de uyarı yok.
- **İşlemci:** video modellerinin boşta dönen iş parçacıkları kapatıldı; aynı puanlarla bir çift yanıt 29,0 yerine 13,2 çekirdek-saniye harcıyor.
- **Doğru / Yanlış kararı:** Benzer harekette bir sonraki kareden itibaren geçerlidir (`VerdictMemory`, kamera başına en çok `+0,20` sıkma, `−0,08` gevşetme). 036 kamerası benzetiminde "yanlış" işaretlenen uyarılardan sonra benzer iki yanlış `+0,11` daha fazla kanıt istedi, gerçek olay etkilenmedi. Büyük modeller yeniden eğitilmez. (`v6` bu yolu değiştirdi, aşağıdaki bölüm.)
- **Olay klibi:** Tarayıcıların oynatamadığı `mp4v` yerine H.264; dönüştürme 0,3–0,7 sn, yüz bulanıklaştırma ile birlikte 3–6 sn (işlemci tam yükte).
- **Testler gerçek veriye yazıyordu (düzeltildi):** `test_kvkk_face_crop_default_off_and_feedback_audit` veri klasörünü ayırmadığı için her çalıştığında aynı bilgisayarda kurulu programa sahte bir "doğrulandı" kararı ve boş bir olay ekliyordu. Artık `conftest.py` ve doğrudan çalıştırılan test dosyaları kendi geçici klasörünü kullanıyor; testlerden önce ve sonra kurulu programın dosyaları birebir aynı kaldı.
- **Denenmeyenler:** gerçek kamera ve gerçek Telegram gönderimi (yalnız sahte sunucu).

### Arka arkaya yakalama ve Telegram turu (2026-12-24)

Kullanıcının bildirimi: ilk cebe koyma yakalanıyor, hemen ardından yapılanlar yakalanmıyor; yakalanınca Telegram'a bildirim de gitmiyor. Karşılaştırılan sürümler: o gün kurulu olan `v4` ve bu sürüm (`v5`).

**Nedenler ve düzeltmeler**

- **Telefon, sahibini 4 sn görünmez yapıyordu.** Ürün modeli kişinin çevresinde `0,18` puanla bile telefona benzer bir kutu bulunca o kişi 4 sn hiç izlenmiyordu. Kullanıcı denemeyi telefonla yapıyordu: telefon tanınırsa hareket kaçıyor, tanınmazsa yakalanıyordu. Artık telefon yalnız kullanılırken (elde, ön kol yukarıda, puan en az `0,25`) hareket ipuçlarını susturur ve el izlenmeye devam eder (`phone_in_use`). Aşağıda taşınıp cebe konan telefon başka bir ürün gibi izlenir.
- **Bekleme süreleri sonraki hareketi örtüyordu.** Bir uyarıdan sonra aynı kişi için dakikaya varan sessizlik vardı. Artık her hareket ayrı bir olaydır: iki cebe koyma arasında en az 3 sn, diğer belirtilerde en az 5 sn (`InsertionTracker.known`, `ActWatch`).
- **Kesin olmayan olaylar Telegram'a gitmiyordu.** Kullanıcının yakalanan denemeleri "şüpheli" düzeyindeydi, yani yalnız panele düşüyordu. Artık açık gelen `notify_suspects` ayarıyla hepsi videosuyla gider: kesin olmayan 🟡, kesin alarm 🚨. (28 Aralık'ta kapatıldı; 30 Aralık'tan beri yine açık gelir, ama 🟡 olaylar yalnız mağaza sahibine ve sessiz gider.) `NoteBudget` bir kameradan art arda en çok 30 🟡 olay gönderir, sonra 2 dakikada bir; 🚨 alarmlar bu sınıra girmez. Bağlantı koparsa gönderim 3 ve 12 sn sonra yeniden denenir.
- **Boş el ve şişe.** Kırpıntı modeli kameranın önünde boş el sallamaya, şişeden içmeye ve kablo toplamaya `0,73–0,76` veriyordu. Yalnız bu modele dayanan not artık elin cep, mont ya da çantada gerçekten kalmasını ister (`hand_there`). Eller görünüyor ve son 3 sn içinde hiçbiri içeri girmemişse hareket ipuçları susar (`hands_free`).

**Aynı hareket art arda** (saniyede 5 bakış, yakalanan tur / toplam tur)

| Kayıt | `v4` | `v5` |
|---|---|---|
| Kullanıcının masa klibi (10 sn'de bir, 3 tur) | 0/3 | 3/3 |
| `hırsızlık3`, `hırsızlık4`, `hırsızlık5`, `extrait-alerte`, `hrısızlık` (2'şer tur) | 5/10 | 10/10 |
| `asd` (2 tur) | 2/2 | 2/2 |
| `hrısızlık2` (2 tur) | 0/2 | 0/2 |
| Toplam | 7/17 | 15/17 |

**5 sn'de bir** (saniyede 6 bakış): kullanıcının "doğru" dediği iki olayın yalnız cebe koyma bölümü 4'er kez art arda oynatıldı; 4/4 ve 4/4 yakalandı. İkinci olayda telefon tanınıyor: telefon düzeltmesinden önceki ara sürüm bu olayı tek seferde bile kaçırıyordu.

**Kullanıcının Doğru / Yanlış dediği altı olay** (saniyede 6 bakış): "doğru" dediği ikisi de yakalanıyor. "Yanlış" dediği üçünden boş el sallama ile eski sürümden kalan olay sessiz; kameranın dibinde kablo toplama bir kesin olmayan not veriyor. Karar verilmemiş olan (şişeden içme) sessiz. Kurallar bu kayıtlara bakılarak düzeltildi, bu yüzden bu altı sonuç bağımsız bir ölçüm değildir.

**Mağaza kameraları ve normal klipler** (saniyede 5 bakış)

| Ölçüm | `v4` | `v5` |
|---|---|---|
| 6 DCSASS kamerası (480 sn, 11 hırsızlık dizisi): fark edilen dizi | 6 | 7 |
| 6 kamera: kesin alarm doğru / yanlış | 3 / 1 | 4 / 2 |
| 6 kamera: kesin olmayan not doğru / yanlış | 3 / 7 | 5 / 10 |
| 6 kamera: Telegram'a giden mesaj | 4 | 21 |
| 18 normal klip: kesin olmayan not / kesin alarm | ölçülmedi | 1 / 0 |

Her hareket ayrı bildirildiği için yanlışlar da arttı. İki yanlış alarmın ikisi ve 21 mesajın 11'i kalabalık 036 kamerasından geldi. Bu 32 kaydın hiçbirinde telefon tanınmadı: telefon kuralının mağaza görüntüsündeki etkisi ölçülmedi.

**Paketlenmiş dosyalarla canlı döngü** (oyun ve kurulu `v4` aynı anda çalışırken; görüntü yerel kamera olarak yayınlandı, Telegram yerine sahte sunucu)

| Deneme | Bakış/sn | Yakalanan tur | Telegram'a ulaşan video |
|---|---|---|---|
| Kullanıcının masa klibi, 10 sn'de bir | 5,5 | 3/3 | 3 |
| Kullanıcının "doğru" dediği cebe koyma, 5 sn'de bir | 4,6 | 4/4 | 4 |

Yanda kurulu program da çalıştığı için yük iki katıydı. Bu yüzden denemenin saati 3 kat yavaşlatıldı; böylece bakış hızı, kurulu programın günlüğündeki gerçek hıza (oyun açıkken ortanca 5–7) yakın oldu. Saat yavaşlatılmadan yapılan ara denemede hız saniyede 1,6 bakışa düştü ve bir ara sürüm 5 turun 3'ünü yakaladı: bu kadar yavaş bir bilgisayarda yakalama kesin değildir. Video, uyarıdan yaklaşık 4–5 sn sonra (yavaşlatılmamış denemede 9–11 sn sonra) gönderilmiş oluyor.

**Testler:** 7 kurulum kontrolünün hepsi ve hız testi dışındaki bütün testler geçti. `test_real_cpu_fps_single_and_dual_camera` oyun açıkken yine geçmedi (saniyede 6,1 analiz, sınır 8).

**Bilinen sınırlar**

- `hrısızlık2` videosunda elin cebe girdiği an bulunuyor ama hiçbir model hırsızlık demediği için uyarı çıkmıyor.
- Kendi telefonunu ya da eşyasını cebine koyan müşteri de 🟡 olay üretebilir: görüntüden kimin malı olduğu anlaşılmaz. (`v8`: aynı yerden çıkarılıp geri konan eşya için uyarı gelmez, aşağıya bakın.)
- Kameranın dibinde, eller göğüs hizasındayken yapılan işler (kablo toplama) kırpıntı modelini hâlâ yanıltabilir. "Yanlış Alarm" düğmesine basılınca aynı hareket o kamerada bir daha uyarı vermez (`v6`).
- **Denenmeyenler:** kullanıcının gerçek kamerası ve gerçek Telegram gönderimi (yalnız sahte sunucu).

### Her işaretin öğrenilmesi ve kameradaki kişi sayısı (2026-12-24, `v6`)

Kullanıcının soruları: işaretlenen her uyarı gerçekten öğreniliyor mu, öğrenme yalnız işaretin verildiği mağazada mı kalıyor, bir kamera aynı anda kaç kişiyi hatasız izliyor?

**Öğrenmedeki eksikler ve düzeltmeler**

- **Yanlış an kaydediliyordu.** Uyarının hareket izi, video modelinin uyarıdan *önceki* son yanıtıydı. Kullanıcının altı "Doğru" kararında bu iz, hareketin kendisine yalnız `0,69–0,83` benziyordu: program hırsızlığı değil, birkaç saniye öncesini öğreniyordu. İlk yanıttan önce gelen uyarıda ise hiç iz yoktu. Artık iz, uyarı anına kadarki görüntülerden ayrıca çıkarılır (`_raise_alert`, `_movement_trace`). Ölçülen 45 uyarının 45'inde (31 kayıt) iz var; iz gelmeden verilen karar da kaybolmaz (`VerdictMemory.expect`).
- **Karar, hareketin kendisine bakar** (`level_after_verdicts`). "Yanlış" denen hareketin aynısı (benzerlik `0,94` ve üstü) o kamerada artık uyarı vermez. Benzeri (`0,92–0,94`) yine haber verilir, yalnız kanıtı yetmeyen kesin alarm 🟡 olur. Birden çok örnek varsa en yakın olanı belirler. Kasaya uğramadan çıkış uyarısı bundan etkilenmez.
- **Sınırlar nereden geliyor:** kullanıcının masa kamerası ile üç mağaza kamerasında hırsızlık ile yanlış uyarı en çok `0,922` benziyor (71 çift). Aynı hareketin 14 tekrarından 13'ü `0,945` ve üstünde, biri `0,938`. Sınır bu kayıtlara bakılarak seçildi.
- **Canlı denemede çıkan hata:** ilk hâli, benzeyen her notu kanıtı yetmezse siliyordu. "Doğru" işaretinden sonra kolaylaşan kanıt da geri alınıyordu ve gerçek bir hırsızlık bu yüzden haber verilmedi. Artık yalnız aynı hareket susar.
- **Bekleme:** yalnız "Yanlış" işareti bulunan kamerada uyarı bu karşılaştırmayı bekler, en çok 5 sn (`v6`: 2,5 sn); süre dolarsa uyarı yine gider. Video bu sırada kaydedilmeye devam eder.
- **Öğrenme o bilgisayarda ve o kamerada kalır** (`config/verdict_memory.json`). Hiçbir yere gönderilmez, kurulum dosyasında öğrenilmiş karar yoktur. Yalnız yedek başka bir bilgisayara geri yüklenirse onunla taşınır.
- **Eski kararlar:** önceki sürümün "Doğru" izleri yanlış anı gösterdiği için kullanılmaz. "Yanlış" izleri kalır: kullanıcının kayıtlarında yedi gerçek hırsızlığın hiçbirini etkilemiyor, tekrarlanan yanlış hareketi ise tanıyorlar (`+0,04`–`+0,20`).
- **Öğrenilmeyenler:** düşme, bölge ve kamera kapatma uyarılarındaki kararlar yalnız kaydedilir. "Eski bilgisayar" profilinde video modeli çalışmadığı için öğrenme yoktur.

**Ölçüm** (saniyede 5 bakış)

| Ölçüm | işaretsiz | işaretli |
|---|---|---|
| Aynı hareket iki kez, ilk tur "Yanlış" işaretlenince ikinci turdaki uyarı (6 video) | 11 | 2 (biri işaret verilmeden önceki tekrar) |
| Aynı hareket iki kez, ilk tur "Doğru" işaretlenince ikinci turda yakalanan video | 6/6 | 6/6 |
| 6 DCSASS kamerası, her uyarı gerçeğe göre işaretlenince: yanlış alarm / yanlış not | 2 / 10 | 1 / 10 |
| 6 DCSASS kamerası: fark edilen dizi (11 dizi) | 7 | 7 |

İşaret verilmediğinde uyarılar 31 kaydın hepsinde (6 kamera, 7 video, 18 normal klip) `v5` ile birebir aynı. Öğrenme aynı hareketin tekrarını susturur; her seferinde başka müşterinin başka hareketi olan kalabalık kamerada kazancı küçüktür.

**Canlı deneme** (kurulum dosyalarının kendisi, kurulu program açık, sahte Telegram sunucusu): kullanıcının yedi kaydı kamera gibi arka arkaya oynatıldı, her uyarı 2 sn sonra işaretlendi. İki kez denendi: gerçek hızda (saniyede 5,4 bakış, oyun arka planda) ve üçte bir hızda (oyun açık, saniyede 8,8 bakışa denk). İkisinde de "Yanlış" denen hareketin sonraki iki tekrarı sustu ve dört hırsızlığın dördü de haber verildi. Karşılaştırma uyarıyı gerçek hızda 0,6–1,5 sn geciktirdi.

**Bir kamera kaç kişiyi izler?** Program bir karede en çok 300 kişi arar ve 100 kişiyi takip eder; gerçek sınırı bu sayılar değil, kişinin görüntüdeki boyu ve bilgisayarın hızı belirler. Herkese açık mağaza kayıtlarında ölçüldü:

| Kişinin görüntü yüksekliğine oranı (156 kare) | %20 altı | %20–30 | %30–45 | %45 üstü |
|---|---|---|---|---|
| Bulunan kişi | %0 (0/16) | %64 | %86 | %92 |

| Aynı anda görüntüdeki kişi | 1 | 2 | 3 | 4 | 7 |
|---|---|---|---|---|---|
| Saniyedeki bakış, oyun oynanırken | 3,1 | 1,9 | – | 1,7 | 0,9 |
| Saniyedeki bakış, oyun arka planda beklerken (iki ölçüm) | 6,2–6,7 | 3,2–3,3 | 2,8–3,1 | 2,2–2,3 | 1,2 |

- **Takip:** birbirinden ayrı duran 4 kişi 14 sn boyunca hiç karışmadı. Üst üste duran 6–7 kişinin aynı anda 4–5'i bulundu ve numaraları zaman zaman karıştı.
- **Hırsızlık:** cebe koymayı kaçırmamak için saniyede yaklaşık 3 bakış gerekir. Kurulu program da açıkken (Intel Core 5 120U) bu hız oyun oynanırken 1, oyun beklerken 2–3 kişide sağlandı. Kalabalık 036 kamerasında 11 uyarının 8'i yanlıştı.
- **Sonuç:** takipte karışma görülmeyen en yüksek ölçüm, birbirinden ayrı duran 4 kişidir. Hırsızlık yakalama için bu bilgisayarda uygun sayı 2–3 kişidir (`v7` ile hız sınırı kalktı, aşağıya bakın). Hatasız bir sayı yoktur.

### İlk açılıştaki donma, hız ve ayarlar (2026-12-24, `v7`)

Kullanıcının bildirdikleri: kurulumdan sonraki ilk açılışta donma ve yanmayan kamera ışığı, birkaç kişi varken yavaşlama, saniyede 40 görüntünün üstüne çıkma isteği, ayarlar ve kapatma, görünmeyen reklam ve Google girişi.

**İlk açılıştaki donma**

- **Neden:** kurulumdan sonra açılan sihirbaz kamera ararken, motorun o anda okuduğu kamerayı ikinci kez açıp kapatıyordu. DirectShow bir süreçte kamera başına tek nesne tutar; bu yüzden kapatma, çalışan kamerayı da durduruyordu. Işık sönüyor, görüntü donuyor, okuyucu sürücüden geri dönmüyordu.
- **Düzeltme:** çalışan kamera bir daha açılmaz, arama son görüntüyü okuyucudan alır (`camera_discovery.py`). Sürücü yanıt vermezse yeni bir okuyucu başlar; daha önce çalışan kamera üç kez üst üste takılırsa motor kendini yeniden başlatır (`LegacyCameraAdapter.revive`). Kurulum artık canlı izlemeyi açar, sihirbaz yalnız ilk kurulumda gelir.
- **Deneme:** eski kod bu durumun testinde takılıyor, yenisi geçiyor (`test_a_search_leaves_a_running_camera_alone`, `test_a_reader_the_driver_never_answers_is_replaced`). Bütün zincir taklit kamerayla da denendi. Kullanıcının webcam'iyle denenmedi.

**Hız** (Intel Core 5 120U, bütün program, taklit kamera, hırsızlık sahneleri, video modelleri çalışırken)

| Görüntüdeki kişi | 1–2 | 4–5 | 7'ye kadar |
|---|---|---|---|
| Saniyedeki bakış, `v6` | 3,0–3,8 | 2,2 | 1,2 |
| Saniyedeki bakış, `v7` (sınır 5) | 4,8 | 4,8 | 4,1 |
| Ekrana gelen görüntü/sn, `v7` (30 veren kamera) | 30,1 | 30,0 | 30,0 |
| Ekrana gelen görüntü/sn, `v7` (60 veren kamera) | 56 (`v6`: 40–45) | 49 | 52 |

Aynı işte işlemci kullanımı yaklaşık 8 çekirdekten 4–4,7 çekirdeğe, bellek 1,0–1,1 GB'tan 0,5–0,9 GB'a indi. Bakış sınırı 10 iken 8,6, 5,5 ve 6,0 bakış ölçüldü. Cebe koymayı yakalamak için gereken saniyede 3 bakış artık 7 kişiye kadar sağlanıyor. Üst üste duran kişilerin karışması hızla ilgili değildir ve sürer. İki kamera birlikteyken (her birinde 1–3 kişi) kamera başına 30 görüntü ve toplam 8,2 bakış ölçüldü.

- **Ekran kartı** (`gpu_twin.py`): iskelet, hırsızlık ve ürün ağları Intel'in dahili ekran kartında 2,5–3 kat hızlıdır. İşlemci sürümü hep hazır durur. Kart önce üç canlı görüntüde işlemciyle aynı sonucu vermek zorundadır, sonra da ara sıra karşılaştırılır. Oyun kartı meşgul edince iş işlemciye döner, oyun bitince karta geri geçer. Üç ağ kartta 320 MB ister; kart 250 MB boş bellekle devreye girer, yer yoksa 15 saniyede bir yeniden dener. Tam hassasiyetle (`f32`) 28 görüntü ve 41 kırpıntıda sonuçlar işlemciyle aynıydı. Sürücü programı bir günde dört kez kapatırsa kart bir gün kullanılmaz. *Ayarlar → Ekran kartıyla hızlandır* ile kapatılır.
- **Karar ağaçları** (`multimodal_ensemble.npz`): scikit-learn yerine düz dizilerden okunur. Bir karar 122 ms yerine 0,75 ms sürer; 500 soruda en büyük fark `5e-15`. Scikit-learn çalışan programda 21–23 saniyede yükleniyordu ve o sürede ilk video denetimi yanıt vermiyordu. Yani program açılır açılmaz yapılan bir hırsızlık geç fark ediliyordu. Şimdi hemen hazır.
- **Tam hız** (`run_at_full_speed`): Windows penceresi olmayan bir programı yavaş çekirdeklere koyabiliyor. Tasarruf hâlinde iskelet ağı 52–62 ms, Windows'a bırakılınca 18–35 ms, tam hız istenince 19–23 ms sürdü. Program artık açılışta tam hız ister. Kazanç en çok, oyun ekran kartını meşgul ettiğinde görülür.
- **Canlı görüntü:** ağlara giden görüntüler de gösterilir (eskiden atlanıyordu), herkes tek hesapla izlenir, donanım ölçümü ve küçük çizimler görüntüyü bekletmez.
- **Saniyede 5 bakış** (`LOOKS_PER_SEC`): program hızlı bilgisayarda da kamera başına bundan sık bakmaz. Kurallar bu hızla ölçüldü; nedeni aşağıdaki tablodadır.
- **Bellek dolunca:** iki oyun birden açıkken (boş bellek 16 MB) program saniyede 0,4 bakışa düştü; bu hızda hırsızlık kaçar. Panel artık söylüyor: görüntüde kişi varken bakış bir dakika boyunca ortalama 3'ün altındaysa "Bilgisayar yetişemiyor" yazar (`SpeedWatch`).
- **Sınır:** kullanıcının webcam'i en çok 30 görüntü verir (karanlıkta 15). Saniyede 40'ın üstü ancak 60 veren kamerayla görülür; araya yapay görüntü eklenmedi.

**Yakalama** (31 kayıt: 6 DCSASS kamerası, kullanıcının 7 videosu 2'şer tur, 18 normal klip)

| Ölçüm | `v6` ve `v7`, saniyede 5 bakış | `v7`, saniyede 10 bakış |
|---|---|---|
| Kullanıcının videoları: uyarı verilen tur (14 tur) / uyarı sayısı | 12 / 21 | 11 / 16 |
| Mağaza kameraları: fark edilen dizi (11 dizi) / uyarı sayısı | 6 / 21 | 8 / 28 |
| Mağaza kameraları: yanlış alarm / yanlış not | 2 / 11 | 1 / 14 |
| 18 normal klip: yanlış alarm / yanlış not | 0 / 1 | ölçülmedi |

- `v7`, saniyede 5 bakışta 31 kaydın hepsinde `v6` ile birebir aynı uyarıları verdi: hızlanma yakalamayı değiştirmedi.
- **Neden 10 değil:** video modelleri son 16 bakışı görür. Bu, 5 bakışta 3,2 sn, 10 bakışta 1,6 sn eder. İki kat iş belirgin bir kazanç getirmedi: kullanıcının videolarında biraz az, mağaza kayıtlarında biraz çok yakaladı.
- Sayım gevşektir: dizinin 2 sn öncesinden 6 sn sonrasına kadar gelen uyarı "fark edildi" sayılır. Kesin olmayan bir uyarı, hangi karelere bakıldığına göre bir ölçümde gelip ötekinde gelmeyebilir. Önceki tablolardaki 7 dizi bu yüzden burada 6'dır.
- Testler artık bilgisayarın kendi kamerasını açamaz (`conftest.py`).

**Yanlış uyarı: elde bir şey var mı?** (`hand_item.py`)

Kullanıcı yanlış uyarıların çok fazla olduğunu bildirdi. Masa kamerasında neredeyse hepsinin nedeni aynıydı: kırpıntı modeli, cebin önünden geçen boş eli hırsızlık sanıyordu. Ürün modeli bunu ayıramıyor: yalnız 80 tür eşya tanıyor, boş elde de "bardak" ya da "şişe" bulabiliyor.

- **Çözüm:** program uyarıdan önceki 4,5 saniyede iki elin çevresine bakar. Orada ten, kıyafet ve arkadaki yer ile açıklanamayan bir renk yoksa el boş sayılır. Boş elde, yalnız kırpıntı modeline dayanan notun ortalaması `0,42` yerine `0,69` olmalıdır. El görünmüyorsa ya da şüphe varsa eski kural geçerlidir. Video modellerinin kendi uyarıları ve kesin alarmlar etkilenmez.
- **Maliyet:** her bakışta küçük bir resim saklanır. Hesap yalnız not çıkmak üzereyken yapılır: ilk soru ortalama 48 ms (en çok 140 ms), sonraki bakışlar 11 ms.

| Ölçüm (saniyede 5 bakış) | önce | sonra |
|---|---|---|
| Masa kamerası, hırsızlık olmayan 25 klip: yanlış not | 14 | 4 |
| Masa kamerası, 9 hırsızlık klibi: haber verilen klip / not | 7 / 10 | 7 / 8 |
| Kullanıcının videoları (14 tur): uyarı verilen tur / uyarı | 12 / 21 | 12 / 19 |
| Mağaza kameraları (11 dizi): fark edilen dizi / yanlış alarm / yanlış not | 6 / 2 / 11 | 7 / 2 / 11 |
| 18 normal klip: yanlış not | 1 | 1 |

- **Kalan yanlışlar** (masa kamerası): birinde elde gerçekten kâğıt var, ikisinde elin arkasındaki yer 10 saniyelik klipte çok kısa görünüyor, birinde kırpıntı modeli `0,74` ile çok emin.
- **Mağaza kameralarında kazanç yok:** oradaki yanlış notların çoğu video modellerinden gelir, el denetimi onlara karışmaz.
- **Sınır:** ürün avuçta hiç görünmüyorsa, ten ya da kıyafet rengindeyse ya da çok hızlı geçiyorsa el boş sanılabilir. O zaman uyarı ancak kırpıntı modeli çok eminse ya da video modelleri hırsızlık derse gelir.
- **Siyah-beyaz gece görüntüsünde** ten rengi seçilemediği için denetim çalışmaz; eski kural geçerlidir.
- Sınır değerleri bu kayıtlara bakılarak seçildi; tablo bağımsız bir ölçüm değildir.

**"Yanlış" işareti yük altında**

- Karşılaştırma video modelinin cevabını bekler. İki oyun birden açıkken cevap 2,5 saniyelik sınırı aşıyor ve aynı yanlış hareket yeniden haber veriliyordu (`v6` da öyleydi). Sınır artık 5 sn (`TRACE_WAIT_SEC`). Uyarıdan önceki görüntüler beklerken ayrılır, video eksilmez. Geç gelen video da artık doğru saniyeleri tutar (`ops_runtime.py`).
- **Canlı deneme** (gerçek hız, sahte Telegram sunucusu, el denetiminden önceki sürüm): Roblox açıkken kullanıcının dört hırsızlığının dördü haber verildi, "Yanlış" denen hareketin iki tekrarı da sustu. Uyarı en çok 2,5 sn bekledi.
- İki oyun birden açıkken (33 MB boş bellek) `v7` saniyede 3,0 bakışla dört hırsızlığın üçünü haber verdi, `v6` 2,1 bakışla dördünü. "Yanlış" denen hareketin tekrarı ikisinde de susmadı. Bu yükte sonuç şansa bağlıdır; panel "Bilgisayar yetişemiyor" diye uyarır.

**Panel**

- **Ayarlar** bölümü: kameralar, uyarılar, Telegram, Google hesabı, mağaza adı, lisans, görüntü ve kayıt. Her değişiklik hemen kaydedilir.
- **Programı kapat:** izleme durur, kamera serbest kalır, hizmet motoru yeniden başlatmaz (çıkış kodu 64). Masaüstündeki simge yeniden açar. Başka bilgisayardan ya da telefondan kapatılamaz.
- **Reklam** (30 Aralık 2026'da değişti: artık önce izin sorulur, reddedilince çubuk boş kalır, pencereyi kaplayan yazı kalktı) her mağazada, üyelerde de görünür, kendiliğinden yüklenir ve kapatılamaz. Reklam engellenirse "Programı çalıştırmak için reklam engelleyiciyi kapatın" yazısı bütün pencereyi kaplar. 10 saniye sonra yazı bir kenara alınabilir ama alttaki uyarı kalır: mağaza kendi kameralarını göremez duruma düşmemelidir. Pencere reklamın sığmayacağı kadar daraltılırsa çubuk yine kalır ve pencereyi genişletmeyi ister.
- **Video reklam** (`docs/ad-video.html`): afişin yanında sessiz oynar, biri bitince 0,3 sn içinde sonraki başlar. Reklam ağının verdiği video adresi `docs/ads.json` dosyasına yazılınca açılır; yeni kurulum gerekmez. Ağda video yoksa ya da pencere 1180 pikselden darsa yalnız afiş görünür. Pencere gizliyken ve panele 10 dakika dokunulmadıysa bekler: boş odaya oynayan reklam geçersiz sayılır ve hesabı kapattırabilir. Google'ın deneme reklamıyla 200 saniyede 20 video hatasız oynadı. Adsterra'nın kendi video adresiyle denenmedi.
- **Google ile giriş** üst çubukta ve ayarlardadır.

**Denenmeyenler:** kullanıcının webcam'i, gerçek Google girişi, gerçek Telegram gönderimi, gerçek video reklam, kurulu hizmetin masaüstü simgesiyle yeniden açılması.

### Kendi eşyası ve boş el (2026-12-25, `v8`)

Kullanıcının bildirdikleri: kendi cebinden ya da çantasından çıkardığı eşyayı geri koyunca uyarı gelmemeli; bazen elinde hiçbir şey yokken de uyarı geliyor.

**Çözüm** (`hand_view.py`, `hand_state.py`)

- **Elde ne var?** Her bakışta iki elin çevresi kesilir, arkadaki yer silinir. Küçük bir ağ (`hand_state.onnx`) ve karar ağaçları (`hand_state.npz`) dört cevaptan birini seçer: boş, eşya var, el görünmüyor (cepte, çantada ya da bir şeyin arkasında), el kumaşın veya çanta askısının üstünde.
- **Nereden geldi?** Tek bakış sık yanılır, bu yüzden son saniyelerin bakışları birlikte okunur (`HandLog`). Eşya, elin az önce cepte ya da çantada olduğu yerden çıktıysa kişinin kendisinin sayılır; raftan, masadan ya da başka bir elden geldiyse sayılmaz.
- **Yarım görünen el:** Cepteki ya da çantadaki elin çoğu zaman yarısı görünür ve okuyucu ona "boş" der. Bu yüzden gövdede boş görünen elde, yarım saniye içinde ve aynı yerde beliren eşya da kişinin kendisinin sayılır. İlk `v8` denemesinde bu kural yoktu ve kendi eşyası gerçek görüntülerde neredeyse hiç tanınmıyordu.
- **Kendi eşyası:** çıktığı yere geri girdiği sürece hiçbir ipucu uyarı üretmez. Başka bir cebe ya da çantaya girerse eski kural geçerlidir: alışveriş sepetinden, kişinin önündeki masadan ya da rafın arkasından çıkan ürün de kameraya böyle görünür.
- **Boş el:** iki el de boşsa kırpıntı modelinin ve cebe girme hareketinin tek başına verdiği not çıkmaz. Son 2 saniyede elde açıkça bir eşya görüldüyse, elde görülen bir ürün kaybolduysa ya da video modeli sınıra `0,10` kadar yaklaştıysa eski kural geçerlidir.
- **Kalabalıkta** en yakın kişilerin elleri okunur: görüntüde en çok 3 kişi varsa en yakın iki kişinin, daha fazlaysa en yakın bir kişinin. Hep iki el birden okunur. Ötekiler için `v7` kuralı geçerlidir.
- **Şüphede uyarı gelir.** El yaklaşık 1 sn izlenmediyse, iki elden biri belirsizse ya da görünüp de okunamıyorsa, okuyucu açılamadıysa ya da el kararı hata verdiyse program `v7` gibi davranır; hata izlemeyi durdurmaz. Video modellerinin sürekli kanıtı ve kasaya uğramadan çıkış uyarısı hiç etkilenmez.

**Ölçüm** (programın tamamı, saniyede 5 bakış)

Sonuç, bakışların videonun hangi anına denk geldiğine göre değişir. Bu yüzden masa kamerasının 49 kaydı dört kez, başlangıcı 0 / 0,05 / 0,10 / 0,15 sn kaydırılarak oynatıldı.

| Kayıtlar | `v7` | `v8` |
|---|---|---|
| Masa kamerası, uyarı gelmemesi gereken 37 kayıt × 4: gereksiz uyarı | 56 | 29 |
| – eli boş olan 8 kayıt | 25 | 8 |
| – kendi eşyasını çıkarıp geri koyan 5 kayıt | 18 | 8 |
| – elinde başka bir yerden alınmış eşya olan 4 kayıt | 13 | 13 |
| Masa kamerası, hırsızlık canlandırılan 12 kayıt × 4: uyarı | 35 | 35 |
| Kullanıcının 7 hırsızlık videosu, ikişer kez: uyarı | 19 | 19 |
| Herkese açık 60 hırsızlık klibi: uyarı / kesin alarm | 139 / 82 | 139 / 82 |
| Herkese açık 42 olağan klip: gereksiz uyarı | 11 | 11 |
| 6 DCSASS mağaza kamerası: uyarı / kesin alarm | 22 / 6 | 22 / 6 |

`v7`nin verdiği hırsızlık uyarılarından hiçbiri kaybolmadı. Kullanıcının iki kendi eşyası kaydı (çantadan şişe, pantolon cebinden kutu) dört başlangıçta da sessiz kaldı.

Okuyucu bu kayıtların bir bölümünden öğrendi, bu yüzden üstteki tablo bağımsız bir ölçüm değildir. Aynı karar kuralları, her kaydı onu hiç görmemiş bir okuyucuyla da yeniden oynatıldı:

| Ölçüm (görülmemiş kayıtlar) | `v7` | `v8` |
|---|---|---|
| Masa kamerası, 4 başlangıç anı: gereksiz uyarı | 63 | 39 |
| Masa kamerası, 4 başlangıç anı, ilkinde kullanıcının 7 videosuyla: hırsızlık uyarısı | 48 | 48 |
| Masa kamerası, kural bittikten sonra denenen 4 yeni hız (4,5–5,2 bakış/sn): gereksiz uyarı | 62 | 42 |
| Aynı 4 yeni hız: hırsızlık uyarısı | 36 | 36 |
| Herkese açık klipler, 2 başlangıç anı: gereksiz uyarı | 24 | 24 |
| Herkese açık klipler, 2 başlangıç anı: hırsızlık uyarısı | 334 | 332 |

Son satırdaki iki not kaybolmadı, 0,4 ve 2,8 sn sonraki alarmla birleşti. Üç oynatmada uyarı 0,4–0,7 sn geç geldi.

**Kendi eşyası ne sıklıkta tanınıyor?** Gerçek "çıkardı ve geri koydu" kaydı az olduğundan, hırsızlık kayıtlarından eşyanın cepte ya da çantada kaybolduğu bölümler önce tersine, sonra düz oynatıldı: eşya cepten çıkar ve aynı yere girer.

| Sahne | Kendi eşyası sayılan (5 başlangıç anının ortalaması) |
|---|---|
| Yakın çekim, 7 sahne | 3,8 |
| Herkese açık mağaza klipleri, 18 sahne | 3,9–4,6 |
| Aynı 25 sahnenin düz hâli, yani hırsızlık | 0 |

Aynı türden 28 video programın tamamından da geçirildi. Yakın çekim 8 videodan `v7`de 6'sı, `v8`de 3'ü uyarı verdi; herkese açık 20 klipte 20'den 19'a indi. Orada uyarıyı çoğunlukla video modellerinin sürekli kanıtı veriyor. Bu kanıt bilerek susturulmuyor, çünkü gerçek hırsızlık da aynı görünür.

Denenip bırakılanlar: yalnız cebe giren ele bakmak (28 videoda tek uyarı susturdu) ve öteki el belirsizken de susmak (hırsızlık uyarısı kaybettirdi).

**Bilinen sınırlar**

- Kendi eşyası her zaman tanınmaz: el cebe girip çıkarken görünmezse, çok hızlı davranılırsa ya da öteki elde de bir eşya varsa program emin olamaz ve uyarır.
- Kazanç, kişinin yakından ve önden göründüğü kamerada büyüktür. Herkese açık mağaza kayıtlarında gereksiz uyarı azalmadı: eller küçük ve çoğu kez kapalı.
- Okuyucu hiç görmediği bir odada daha az emindir (elde eşya var/yok ayrımı: bilinen odada `0,91`, bilinmeyen odada `0,72–0,74` AUC). Emin olmadığında susmaz, `v7` gibi uyarır.
- Masaya bırakılıp yeniden alınan eşya, görüntüye elinde eşyayla girme ve görüntünün alt kenarında kalan belden çıkarılan eşya yine uyarı verebilir. Elde gerçekten bir eşya varsa (kablo, kâğıt, telefon) uyarı yine gelebilir.
- Kişinin hemen önündeki masadan alınıp görüntüde aynı yerde (ön kolun beşte dördünden yakında) kaybolan eşya, kendi eşyası sanılabilir. Eşya avuçta hiç görünmeden saklanırsa el boş sanılabilir. Bu kayıtlarda böyle bir kayıp olmadı.
- **Siyah-beyaz gece görüntüsünde** okuyucuya hiç sorulmaz (`colourless`): yalnız renkli görüntüden öğrendi. Orada `v7` kuralı geçerlidir. Siyah-beyaza çevrilen sekiz kayıtta iki sürüm birebir aynı uyarıları verdi (7 uyarı, 5'i kesin alarm). Gerçek gece görüşlü kamerayla denenmedi.
- Sınır değerleri bu kayıtlara bakılarak seçildi.

**Maliyet** (programın tamamı, taklit kamera, bu bilgisayar; sahne başına 16 sn, kalabalık sahneler ikişer kez; yarım görünen el kuralı bu ölçümden sonra eklendi, bakış başına 0,25 ms tutuyor)

| Sahne | `v7` bakış/sn | `v8` bakış/sn |
|---|---|---|
| 1–2 kişi | 5,0 | 5,0 |
| 3–5 kişi | 4,8–5,0 | 4,6–4,9 |
| 7 kişiye kadar | 4,8 | 4,2–4,3 |

İlk sürümde her bakışta 8 el okunuyordu ve en kalabalık sahne 3,0 bakışa kadar düşüyordu; cebe giren eli görmek için en az 3 bakış gerekir. El okuma, işlemcinin hızlı çekirdekleri için ana analizle yarıştığından beklemeyi kaldırmak yetmedi, okunan el sayısı sınırlandı. Canlı görüntü her sahnede saniyede 30 kare kaldı. İşlemci kullanımı yaklaşık yarım çekirdek arttı. Bellekte ölçüm oynaklığını aşan bir fark çıkmadı (`v7` 840–1191 MB, `v8` 652–1124 MB).

**Testler:** `test_v25_own_items.py` (36 test) ve öteki bütün testler geçti (toplam 208), hız testi de (saniyede 17,4 analiz; sınır 8).

**Canlı oynatma** (kurulumun dosyalarıyla, kayıt taklit kameradan gerçek hızda, saniyede 4,6–5,0 bakış). Aynı kayıt her oynatmada biraz farklı anlarda görülür, bu yüzden sonuç iki sürümde de oynatmadan oynatmaya değişir. Her oynatmanın bakışları bir de el kuralı kapalıyken karara bağlandı.

- **Hırsızlık:** 9 kayıt, 26 oynatma, 25'inde uyarı. İlk uyarı her oynatmada kuralla ve kuralsız aynı bakışta geldi. Uyarısız kalan oynatmada (`7cca23a4`) kuralsız da uyarı yoktu; bu kayıtta `v7` de dört başlangıç anının yalnız birinde uyarıyor. Bir oynatmada kural, ilk uyarıdan 7,7 sn sonra gelecek ikinci notu susturdu. İzi saklanan 25 oynatmadaki 28 uyarının hiçbirinde, uyarının bir saniye öncesi ile sonrası arasında o kişiye 'boş' ya da 'kendi eşyası' denmedi; yani bakış anlarının biraz kayması bu uyarıları susturmaz.
- **Kesinleşmeyen nokta:** `247ffa22` bunlardan önceki, izi tutulmayan beş oynatmanın birinde uyarısız kaldı (`v7`: dört oynatmada dört uyarı). İzi tutulan dört oynatmanın dördünde uyarı geldi. Deneme düzeneği kaydı program açıldıktan birkaç saniye sonra başlatır. Bilgisayar meşgulken kırpıntı modelinin o sırada daha yüklenmediği ve uyarının kuralsız da gelmediği bir oynatma görüldü. Sessizliğin nedeni büyük olasılıkla budur, kanıtlanmadı.
- **Gereksiz uyarı:** birer oynatmada, kendi şişesini ve kutusunu geri koyan iki kayıt (`3675d92b`, `e62d7e27`) ile boş elli iki kayıt (`7562ff50`, `d429f8c2`) uyarısız geçti; boş elli öteki iki kayıt (`ed51437a`, `61fb2d4b`) birer not verdi.
- **Oyun açıkken:** aynı bilgisayarda bir oyun çalışırken bakış sayısı saniyede 0,5–2,6'ya düştü ve `247ffa22` dört oynatmanın hiçbirinde uyarı vermedi, el kuralı kapalıyken de. Panel 3 bakışın altında **Bilgisayar yetişemiyor** yazar.

**Denenmeyenler:** kullanıcının webcam'iyle canlı deneme, gerçek Telegram gönderimi ve gerçek gece görüşlü kamera.

### Kaçan hırsızlıklar, sarı notlar, ikinci kontrol ve tespit sınavı (2026-12-30, `v2.5.0`)

28 Aralık'taki hızlandırma, masa kamerasındaki 12 hırsızlık kaydında yakalananı 12'den 6'ya indirmişti. Testlerin hepsi geçtiği için fark edilmemişti: hiçbiri gerçek görüntüde hırsızlığın yakalanıp yakalanmadığına bakmıyordu.

**Bulunanlar ve yapılanlar**

- **Seyrek bakan hırsızlık modeli:** `shoplifting_model` bakılan anların `%85`'i yerine `%29`'unda çalışıyor, kişi "kendi eşyası" sayılınca tamamen kapanıyordu. Şimdi yine `%86` (`crop_look_due`).
- **Hızlı INT8 ağları** 24 hırsızlığın 22'sini, öncekiler 24'ünü yakaladı. Artık kapalı gelir (`GHOST_ENABLE_INT8=1` açar).
- **Her kameraya saniyede 5 bakış** (`look_due`, `looked`): saniyede 12 resim veren kameraya 4, 6 resim verene 3 kez bakılıyordu; birden çok kamerada en çok 3,3 kez.
- **Kasa bölgesi çizili kamera:** biri kasada 4 sn durunca o kameranın her resminde hata oluşuyor, orada kimse incelenmiyordu (28 Aralık'tan beri).
- **Kamera ayarı değişince ya da lisans yenilenince** program yeniden başlatılana kadar video, Telegram mesajı ve Gemini sorusu çıkmıyordu.
- **Birden çok kamerada** düşen kişi hiç tanınmıyordu. İki kamera sırayla incelenince uzaktaki kişilere yakından bakış hep aynı kameraya düşüyordu (kare sayacı ortaktı; şimdi her kameranınki ayrı). Bir kameradaki uyarı, öbür kameranın canlı görüntüsünde aynı numaralı başka birini işaretliyordu. Aynı adı taşıyan iki kamera (biri silinip yenisi eklenince olabiliyordu) tek kamera sanılıyor, kişileri, bölgeleri ve gizlilik maskeleri karışıyordu; ikincinin adına artık "(2)" eklenir.
- **El cepte kalıyor (`hand_stays`):** el en az 3 sn cepte ya da çantada kalır ve iki model hırsızlığa yakın durursa sarı not çıkar. Eşyanın kişinin kendisinin olup olmadığına iskelet değil, el okuyucusu karar verir.
- **Eşya saklandıktan sonra gelen uyarı:** uyarı, eşya cebe girdikten 3 sn sonra gelebilir. El okuyucusu yalnız son 2 sn'ye baktığı için bir hırsızlığı her oynatmada "eli boş" diye susturuyordu. Şimdi elde son 4 sn içinde açıkça eşya görüldüyse el boş sayılmaz (`RUN_SEC`).
- **Aynı cebe dönen eşya:** çıktığı yerden bir ön kol boyuna kadar uzakta kaybolursa kişinin kendisinin sayılır (`BACK`; önceden beşte dördü).
- **El okuyucusu** aynı resme, yanında hangi resimlerin okunduğuna göre farklı cevap veriyordu (fark `0,14`'e kadar). Artık her el tek başına okunur, karar bilgisayarın hızına bağlı değildir. Bir eli belirsiz olan kişiye artık "eli boş" denmez.
- **Sarı notlar telefona da gelir:** sessiz mesaj olarak, yalnız yetkili kişiye. Yeme içme artık telefonu çaldırmaz.
- **İkinci kontrol (Gemini):** cevap geldiğinde olay başına ortalama soru `3,1–3,5`'ten `2,1`'e indi. Cevap gelmezse güçlü olay sarı not olarak kalır.
- **Yüzler:** ikinci kontrole giden resimlerde yüz yerine bütün baş kapatılır. Yüzü bulunabilen 322 resmin 295'inde eski bant yüzü tam örtmüyordu; bakılan kayıtlarda yeni kapatmadan sonra görünen yüz kalmadı.

**Tespit sınavı** (`scripts/theft_exam.py`, kurulum dosyasından önce kendiliğinden çalışır; Gemini cevap vermez, video yapay zekâsı kapalıdır). Hırsızlıklar ve kendi eşyaları ikişer kez oynatılır; ikincisinde bakışlar 0,1 sn kaydırılır, uzaktaki kişilere yakından bakış da öteki karelere düşer. Aynı kayıt her oynatmada aynı sonucu verir. 31 Aralık'a kadar öyle değildi: kare sayacı kayıttan kayda sürdüğü için bir hırsızlık bir sınavda yakalanıyor, ötekinde kaçıyordu.

| Kayıtlar | Oynatma | Uyarı | Kesin alarm |
|---|---:|---:|---:|
| Masa kamerası, 14 hırsızlık | 28 | 28 | 3 |
| Mağaza, 12 hırsızlık (herkese açık) | 24 | 24 | 20 |
| Kendi eşyasını geri koyan 4 kayıt (sessiz kalmalı) | 8 | 2 | 0 |
| Olağan 44 kayıt (sessiz kalmalı) | 44 | 12 | 1 |

İlk tam sınavda 52 hırsızlık oynatmasının 3'ü kaçmıştı (`4cc909c6` bir, `1b68fd09` iki kez). Üçü de üstteki üç kuralla düzeldi: `hand_stays` artık iskeletin "kendi eşyası" tahminini beklemiyor, elde eşya 4 sn hatırlanıyor.

Aynı masa kayıtları sınavdan ayrı olarak beş bakış düzeninde de oynatıldı (+0, +0,06, +0,10, +0,13 sn ve saniyede 4 bakış; video yapay zekâsının önceden alınmış cevaplarıyla, son iki kural değişikliğinden önceki kodla): 70 hırsızlık oynatmasının 69'unda uyarı geldi, kaçan `4cc909c6` +0,10 sınavda son kodla yakalandı. Kendi eşyası son kodla 20 oynatmanın 20'sinde sessiz kaldı; video yapay zekâsı kapalıyken üstteki tablodaki kadar uyarı verir.

31 Aralık'ta yakından bakışın düştüğü kareler tersine çevrilip masa kayıtları son kodla bir kez daha oynatıldı: 28 hırsızlık oynatmasının 28'inde uyarı geldi, kendi eşyası 8 oynatmanın 2'sinde sarı not verdi.

**Bilinen sınırlar**

- Sınır değerleri bu kayıtlara bakılarak seçildi; sonuçlar bağımsız bir ölçüm değildir. Yeni bir mağazada ve kamera açısında daha az yakalanabilir. Bu yüzden kurulumda her kameranın önünde 10 saklama denenir (Sistem durumu → Kamera denemesi).
- Masa kamerasındaki uyarıların çoğu sarı nottur: personel videoya bakıp karar verir.
- Canlı kamerada hangi anlara bakıldığı şansa bağlıdır ve sonuç buna göre değişir; sınav yalnız iki bakış düzenini dener. Kendi eşyası her bakış düzeninde sessiz kalmaz: iki elden biri kısa süre görünürse ya da belirsizse program yine sarı not verir. Bu sınır gevşetilmedi, çünkü o zaman kayıtlardaki hırsızlıklar da susuyor.
- Kişinin hemen önündeki masadan alınıp görüntüde aynı yerde (bir ön kol boyundan yakında) kaybolan eşya, kendi eşyası sanılabilir.
- Mağaza hırsızlıkları herkese açık bir kümedendir ve modellerin eğitiminde de kullanıldı: o satır bağımsız bir sonuç değildir.
- İkinci kontrole izin verilmezse biraz daha az uyarı kesin alarm olur: 30 Aralık ölçümünde aynı 52 hırsızlık oynatmasının 23'ü yerine 20'si.

**Testler (31 Aralık):** motorun 396 testinden 395'i, merkez sunucunun 27 testinin hepsi geçti. Geçmeyen, iki kameralı hız testidir: oyun açık ve belleği dolu bilgisayarda kamera başına saniyede 9,4–10,7 kare verdi, sınır 10. Aynı saatte sırayla ölçülen önceki günün motoru 6,8–12,5 verdi, yani yavaşlatan yeni kod değil. Boş bilgisayarda (30 Aralık) tek kamerada saniyede 17,0 analiz (sınır 8) ve 33,9 kare canlı görüntü ölçüldü.

### Kişi kameradan uzaktayken (2026-12-30, `v2.5.0`)

Sınavdaki kişilerin hepsi kameraya yakındır. Uzaklık ayrı ölçüldü; Gemini cevap vermedi, video yapay zekâsı kapalıydı.

| Görüntü | Sonuç |
|---|---|
| Tavan kamerası (704×576), 28 hırsızlık | 24'ünde uyarı (19 kesin); kalan 4'ü yalnız Gemini'ye soruldu |
| Aynı kamerada kişinin boyu, resmin yüksekliğine göre | `%25`'ten kısa 4/4, `%25–30` 10/12, `%30–40` 6/7, `%40`'tan uzun 4/5 |
| Sınavın 6 mağaza hırsızlığı 2 kat küçültülünce (boy `%31–38`) | 5'inde uyarı (2 kesin) |
| 3 kat küçültülünce (boy `%20–26`) | 6'sında uyarı (2 kesin) |
| Modellerin hiç görmediği altı mağaza kamerası (320×240), 11 hırsızlık | 10'unda uyarı (8 kesin) |

- İlk dört satırdaki kayıtlar modellerin eğitiminde de kullanıldı. Bağımsız olan yalnız son satırdır.
- Altı yeni kamerada hırsızlık dışında da çok uyarı geldi: 480 saniyede 18 sarı not ve 22 kesin alarm. Uzak ve küçük görüntüde ikinci kontrolün açık olması bu yüzden önemlidir.
- Boyu resmin `%20`'sinden kısa kişi bulunamıyor. Kamera kişiyi en az resmin üçte biri kadar göstermelidir.

---

## 2. Çıkarım Hızı ve Gecikme Ölçümleri

Otomatik test (`ai_engine/test_v21_fast_rule.py`, saniyede 35 görüntü veren sahte kamera) ile ölçülen CPU performansı:

| Metrik | Hedef | Ölçülen (CPU, OpenVINO 320px) |
| --- | ---: | ---: |
| Canlı Önizleme FPS | `>= 15 FPS` | **33,9 FPS** (gelen görüntülerin hepsi) |
| Yapay Zekâ Analiz FPS | `>= 8 FPS` | **17,0 FPS** (testte sınır kaldırılır; program kamera başına 5 kez bakar) |
| Tek Ağ Çıkarım Gecikmesi | `< 120 ms` | **19–26 ms** |
| C++17 AVX2 IoU 40×40 (`ghost_native_core.dll`) | Python'dan hızlı | **0,031 ms** (Python'a göre ~98× hızlı) |
| ZeroMQ Yerel Olay İletimi | `< 2 ms` | **0,36 ms** |

---

## 3. KVKK Veri Saklama, Gizlilik ve Silme Doğrulaması

2026-12-30 ve 31'de (`v2.5.0`) baştan geçirildi. Dosya adı verilmeyen satırların testi `ai_engine/test_v26_kvkk.py` içindedir. Korumalardan 16'sı denemek için tek tek bozuldu; testler 16'sını da fark etti.

| Kontrol | Doğrulanan Sonuç |
| --- | --- |
| Kayıtlarda ve gönderilen resimlerde baş kapatma (`test_v26_private_pictures.py` de) | Herkesin başı videonun ilk karesinden son karesine kadar kapalıdır. Kapatma başarısız olursa video yazılmaz |
| Yüz yakın çekimi (`test_v21_product.py`) | Hiç üretilmez |
| Gizlilik maskesi | Çizilen alan canlı görüntüde, kayıtta ve gönderilen her resimde siyahtır; orada kimse izlenmez |
| Saklama süresi | Onaylanmayan uyarı 2 gün, "Doğru" denen 180 gün (ikisi de ayarlanır), deneme videosu 24 saat, bildirilen kaçan hırsızlık 1 yıl. Elle "sakla" denen kanıt kendiliğinden silinmez |
| Silme | Silinen uyarının videosu, resimleri, vaka kaydı, eğitim kopyası, sunucudaki kopyası ve veri tabanındaki artığı kalmaz |
| Programı kaldırma | Kayıtların da silinip silinmeyeceği sorulur. "Hayır" denirse ya da kaldırma sessizse hiçbir şey silinmez (ayrı bir deneme kurulumunda denendi) |
| Eğitim kopyaları | Yalnız sahibi açarsa tutulur, 90 gün sonra silinir. Eski sürümlerin bıraktıkları 30 gün sonra silinir |
| İkinci kontrol (Google Gemini) | Sahibi "evet" demeden hiçbir resim gitmez; kimin ne zaman izin verdiği yazılır |
| Telegram | İstenirse yalnız yazı gider, video gitmez |
| E-posta uyarısı (`test_zone_rules.py`) | Yalnız yazı gider, resim mağazada kalır |
| Reklam ağı | İzin verilmeden ona bağlanılmaz; sayfalar internetten hiçbir şey yüklemez |
| Panele internetten erişim | Kapalıdır; güncelleme eski kurulumlarda da kapatır. Yalnız kendi Cloudflare tünelinin anahtarını giren mağazada açılır, o zaman da yolda kopya kalmaz (`Cache-Control: private`) |
| Mağaza bilgisayarında açılan yabancı site | Paneli kendi adıyla isteyip içeri giremez (`403`), giriş çerezi alamaz |
| Panel ve kasa girişi | Şifre açıkken girişsiz görüntü, uyarı ve ayar açılmaz (`401`); personel hesabı ayar değiştiremez, silemez, kanıt indiremez (`403`) |
| Unutulan yönetici şifresi | Yalnız kayıt klasörüne yazabilen Windows yöneticisi sıfırlayabilir; işlem kaydına geçer |
| Şifreler ve anahtarlar (`test_v21_product.py` de) | Kamera, Telegram, e-posta, tünel, lisans ve sunucu anahtarları `settings.json` içinde Windows ile şifrelidir (DPAPI); günlükte açık yazılmaz |
| Yedekler | Parolayla şifrelidir; en çok 10 tane ve 30 gün tutulur |
| Kayıt klasörü | Yalnız program ve Windows yöneticileri açabilir |
| İşlem kaydı (`test_v23_platform.py` de) | Karar, silme, indirme, ayar ve video izleme; kullanıcı ve saatle, 2 yıl |
| Merkez sunucuya giden hat (`test_v26_private_pictures.py`) | Şifrelidir; sunucu kendini kanıtlayamazsa ona resim gönderilmez, emirleri dinlenmez |
| Merkez sunucudaki kayıtlar (`central_hub/test_hub.py`, `test_kur.py`) | AES-256-GCM ile şifrelidir; videolar en geç 30 günde silinir |
| Çoklu mağaza yönetimi (`test_v23_platform.py`) | Yalnız sağlık ve ayar bilgisi taşınır (`video_transport == "local_only"`) |

**Denenmeyenler:** kurulu Windows hizmetinin kayıt klasörünü kapatması (komut taklit edildi), sunucu kurulumunun gerçek bir Ubuntu'da çalışması (taklit bir sunucuda denendi), gerçek Telegram ve gerçek reklam ağı. Belgeleri (`docs/*.html`) bir hukukçu okumadı.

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
| Cebe koyma anı, elin boş olup olmadığı, titreyen iskelet, akışın iskeleti taşıması, "ürün kayboldu", anında öğrenen Doğru/Yanlış kararı, H.264 klip, yalnız video gönderen Telegram, aynalama, bölge silme | **Tam Otomatik** (Telegram sahte sunucuyla) | `ai_engine/test_v24_live_feedback.py` | Gerçek kamera karşısında cebe koyma denemesi ve gerçek Telegram gönderimi |
| Elde ne var (boş, eşya, görünmüyor, kumaş), eşya nereden geldi, kendi eşyasına ve boş ele sessizlik, şüphede uyarı, siyah-beyaz görüntü, okuma hatası | **Tam Otomatik** | `ai_engine/test_v25_own_items.py` | Gerçek kamera karşısında bir kendi eşyasıyla, bir de raftan alınan eşyayla deneme |
| Hırsızlık modelinin bakış sıklığı, kasa bölgesi, çok kamera, olay başına tek soru, cevapsız kalan olay, sarı notun telefona gitmesi, yeme içme, kamera değişince sürme, sınavın kalma kuralı | **Tam Otomatik** (Gemini ve Telegram taklit edilir) | `ai_engine/test_v26_every_theft.py` | Gerçek mağazada kamera başına 10 saklama denemesi |
| İkinci kontrole giden resimlerde baş kapatma, merkez sunucuya şifreli hat, sahte sunucuyu reddetme | **Tam Otomatik** | `ai_engine/test_v26_private_pictures.py`, `central_hub/test_hub.py` | Güncellenmiş gerçek sunucuyla bağlantı |
| Gizlilik (KVKK): saklama süreleri, silme, baş kapatma, gizlilik maskesi, izinler, panel ve kasa şifresi, yedekler, ayar şifreleme, belgeler, lisans listesi; programın gerçek açılışıyla | **Tam Otomatik** | `ai_engine/test_v26_kvkk.py` | Kurulu Windows hizmetinin kayıt klasörünü kapatması |
| Lisans iptali: imzalı cevap, sahte ya da yarım cevabın hiçbir şeyi değiştirmemesi, bir gün bekleme, iptalin geri alınması, başka lisans, sunucu panelindeki "İptal Et" düğmesi. Denemek için kod 15 yerinden tek tek bozuldu; testler 15'ini de fark etti | **Tam Otomatik** (site taklit edilir) | `ai_engine/test_v26_licence.py`, `odeme_testi/odeme.test.js` | Yayındaki site ve gerçek VDS ile iptal |
| Yeni bilgisayarda açılma: Microsoft Visual C++ bileşeni eksikse ya da kurulumdakinden (14.44) eskiyse kurulum onu getirir, tamsa hiçbir şey yapmaz. Programın, Python paketlerinin ve klip yapay zekâsının 323 dosyasının istediği bütün işlevler bu sürümde var; ağlar ve klip yapay zekâsı onunla çalıştırıldı | **Tam Otomatik** (kurulum satırları ve sürüm), kurulum adımı küçük bir deneme kurulumuyla sekiz durumda denendi | `ai_engine/test_v23_platform.py` | Bileşenin hiç olmadığı gerçek bir Windows'ta kurulum |
| Merkez sunucu: şifreli hat ve kayıt, 30 günlük silme, kurulum ve geri alma | **Tam Otomatik** (taklit sunucuda) | `central_hub/test_hub.py`, `central_hub/test_kur.py` | Gerçek VDS'te tek komutla kurulum |
| Kamera denemesi sayfası (Sistem durumu) | **Tam Otomatik** | `ai_engine/test_v26_camera_trial.py` | Her kameranın önünde deneme yapmak |
| Etiketli 74 kayıtla tespit sınavı: eskiden yakalanan bir hırsızlık kaçarsa kurulum dosyası üretilmez | **Otomatik**, kayıtlar bilgisayardaysa (`TESPIT-SINAVI`; depoda yoktur) | `scripts/theft_exam.py` | Yeni kamera açıları ve mağazalar |
| Mobil 4G/5G Uzaktan Erişim & Telegram Bildirimi | Yapılandırma, QR URL, Tunnel başlatma & API eşleştirme otomatik (Flutter uygulaması 2026-12-19'da kaldırıldı; bildirimler Telegram üzerinden; tünel 2.5.0'dan beri yalnız kendi Cloudflare anahtarını giren mağazada açılır) | `ai_engine/mobile_bridge.py`, `ai_engine/telegram_bot.py` | Gerçek telefonda 4G/5G üzerinden Telegram bildirimi ve canlı klip oynatma saha testi |
