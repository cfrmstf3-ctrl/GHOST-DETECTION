# Pilot Veri Toplama Rehberi

Amaç, mağazanın **kendi kamerasından** model eğitimine yetecek etiketli veriyi 4–8 haftada toplamaktır. Herkese açık veri setleri tükendi; şu anki doğruluğun sınırı model değil, bu veridir. Ölçüm ayrıntıları için bkz. `night_trainer/fusion_hedef_90_5_report.json`.

## 1. Kurulum Günü (Geliştirici)

1. İmzalar tamam mı?
   - [PILOT_PROTOKOLU.md](PILOT_PROTOKOLU.md)
   - [PILOT_KVKK_EK_AYDINLATMA.md](PILOT_KVKK_EK_AYDINLATMA.md) asıldı ve çalışan tutanağı imzalandı.
2. Yazılımı kur. Kurulum sihirbazında kameraları ekle. Raf/bölge çizimi isteğe bağlıdır, ama kasa ve çıkış bölgesini çizmek yanlış alarmı azaltır.
3. *Ayarlar → Gizlilik* bölümünde baş kapatma açık kalsın (varsayılan). Eğitim paketi alınacaksa **Eğitim için kopya sakla** seçeneğini mağaza sahibi açar; kapalıyken paket boş gelir.
4. Her kameranın akışının en az **15 FPS**, tercihen **25 FPS** olduğunu kontrol et. Panelde kamera FPS'i görünür, düşük FPS el hareketini bulanıklaştırır.
5. Kameraların açısını not al: yükseklik, rafa uzaklık. Elleri ve rafları gören kameralar en değerli verilerdir.
6. Personele 10 dakikalık kısa bir eğitim ver: [../PERSONEL_MUDAHALE_REHBERI.html](../PERSONEL_MUDAHALE_REHBERI.html) ve aşağıdaki 2. bölüm.

## 2. Her Gün (Mağaza Personeli) — En Önemli Kısım

Her uyarıda, panelde veya Telegram'da **mutlaka bir düğmeye bas.**

| Ne gördün? | Bas | Neden önemli |
| --- | --- | --- |
| Gerçekten ürün saklanıyor veya cebe/çantaya konuyor | **Doğru** | Gerçek hırsızlık örneği |
| Normal hareket (telefon, cüzdan, ürüne bakma, sepete koyma) | **Yanlış**, sebebi de seç | Yanlış alarmı azaltmanın tek yolu |
| Emin değilim | Hiçbir şey basma | Belirsiz örnek eğitimi bozar |

**Sistem bir hırsızlığı kaçırdıysa:** panelde *Kaçırılan olay bildir*'e kamera adını ve yaklaşık saati yaz. Bunlar en değerli örneklerdir.

> **Uyarı:** uyarı tek başına suç kanıtı değildir. Müşteriye yaklaşmadan önce görüntüyü kendin izle.

## 3. Sahnelenmiş Senaryolar (Hafta 1–2, toplam 2–3 saat)

- Önce her gönüllüden [GONULLU_ACIK_RIZA_FORMU.md](GONULLU_ACIK_RIZA_FORMU.md) formunu al.
- Mağaza kapalıyken veya sakin saatte çek.
- Hedef: **her kamera için en az 30 hırsızlık + 30 "hırsızlığa benzeyen normal" hareket.**

**Hırsızlık hareketleri (etiket: Doğru):**
- ürünü raftan alıp ceket cebine / pantolon cebine / çantaya / koltuk altına / kıyafetin içine koymak;
- iki kişi: biri dikkat dağıtırken diğerinin saklaması;
- ürünü sepette tutup sonra çantaya aktarmak.

**Zor normal hareketler (etiket: Yanlış):**
- telefonu veya cüzdanı cepten çıkarıp geri koymak;
- ürünü alıp inceleyip rafa geri bırakmak;
- ürünü kendi bez çantasına ama **kasada ödedikten sonra** koymak;
- eldiven veya mont düzeltmek, elleri cebe sokup beklemek;
- çocuk taşımak, sepeti yere koymak.

**Çeşitlilik çok önemli:**
- farklı kişiler, kıyafetler (mont, kapüşon, kısa kollu), çanta türleri;
- kameraya dönük ve sırtı dönük;
- kalabalık ve boş mağaza.

**Doğal görünmesi için:** her senaryoda kişi 10–20 saniye normal alışveriş yapsın, hareketi yapsın, sonra 5–10 saniye yürümeye devam etsin.

**Etiketleme:**
- Uyarı gelirse: Doğru veya Yanlış.
- Uyarı gelmezse: hırsızlık senaryolarını *Kaçırılan olay* olarak saatini yazarak bildir.

Çekimleri bir kâğıda tablo hâlinde de not et: saat, kamera, kişi, senaryo, hırsızlık mı/normal mi. Kaçırılan olayları bulmak için bu liste şart.

## 4. Her Hafta (Mağaza Yöneticisi + Geliştirici)

1. Yönetim paneli → **Eğitim paketini indir.** Dosya adı `ghost_egitim_paketi_YYYYMMDD_HHMM.zip` şeklinde.
2. Paketi şifreli USB bellekle elden teslim et. E-postayla veya herkese açık bulut bağlantısıyla gönderme.
3. Geliştirici, paketi şifreli diskte saklar ve bir teslim tutanağı tutar: tarih, olay sayısı, kimden alındığı.

> **Not:** kliplerde ve resimlerde başlar kapatılır, ama arada bir yüz açık kalabilir. Paketi bu yüzden kişisel veri gibi koru.

## 5. Ne Kadar Veri Yeter?

| Hedef | Neden |
| --- | --- |
| En az **100 onaylı hırsızlık** (sahnelenmiş dahil) | Mevcut test setinde sadece 21 hırsızlık klibi var |
| En az **300 yanlış alarm** etiketi | Yanlış alarm oranını %5'in altına indirmek için asıl veri |
| En az **2 hafta** normal işleyiş | Mağazanın olağan hareket çeşitliliği |
| Her kamera açısından örnek | Model kamera açısına duyarlı |

## 6. Geliştirici Tarafı: Paket Gelince

1. Paketleri `night_trainer/cache` düzenine aktar: video → iskelet + kişi tüpü + tablo özellikleri. Bunun için `ingest_ucf_segments.py`'deki `MediaExtractor` akışı kullanılır.
2. **Test için ayrılacak kamera veya günleri baştan belirle.** Örneğin son haftanın tamamı hiç eğitimde kullanılmasın. Aynı günün klipleri hem eğitime hem teste girerse sonuç iyimser çıkar.
3. `extract_fusion_features.py` ile özellikleri çıkar. `fusion_experiments.py` ile, kaynak videoya göre gruplu çapraz doğrulamayla modeli seç.
4. Yalnızca ayrılan test verisinde **üretim modelinden daha iyiyse** terfi ettir. Ölçümü yanlış alarm ≤ %5 noktasındaki yakalama oranıyla yap.
5. Mağazaya kısa bir sonuç raporu ver: önce/sonra yakalama ve yanlış alarm oranı.
6. Eğitimde kullanılan paketleri protokoldeki süreye göre sil ve silme tarihini kaydet.
