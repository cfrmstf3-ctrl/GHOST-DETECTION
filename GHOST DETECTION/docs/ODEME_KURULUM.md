# Ödeme: deneme ve kurulum

Site TL ile satar. Ödemeyi iyzico alır, lisans anahtarını sitenin kendi kodu (`docs/api`, Vercel'de çalışır) üretir ve e-postayla gönderir. Satış kapalı gelir; aşağıdaki adımlar bitince açılır.

## 1. Bilgisayarınızda deneyin

Hesap, anahtar ve para gerekmez. Depo klasöründe:

```powershell
node odeme_testi/deneme.js
```

- Dükkân: `http://localhost:4242/#fiyatlandirma`. Bir paket seçin, formu doldurun, taklit ödeme sayfasında "Öde", "Kart reddedilsin" ya da "Ödeme incelemeye alınsın" deyin.
- Gönderilen e-postalar: `http://localhost:4242/postalar`
- Denemede çıkan anahtar programda çalışmaz.

**iyzico'nun kendi deneme sayfasıyla:**

1. `https://sandbox-merchant.iyzipay.com/auth/register` adresinde ücretsiz deneme hesabı açın.
2. Ayarlar → Firma Ayarları → API Anahtarları bölümündeki iki anahtarı `http://localhost:4242/anahtarlar` sayfasına yapıştırın. Program kapanınca silinirler.
3. Yeniden satın alın. Deneme kartı `5528 7900 0000 0008`, ileri bir tarih, CVV `123`, SMS kodu `283126` (olmazsa `123456`). Yetersiz bakiye için `5526 0800 0000 0006`.

Bu üç adım henüz gerçek deneme anahtarıyla yapılmadı. iyzico dönüş adresi için https isterse `GHOST_SITE_URL` ortam değişkenine bu bilgisayara açılan https'li bir tünel adresi verin.

## 2. Hesapları açın, ayarları girin

Vercel projesinde **Settings → Environment Variables**:

| Ayar | Nereden gelir |
| --- | --- |
| `IYZICO_API_KEY`, `IYZICO_SECRET_KEY` | iyzico üye iş yeri paneli → Ayarlar → Firma Ayarları → API Anahtarları |
| `KV_REST_API_URL`, `KV_REST_API_TOKEN` | Vercel projesinde Storage → Upstash for Redis. Projeye bağlayınca kendiliğinden yazılır. Siparişler burada şifreli durur. |
| `RESEND_API_KEY`, `GHOST_MAIL_FROM` | Resend hesabı ve doğrulanmış kendi alan adınız. Örnek gönderen: `Ghost Detection Pro <lisans@alanadiniz.com>` |
| `GHOST_LICENSE_PRIVATE_KEY_HEX` | Lisansları imzalayan gizli anahtar (64 karakter). Depoya koymayın, kaybetmeyin: değişirse eski siparişler açılamaz. |
| `GHOST_REVOKED_LICENSE_IDS` | İade edilen lisansların numaraları, virgülle ayrılır (5. bölüm) |

İsteğe bağlı:

| Ayar | Ne işe yarar |
| --- | --- |
| `PARASUT_COMPANY_ID`, `PARASUT_CLIENT_ID`, `PARASUT_CLIENT_SECRET`, `PARASUT_USERNAME`, `PARASUT_PASSWORD` | Her satışta Paraşüt'te fatura taslağı açar |
| `BIZIMHESAP_FIRM_ID`, `BIZIMHESAP_API_KEY` | Aynısını BizimHesap'ta yapar |
| `GHOST_RENEWALS_JSON` | Lisansı elle uzatır. Örnek: `{"GHOST-AAAA-BBBB-CCCC": {"tier": "PRO", "duration_days": 365, "max_cameras": 8}}`. Program yeni anahtarı son 14 günde kendisi alır. Kayıt durdukça lisans her dönemin sonunda yeniden uzar. |
| `GHOST_DEFENDER_COUPON_SECRET` | Lisans e-postasındaki Ghost Defender kuponunun gizli anahtarı. Ghost Defender sunucusundakiyle aynı olmalı. |
| `GHOST_BUNDLE_CHECK_KEY` | Ghost Defender sunucusunun `POST /api/bundle/check-email` isteğine `X-Ghost-Bundle-Key` başlığıyla eklediği uzun, rastgele metin. Yoksa kimseye yanıt verilmez. |

iyzico panelinde ayrıca Ayarlar → Firma Ayarları → **İşyeri Bildirimleri** bölümüne şu adresi yazıp "Ödeme bildirimlerini gönder" seçeneğini açın:

```text
https://ghost-detection-pro.vercel.app/api/webhook/iyzico
```

Alıcı ödedikten sonra tarayıcısını kapatırsa ya da e-posta o an gönderilemezse lisans bu bildirim sayesinde yine gider.

## 3. Satışı açın

1. `docs/satici.js` dosyasına satıcı bilgilerini yazın. İnternetten satışta bunların sitede görünmesi zorunludur.
2. `docs/satis.html` ve `docs/gizlilik.html` metinlerini bir avukata okutun. Sözleşme metni değişirse sayfadaki tarihi ve `satici.js` içindeki `SOZLESME_TARIHI` değerini birlikte yenileyin.
3. `https://ghost-detection-pro.vercel.app/api/plans` sayfasında `providers` bölümüne bakın. `stripe_ready` ve `invoicing_ready` dışındakilerin hepsi `true` olmalı; `seller_ready` son adımda `true` olur.
4. `satici.js` içinde `satisAcik: true` yapıp siteyi yayınlayın.
5. En ucuz paketi kendi kartınızla alın, gelen anahtarı programa girin, sonra parayı iyzico panelinden iade edin.

Eksik bir ayar varken site ödeme almaz. Deneme anahtarları canlı sitede, gerçek anahtarlar denemede çalışmaz.

## 4. Satış olunca

Her satışta size bir e-posta gelir: alıcının fatura bilgileri, tutar, ödeme numarası, lisans anahtarı.

- **"Fatura: siz keseceksiniz"** yazıyorsa e-Arşiv faturayı 7 gün içinde siz kesin. Paraşüt ya da BizimHesap kuruluysa orada açılan taslağı siz resmîleştirin.
- **"iyzico bir ödemeyi inceliyor":** bekleyin, sonuç gelince lisans kendiliğinden gider.
- **"Ödeme alındı, lisans henüz verilemedi":** yarım saat içinde satış e-postası gelmezse anahtarı siz verin.
- **"Ödeme siparişle eşleşmedi, lisans verilmedi":** ödemeye iyzico panelinden bakın, sonra anahtarı verin ya da parayı iade edin.

Alıcı anahtarı panelde **Ayarlar → Lisans gir** düğmesiyle girer.

## 5. İade

1. Parayı iyzico panelinden iade edin.
2. Anahtardaki altı karakterlik numarayı bulun. Örnek: `GP2-PRO-20270131-08C-A530E3-…` anahtarında numara `A530E3`.
3. Numarayı şu iki yerden birinde iptal edin:
   - **Site:** Vercel'de `GHOST_REVOKED_LICENSE_IDS` ayarına ekleyin ve siteyi yeniden yayınlayın.
   - **Sunucu paneli:** Lisanslar bölümünde numarayı "Mevcut Lisans ID / Anahtar" kutusuna yazıp kaydedin, sonra listede **İptal Et**'e basın. Bunun için sunucuda `GHOST_LICENSE_PRIVATE_KEY_HEX` ayarı girilmiş olmalı.

Gerisi kendiliğinden olur:

- Mağazadaki program satıcıya günde bir kez sorar. İptali öğrenince panelde ve Telegram'da haber verir, bir gün sonra kameraları izlemeyi bırakır. Kayıtlar silinmez.
- **Yanlış numara yazdıysanız** iptali koyduğunuz yerde geri alın. Program durmuşsa en geç bir saat içinde kendisi yeniden başlar; paneldeki **Yeniden kontrol et** düğmesi beklemeden sorar.
- Mağaza başka bir geçerli anahtar girerse program hemen çalışır.
- İnternet yoksa ya da yanıt gelmezse hiçbir şey değişmez. Hiç internete bağlanmayan bilgisayar iptali öğrenemez; 2.5.0'dan eski sürümler sormaz.

## 6. Dolarla satış (kapalı)

Stripe, Türkiye'deki işletmelere hesap açmıyor ([ülke listesi](https://stripe.com/global)). Desteklenen bir ülkede şirketiniz olursa:

1. `STRIPE_SECRET_KEY` ve `STRIPE_WEBHOOK_SECRET` ayarlarını girin. Bildirim adresi `https://ghost-detection-pro.vercel.app/api/webhook/stripe`; olaylar `checkout.session.completed`, `checkout.session.async_payment_succeeded` ve `invoice.paid`.
2. `satici.js` içinde `dolarIleSatis: true` yapın. Sözleşmedeki ve gizlilik metnindeki dolar cümleleri kendiliğinden görünür.
3. Aylık ve yıllık paketler dolarla kendiliğinden yenilenir. Her yenilemede yeni anahtar e-postayla gider, mağaza onu programa girer. İptali Stripe panelinden siz yaparsınız.
4. Yurt dışına satışın KDV'sini mali müşavirinize sorun; bu faturaları siz kesersiniz.

## 7. Testler

```powershell
node --test odeme_testi/odeme.test.js
```

Taklit iyzico, Stripe, e-posta ve sipariş defteriyle bütün akışı dener. GitHub'da her değişiklikte kendiliğinden çalışır.
