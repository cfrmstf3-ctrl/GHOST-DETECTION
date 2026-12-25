# Ghost Detection Pro — Ödeme Altyapısı Kurulum Rehberi (iyzico + Stripe)

Web sitesindeki (`https://ghost-detection-pro.vercel.app/#fiyatlandirma`) ödeme ve otomatik `GP2-` Ed25519 lisans anahtarı üretimi **Vercel Serverless Functions (`docs/api/`)** üzerinde çalışır; ek sunucu gerekmez.

## 1. Vercel Ortam Değişkenleri (Environment Variables)

Vercel Projenizde (**Settings → Environment Variables**) aşağıdaki anahtarları tanımlayın:

### Türkiye TL Ödemeleri (iyzico)
| Değişken | Açıklama |
| --- | --- |
| `IYZICO_API_KEY` | iyzico Merchant Panel API anahtarınız |
| `IYZICO_SECRET_KEY` | iyzico Merchant Panel Secret anahtarınız |
| `IYZICO_BASE_URL` | Test için `https://sandbox-api.iyzipay.com`, canlı için `https://api.iyzipay.com` |

### Uluslararası Ödemeler (Stripe)
| Değişken | Açıklama |
| --- | --- |
| `STRIPE_SECRET_KEY` | `sk_test_...` veya canlı `sk_live_...` |
| `STRIPE_WEBHOOK_SECRET` | Stripe Dashboard → Webhooks → `https://ghost-detection-pro.vercel.app/api/webhook/stripe` için `whsec_...` |

### Otomatik Ed25519 Lisans İmzalama & E-Posta Teslimatı
| Değişken | Açıklama |
| --- | --- |
| `GHOST_LICENSE_PRIVATE_KEY_HEX` | 64 karakterlik (32 byte) Ed25519 özel anahtarınız (`ai_engine/license_manager.py` içindeki `GP2_BILLING_PUBLIC_KEY_HEX` ile eşleşen). **Asla Git deposuna koymayın!** |
| `RESEND_API_KEY` | Resend API anahtarı (`re_...`) — ödeme sonrası müşteriye otomatik `GP2-` lisans e-postası gönderir |
| `GHOST_MAIL_FROM` | Gönderen adresi (örn. `Ghost Detection Pro <lisans@alanadiniz.com>`) |

### Otomatik e-Fatura / e-Arşiv Entegrasyonu (Paraşüt veya BizimHesap)
Ödeme onaylandığında `docs/api/_lib/invoicing.js` otomatik olarak %20 KDV dahil satış faturası oluşturur ve fatura numarasını müşterinin lisans e-postasına ekler. İki sağlayıcıdan birini tanımlamanız yeterlidir:

- **Paraşüt:** `PARASUT_COMPANY_ID`, `PARASUT_CLIENT_ID`, `PARASUT_CLIENT_SECRET`, `PARASUT_USERNAME`, `PARASUT_PASSWORD`
- **BizimHesap:** `BIZIMHESAP_FIRM_ID`, `BIZIMHESAP_API_KEY`

### Özel Alan Adı (Domain) Bağlama
Vercel Projenizde **Settings → Domains** menüsünden kendi alan adınızı (örn. `ghostdetection.com.tr`) ekleyip DNS kayıtlarını (`A` / `CNAME`) girmeniz yeterlidir; SSL sertifikası otomatik yenilenir.

## 2. Webhook Adresleri
- **iyzico Callback:** `https://ghost-detection-pro.vercel.app/api/webhook/iyzico` *(checkout isteğinde otomatik gönderilir)*
- **Stripe Webhook:** `https://ghost-detection-pro.vercel.app/api/webhook/stripe` *(dinlenecek olaylar: `checkout.session.completed`, `invoice.paid`)*

## 3. Uygulama İçi Akış
Mağaza yöneticisi yerel panelde (`http://localhost:8080`) **Mobil & Kurulum → Lisans & Abonelik** bölümünden **Plan Yükselt / Satın Al** düğmesine bastığında, bilgisayarın `HWID` kodu web sitesine otomatik aktarılır. Ödeme tamamlandığında üretilen `GP2-...` anahtarı aynı ekrana yapıştırılarak internetsiz (offline) doğrulanıp anında etkinleştirilir.
