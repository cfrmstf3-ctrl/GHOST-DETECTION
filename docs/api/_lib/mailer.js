/**
 * E-mails through Resend: the licence to the buyer, a report to the seller.
 * Vercel settings: RESEND_API_KEY and GHOST_MAIL_FROM ("Ghost Detection Pro <lisans@alanadiniz.com>"). Without an own,
 * verified domain Resend delivers only to the address of the account holder, so both are needed.
 *
 * Resend remembers a key for 24 hours and does not send the same e-mail twice. "invalid_idempotent_request" means that
 * the e-mail with this key is already out, with slightly other words.
 */

const { SATICI, saticiSatirlari } = require("../../satici.js");
const { trialMode } = require("./license");
const { escapeHtml } = require("./page");
const { GHOST_DEFENDER_SHOP, expiryText, issueDefenderCoupon, money } = require("./plans");

const mailerReady = () => Boolean(process.env.RESEND_API_KEY && process.env.GHOST_MAIL_FROM);

async function send({ to, subject, html, key }) {
  try {
    const res = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.RESEND_API_KEY}`, "Content-Type": "application/json", "Idempotency-Key": key },
      body: JSON.stringify({ from: process.env.GHOST_MAIL_FROM, to: [to], ...(SATICI.eposta ? { reply_to: SATICI.eposta } : {}), subject, html }),
      signal: AbortSignal.timeout(10000),
    });
    const data = await res.json();
    if (res.ok || data.name === "invalid_idempotent_request") return { ok: true };
    console.error(`e-mail ${key}: ${data.message || res.status}`);
  } catch (err) {
    console.error(`e-mail ${key}: ${err.message}`);
  }
  return { ok: false };
}

/** Everything the seller has to know or do: new sales, payments that need a look. */
function tellSeller({ subject, lines, key }) {
  if (!SATICI.eposta) return Promise.resolve({ ok: trialMode() });
  return send({ to: SATICI.eposta, subject, html: lines.filter(Boolean).map((line) => `<p style="margin:4px 0">${escapeHtml(line)}</p>`).join(""), key });
}

function defenderBox(licenseId) {
  const coupon = issueDefenderCoupon(licenseId);
  if (!coupon) return "";
  const link = `${GHOST_DEFENDER_SHOP}/?coupon=${encodeURIComponent(coupon)}#fiyatlandirma`;
  return `
      <div style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.40);border-radius:12px;padding:15px;font-size:13.5px;color:#ecfdf5;margin-bottom:18px;">
        Ghost Detection aldığınız için <strong>Ghost Defender</strong> size <strong>%50 indirimli</strong>.<br />
        Kupon kodu: <strong style="font-family:Consolas,monospace;color:#34d399;">${escapeHtml(coupon)}</strong><br />
        <a href="${escapeHtml(link)}" style="color:#38bdf8;">Ghost Defender sayfasını aç</a>
      </div>`;
}

function sendLicenseEmail({ order, delivery, ref, renewal }) {
  const { plan, buyer } = order;
  const row = (name, value) =>
    `<tr><td style="padding:6px 0;color:#94a3b8;">${name}</td><td style="padding:6px 0;text-align:right;"><strong>${escapeHtml(value)}</strong></td></tr>`;
  const html = `
  <div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#070b14;color:#f1f5f9;padding:28px;">
    <div style="max-width:620px;margin:0 auto;background:#111a2e;border:1px solid #233354;border-radius:16px;padding:28px;">
      <h1 style="margin:0 0 8px;font-size:22px;color:#34d399;">${renewal ? "Aboneliğiniz yenilendi" : "Lisansınız hazır"}</h1>
      <p style="margin:0 0 18px;color:#cbd5e1;font-size:15px;">
        Merhaba${buyer.name ? ` <strong>${escapeHtml(buyer.name)}</strong>` : ""}, ödemeniz alındı.
        ${renewal ? "Aşağıdaki <strong>yeni</strong> anahtarı programa girin; eskisi birkaç gün daha çalışır." : ""}
      </p>
      <div style="background:#070d1b;border:1px solid #233354;border-radius:12px;padding:16px;margin-bottom:18px;">
        <div style="font-size:13px;color:#94a3b8;margin-bottom:6px;">Lisans anahtarınız</div>
        <div style="font-family:Consolas,monospace;font-size:14px;color:#34d399;word-break:break-all;font-weight:700;">${escapeHtml(delivery.license_key)}</div>
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:14px;color:#cbd5e1;margin-bottom:18px;">
        ${row("Paket", `${plan.name}, ${plan.cycle_name}`)}
        ${row("Kamera sınırı", `${plan.max_cameras} kamera`)}
        ${row("Geçerlilik", expiryText(delivery.expires_ymd))}
        ${row("Ödenen tutar (KDV dahil)", money(delivery.amount, delivery.currency))}
        ${row("Ödeme no", ref)}
        ${row("Sipariş no", order.id)}
      </table>
      <div style="background:rgba(99,102,241,0.12);border:1px solid rgba(99,102,241,0.35);border-radius:12px;padding:14px;font-size:13.5px;color:#e2e8f0;margin-bottom:18px;">
        <strong>Etkinleştirme</strong>
        <ol style="margin:8px 0 0 18px;padding:0;line-height:1.6;">
          <li>Mağaza bilgisayarında Ghost Detection Pro panelini açın.</li>
          <li><strong>Ayarlar</strong> sayfasında <strong>Lisans gir</strong> düğmesine basın.</li>
          <li>Anahtarı yapıştırıp <strong>Etkinleştir ve devam et</strong> düğmesine basın.</li>
        </ol>
      </div>
      ${renewal ? "" : defenderBox(delivery.license_id)}
      <div style="font-size:13px;color:#cbd5e1;margin-bottom:18px;">
        <strong>Satış bilgileri</strong><br />
        ${saticiSatirlari().map(escapeHtml).join("<br />")}
        <p style="margin:10px 0 0;">Faturanız ayrıca gelir. Satın alırken ön bilgilendirme formunu ve satış sözleşmesini onayladınız: <a href="https://ghost-detection-pro.vercel.app/satis.html" style="color:#38bdf8;">metnin tamamı ve örnek cayma formu</a>. ${order.renews ? "Aboneliği dilediğiniz zaman bu e-postayı yanıtlayarak iptal edebilirsiniz. " : ""}Bugünden başlayarak 14 gün içinde neden göstermeden vazgeçip paranızı geri alabilirsiniz; bu e-postayı yanıtlamanız ya da yukarıdaki adrese yazmanız yeterlidir.</p>
      </div>
    </div>
  </div>`;
  return send({
    to: buyer.email,
    subject: `${renewal ? "Yeni lisans anahtarınız" : "Lisans anahtarınız"}: Ghost Detection Pro`,
    html,
    key: `licence-${ref}`,
  });
}

module.exports = { mailerReady, sendLicenseEmail, tellSeller };
