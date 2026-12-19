/**
 * Automatic License Delivery Mailer (Resend HTTP API — zero npm dependencies).
 * Configure in Vercel Environment Variables:
 *   RESEND_API_KEY   = re_...
 *   GHOST_MAIL_FROM  = Ghost Detection Pro <lisans@alanadiniz.com>
 */

const { GHOST_DEFENDER_BUNDLE, issueDefenderCoupon } = require("./plans");

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function mailerReady() {
  return Boolean(process.env.RESEND_API_KEY);
}

async function sendLicenseEmail({ to, storeName, plan, issued, paymentRef = "", invoiceRef = "" }) {
  const apiKey = process.env.RESEND_API_KEY;
  if (!apiKey || !to || !String(to).includes("@") || !issued || !issued.ok) {
    return { ok: false, skipped: true, reason: "missing_config_or_email" };
  }
  const from = process.env.GHOST_MAIL_FROM || "Ghost Detection Pro <onboarding@resend.dev>";
  const expiryLabel =
    issued.expires_ymd === "20991231"
      ? "Ömür Boyu"
      : `${issued.expires_ymd.slice(6, 8)}.${issued.expires_ymd.slice(4, 6)}.${issued.expires_ymd.slice(0, 4)}`;
  const defenderCoupon = plan && plan.tier !== "DEF" ? issueDefenderCoupon(issued.license_id || issued.license_key) : "";
  const defenderBoxHtml = defenderCoupon
    ? `<div style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.40);border-radius:12px;padding:15px;font-size:13.5px;color:#ecfdf5;margin-bottom:18px;">
        <div style="font-size:11px;font-weight:700;color:#34d399;text-transform:uppercase;letter-spacing:0.06em;">Yan Ürün Hediyesi • %50 İndirim</div>
        <div style="margin:6px 0 8px;">Ghost Detection aldığınız için yan ürünümüz <strong>Ghost Defender</strong> size özel <strong>%50 indirimle</strong> tanımlandı!</div>
        <div style="font-family:Consolas,monospace;font-size:15px;color:#34d399;font-weight:800;margin-bottom:8px;">Kupon Kodu: ${escapeHtml(defenderCoupon)}</div>
        <a href="${escapeHtml(GHOST_DEFENDER_BUNDLE.website_url)}/?coupon=${encodeURIComponent(defenderCoupon)}#fiyatlandirma" style="color:#38bdf8;font-weight:700;">%50 İndirimle Ghost Defender’ı Al →</a>
      </div>`
    : "";

  const html = `
  <div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#070b14;color:#f1f5f9;padding:28px;">
    <div style="max-width:620px;margin:0 auto;background:#111a2e;border:1px solid #233354;border-radius:16px;padding:28px;">
      <h1 style="margin:0 0 8px;font-size:22px;color:#34d399;">Ghost Detection Pro Lisansınız Hazır</h1>
      <p style="margin:0 0 18px;color:#cbd5e1;font-size:15px;">
        Merhaba <strong>${escapeHtml(storeName || "Değerli İşletmecimiz")}</strong>, ödemeniz başarıyla onaylandı.
      </p>
      <div style="background:#070d1b;border:1px solid #233354;border-radius:12px;padding:16px;margin-bottom:18px;">
        <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px;">İmzalı Lisans Anahtarınız (GP2)</div>
        <div style="font-family:Consolas,monospace;font-size:14px;color:#34d399;word-break:break-all;font-weight:700;">${escapeHtml(issued.license_key)}</div>
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:14px;color:#cbd5e1;margin-bottom:18px;">
        <tr><td style="padding:6px 0;color:#94a3b8;">Paket</td><td style="padding:6px 0;text-align:right;"><strong>${escapeHtml(plan.name)} (${escapeHtml(plan.cycle_label)})</strong></td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Kamera Limiti</td><td style="padding:6px 0;text-align:right;"><strong>${Number(issued.max_cameras)} Kamera</strong></td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Geçerlilik</td><td style="padding:6px 0;text-align:right;"><strong>${escapeHtml(expiryLabel)}</strong></td></tr>
        ${paymentRef ? `<tr><td style="padding:6px 0;color:#94a3b8;">Ödeme Referansı</td><td style="padding:6px 0;text-align:right;">${escapeHtml(paymentRef)}</td></tr>` : ""}
        ${invoiceRef ? `<tr><td style="padding:6px 0;color:#94a3b8;">e-Arşiv Fatura No</td><td style="padding:6px 0;text-align:right;"><strong>${escapeHtml(invoiceRef)}</strong></td></tr>` : ""}
      </table>
      <div style="background:rgba(99,102,241,0.12);border:1px solid rgba(99,102,241,0.35);border-radius:12px;padding:14px;font-size:13.5px;color:#e2e8f0;margin-bottom:18px;">
        <strong>3 Adımda Etkinleştirme:</strong>
        <ol style="margin:8px 0 0 18px;padding:0;line-height:1.6;">
          <li>Ghost Detection Pro uygulamasını açın (<code>http://localhost:8080</code>).</li>
          <li><strong>Mobil &amp; Kurulum → Lisans &amp; Abonelik</strong> bölümüne girin.</li>
          <li>Yukarıdaki <code>GP2-</code> anahtarını yapıştırıp <strong>Anahtarı Etkinleştir</strong> düğmesine basın.</li>
        </ol>
      </div>
      ${defenderBoxHtml}
      <p style="font-size:13px;color:#94a3b8;margin:0;">
        İndirme &amp; KVKK Rehberleri: <a href="https://ghost-detection-pro.vercel.app" style="color:#38bdf8;">https://ghost-detection-pro.vercel.app</a>
      </p>
    </div>
  </div>`;

  try {
    const res = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from,
        to: [String(to).trim()],
        subject: `Ghost Detection Pro Lisans Anahtarınız (${plan.name})`,
        html,
      }),
    });
    const data = await res.json();
    return res.ok ? { ok: true, id: data.id } : { ok: false, error: data.message || "resend_error" };
  } catch (err) {
    return { ok: false, error: String(err.message || err) };
  }
}

module.exports = { sendLicenseEmail, mailerReady };
