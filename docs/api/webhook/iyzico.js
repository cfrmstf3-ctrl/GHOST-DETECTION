const { resolvePlan } = require("../_lib/plans");
const { issueSignedLicense } = require("../_lib/license");
const { sendLicenseEmail } = require("../_lib/mailer");
const { createCustomerInvoice } = require("../_lib/invoicing");
const { retrieveIyzicoCheckout } = require("../_lib/providers");
const { recordPaidEmail } = require("../_lib/entitlements");

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

module.exports = async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).send("Method not allowed");

  const body = typeof req.body === "string" ? Object.fromEntries(new URLSearchParams(req.body)) : req.body || {};
  const token = String(body.token || "").trim();
  if (!token) return res.status(400).send("Missing iyzico token");

  try {
    const detail = await retrieveIyzicoCheckout(token);
    if (detail.status !== "success" || detail.paymentStatus !== "SUCCESS") {
      return res.status(402).send(`<h2>Odeme tamamlanamadi</h2><p>${escapeHtml(detail.errorMessage || detail.paymentStatus)}</p><a href="/">Siteye don</a>`);
    }

    const parts = String(detail.conversationId || "").split("|");
    const tier = parts[1] || "PRO";
    const cycle = parts[2] || "monthly";
    const hwid = parts[3] && parts[3] !== "*" ? parts[3] : "";
    const taxId = parts[4] || "";
    const plan = resolvePlan(tier, cycle) || resolvePlan("PRO", "monthly");
    const issued = issueSignedLicense({
      tier: plan.tier,
      durationDays: plan.duration_days,
      maxCameras: plan.max_cameras,
      hwid,
    });
    const buyerEmail = (detail.buyer && detail.buyer.email) || "";
    const buyerName = (detail.buyer && `${detail.buyer.name || ""} ${detail.buyer.surname || ""}`.trim()) || "";
    if (buyerEmail && plan.tier !== "DEF") {
      await recordPaidEmail({
        email: buyerEmail,
        tier: plan.tier,
        licenseId: issued.license_id || "",
        expiresYmd: issued.expires_ymd || "",
      });
    }
    const invRes = await createCustomerInvoice({
      customerName: buyerName,
      email: buyerEmail,
      taxId,
      plan,
      currency: "TRY",
      amountTotal: detail.paidPrice || plan.price_try,
      paymentRef: detail.paymentId || "",
    });
    const mailRes = issued.ok && buyerEmail
      ? await sendLicenseEmail({ to: buyerEmail, storeName: buyerName, plan, issued, paymentRef: detail.paymentId || "", invoiceRef: invRes.ok ? invRes.invoice_id : "" })
      : { ok: false, skipped: true };
    const invNote = invRes.ok
      ? `<p style="color:#a7f3d0;font-size:13px;">e-Arşiv Fatura kaydı oluşturuldu (No: <strong>${escapeHtml(invRes.invoice_id)}</strong>).</p>`
      : "";
    const mailNote = mailRes.ok
      ? `<p style="color:#38bdf8;font-size:13px;">Lisans anahtarınız ayrıca <strong>${escapeHtml(buyerEmail)}</strong> adresine e-posta ile gönderildi.</p>`
      : "";

    const keyBlock = issued.ok
      ? `<code style="display:block;padding:14px;background:#0f172a;color:#34d399;border-radius:10px;word-break:break-all;font-size:15px;">${escapeHtml(issued.license_key)}</code>`
      : `<p style="color:#fbbf24;">Odeme alindi (Referans: ${escapeHtml(detail.paymentId)}). Lisans imzalama anahtari (GHOST_LICENSE_PRIVATE_KEY_HEX) sunucuda aktif edilince anahtariniz e-posta ile iletilecektir.</p>`;

    res.setHeader("Content-Type", "text/html; charset=utf-8");
    return res.status(200).send(`<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Ghost Detection Pro — Lisansiniz Hazir</title></head><body style="font-family:system-ui,sans-serif;background:#070b14;color:#f1f5f9;display:grid;place-items:center;min-height:100vh;padding:20px;"><div style="max-width:640px;background:#111a2e;border:1px solid #233354;border-radius:16px;padding:28px;"><h1 style="margin-top:0;color:#34d399;">Odeme Basarili</h1><p>Paket: <strong>${escapeHtml(plan.name)} (${escapeHtml(plan.cycle_label)})</strong> — ${plan.max_cameras} Kamera</p>${keyBlock}${invNote}${mailNote}<p style="color:#94a3b8;font-size:14px;margin-top:16px;">Bu anahtari Ghost Detection Pro uygulamasinda <strong>Mobil &amp; Kurulum &rarr; Lisans &amp; Abonelik</strong> alanina yapistirarak aninda etkinlestirebilirsiniz.</p><a href="/" style="display:inline-block;margin-top:12px;color:#38bdf8;">&larr; Ana Sayfaya Don</a></div></body></html>`);
  } catch (err) {
    return res.status(500).send(`Webhook error: ${escapeHtml(err.message || err)}`);
  }
};
