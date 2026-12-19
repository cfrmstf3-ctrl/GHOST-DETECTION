const { resolvePlan } = require("../_lib/plans");
const { issueSignedLicense } = require("../_lib/license");
const { sendLicenseEmail } = require("../_lib/mailer");
const { createCustomerInvoice } = require("../_lib/invoicing");
const { verifyStripeSignature } = require("../_lib/providers");
const { recordPaidEmail } = require("../_lib/entitlements");

async function readRawBody(req) {
  if (typeof req.body === "string") return req.body;
  if (Buffer.isBuffer(req.body)) return req.body.toString("utf8");
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

module.exports = async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });

  const secret = process.env.STRIPE_WEBHOOK_SECRET || "";
  const rawBody = await readRawBody(req);
  const sig = req.headers["stripe-signature"];

  if (!secret || !verifyStripeSignature(rawBody, sig, secret)) {
    return res.status(400).json({ ok: false, error: "Invalid Stripe signature" });
  }

  let event;
  try {
    event = JSON.parse(rawBody);
  } catch {
    return res.status(400).json({ ok: false, error: "Invalid JSON payload" });
  }

  if (event.type === "checkout.session.completed" || event.type === "invoice.paid") {
    const obj = (event.data && event.data.object) || {};
    const meta = obj.metadata || {};
    const plan = resolvePlan(meta.tier || "PRO", meta.cycle || "monthly") || resolvePlan("PRO", "monthly");
    const issued = issueSignedLicense({
      tier: plan.tier,
      durationDays: plan.duration_days,
      maxCameras: plan.max_cameras,
      hwid: meta.hwid || "",
    });
    const customerEmail = (obj.customer_details && obj.customer_details.email) || obj.customer_email || "";
    if (customerEmail && plan.tier !== "DEF") {
      await recordPaidEmail({
        email: customerEmail,
        tier: plan.tier,
        licenseId: issued.license_id || "",
        expiresYmd: issued.expires_ymd || "",
      });
    }
    const invRes = await createCustomerInvoice({
      customerName: meta.store_name || (obj.customer_details && obj.customer_details.name) || "",
      email: customerEmail,
      taxId: meta.tax_id || "",
      plan,
      currency: String(obj.currency || "usd").toUpperCase(),
      amountTotal: obj.amount_total ? Number(obj.amount_total) / 100 : plan.price_usd,
      paymentRef: obj.id || "",
    });
    const mailRes = issued.ok && customerEmail
      ? await sendLicenseEmail({ to: customerEmail, storeName: meta.store_name || "", plan, issued, paymentRef: obj.id || "", invoiceRef: invRes.ok ? invRes.invoice_id : "" })
      : { ok: false, skipped: true };
    return res.status(200).json({
      ok: true,
      received: true,
      event_type: event.type,
      issued_ok: issued.ok,
      email_sent: Boolean(mailRes.ok),
      invoice_created: Boolean(invRes.ok),
      invoice_id: invRes.invoice_id || null,
      license_id: issued.license_id || null,
      expires_ymd: issued.expires_ymd || null,
    });
  }

  return res.status(200).json({ ok: true, received: true, ignored: event.type });
};

module.exports.config = {
  api: {
    bodyParser: false,
  },
};
