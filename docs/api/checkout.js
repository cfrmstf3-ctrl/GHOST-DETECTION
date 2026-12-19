const { resolvePlan, verifyDefenderCoupon } = require("./_lib/plans");
const { providerStatus, createIyzicoCheckout, createStripeCheckout } = require("./_lib/providers");

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const couponCode = String(body.coupon_code || "").trim().toUpperCase();
  const gdKey = String(body.ghost_detection_license || "").trim().toUpperCase();
  const defenderDiscount =
    verifyDefenderCoupon(couponCode) ||
    /^(GP2?-[A-Z0-9_-]{12,})$/.test(gdKey);
  const plan = resolvePlan(body.tier, body.cycle, { defenderDiscount });
  if (!plan) {
    return res.status(400).json({ ok: false, error: "Gecersiz paket veya abonelik donemi." });
  }

  const email = String(body.email || "").trim();
  if (!email || !email.includes("@")) {
    return res.status(400).json({ ok: false, error: "Lisans teslimati icin gecerli bir e-posta adresi girin." });
  }
  const storeName = String(body.store_name || "").trim() || "Magaza";
  const hwid = String(body.hwid || "").replace(/\s+/g, "").toUpperCase();
  const taxId = String(body.tax_id || "").replace(/\D+/g, "").slice(0, 11);
  const provider = String(body.provider || "iyzico").toLowerCase() === "stripe" ? "stripe" : "iyzico";
  const status = providerStatus();

  const proto = req.headers["x-forwarded-proto"] || "https";
  const host = req.headers["x-forwarded-host"] || req.headers.host || "ghost-detection-pro.vercel.app";
  const siteOrigin = `${proto}://${host}`;
  const buyerIp = String(req.headers["x-forwarded-for"] || "85.34.78.112").split(",")[0].trim();

  try {
    if (provider === "iyzico" && status.iyzico_ready) {
      const out = await createIyzicoCheckout({ plan, email, storeName, hwid, taxId, siteOrigin, buyerIp });
      return res.status(out.ok ? 200 : 502).json(out);
    }
    if (provider === "stripe" && status.stripe_ready) {
      const out = await createStripeCheckout({ plan, email, storeName, hwid, taxId, siteOrigin });
      return res.status(out.ok ? 200 : 502).json(out);
    }

    // Live provider keys are not configured in Vercel yet -> return structured setup/sandbox response
    return res.status(200).json({
      ok: true,
      mode: "pending_keys",
      provider,
      plan,
      email,
      hwid_bound: Boolean(hwid),
      message:
        provider === "iyzico"
          ? "iyzico canli odeme anahtarlari (IYZICO_API_KEY, IYZICO_SECRET_KEY) Vercel ortam degiskenlerine eklendiginde 3D Secure kart/taksit sayfasi otomatik acilacaktir."
          : "Stripe canli odeme anahtari (STRIPE_SECRET_KEY) Vercel ortam degiskenlerine eklendiginde uluslararasi kart/abonelik sayfasi otomatik acilacaktir.",
    });
  } catch (err) {
    return res.status(500).json({ ok: false, error: `Odeme baslatma hatasi: ${err.message || err}` });
  }
};
