const { SOZLESME_TARIHI } = require("../satici.js");
const { readBuyer } = require("./_lib/buyer");
const { createOrder, tooManyOrders } = require("./_lib/orders");
const { resolvePlan } = require("./_lib/plans");
const { salesOpen, createIyzicoCheckout, createStripeCheckout } = require("./_lib/providers");

/** POST /api/checkout: writes the order down and answers with the address of the provider's payment page. */
module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  const refuse = (status, error, field) => res.status(status).json({ ok: false, error, field });
  if (req.method !== "POST") return refuse(405, "Method not allowed");

  try {
    const body = (typeof req.body === "string" ? JSON.parse(req.body) : req.body) || {};
    const provider = body.provider === "stripe" ? "stripe" : "iyzico";
    if (!salesOpen(provider)) {
      return refuse(503, provider === "stripe" && salesOpen("iyzico")
        ? "Dolarla ödeme açık değil. TL ile ödeyebilir ya da WhatsApp'tan yazabilirsiniz."
        : "Siteden satış henüz açılmadı. Lisans için WhatsApp'tan yazın.");
    }
    if (body.terms_accepted !== true) return refuse(400, "Ödemeden önce ön bilgilendirme formunu ve sözleşmeyi onaylayın.");

    const { buyer, hwid, error, field } = readBuyer(body, provider);
    if (error) return refuse(400, error, field);
    const plan = resolvePlan(body.tier, body.cycle);
    if (!plan) return refuse(400, "Paket ya da süre seçilmemiş. Pencereyi kapatıp paketi yeniden seçin.");

    const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim();
    if (ip && (await tooManyOrders(ip))) return refuse(429, "Çok fazla deneme yapıldı. Bir saat sonra yeniden deneyin.");

    const dollars = provider === "stripe";
    const order = await createOrder({
      provider,
      plan,
      renews: dollars && plan.recurring,
      amount: Math.round((dollars ? plan.price_usd : plan.price_try) * 100),
      currency: dollars ? "USD" : "TRY",
      hwid,
      buyer,
      terms: { accepted_at: new Date().toISOString(), version: SOZLESME_TARIHI },
    });
    const checkout_url = await (dollars ? createStripeCheckout(order) : createIyzicoCheckout(order, ip));
    return res.status(200).json({ ok: true, provider, checkout_url });
  } catch (err) {
    console.error(`checkout: ${err.message}`);
    return refuse(502, "Ödeme sayfası açılamadı, kartınızdan para çekilmedi. Biraz sonra yeniden deneyin; olmazsa WhatsApp'tan yazın.");
  }
};
