/**
 * The two payment providers: iyzico (TRY, one payment) and Stripe (USD, one payment or a subscription).
 * Native fetch + crypto, no packages.
 *
 * A message about a payment is never believed as it is: iyzico's is only the reason to ask iyzico for the result,
 * Stripe's has to carry Stripe's signature. Both end as the same small record ("payment") for settle.js.
 */

const crypto = require("crypto");
const { SATICI, saticiHazir } = require("../../satici.js");
const { invoicingProvider } = require("./invoicing");
const { signerReady, trialMode } = require("./license");
const { mailerReady } = require("./mailer");
const { storeReady } = require("./orders");

const siteUrl = () => (process.env.GHOST_SITE_URL || "https://ghost-detection-pro.vercel.app").replace(/\/+$/, "");
const iyzicoKeys = () => ({ api: (process.env.IYZICO_API_KEY || "").trim(), secret: (process.env.IYZICO_SECRET_KEY || "").trim() });
const iyzicoSandbox = () => iyzicoKeys().api.startsWith("sandbox-");
const stripeKey = () => (process.env.STRIPE_SECRET_KEY || "").trim();
const stripeSandbox = () => /^(sk|rk)_test_/.test(stripeKey());

/**
 * What is ready for selling. With sandbox keys everybody can "pay" with the published test cards: they only work in
 * trial mode, and live keys only outside of it.
 */
function providerStatus() {
  const trial = trialMode();
  const { api, secret } = iyzicoKeys();
  return {
    seller_ready: trial || saticiHazir(),
    iyzico_ready: Boolean(api && secret) && iyzicoSandbox() === trial,
    stripe_ready: (trial || Boolean(SATICI.dolarIleSatis && process.env.STRIPE_WEBHOOK_SECRET)) && Boolean(stripeKey()) && stripeSandbox() === trial,
    license_signer_ready: signerReady(),
    email_delivery_ready: mailerReady(),
    order_store_ready: storeReady(),
    invoicing_ready: Boolean(invoicingProvider()), // not needed for selling: without it the seller writes the invoice
  };
}

/** No money is taken before everything the buyer is promised can also be delivered. */
function salesOpen(provider) {
  const s = providerStatus();
  return s.seller_ready && s[`${provider}_ready`] && s.license_signer_ready && s.email_delivery_ready && s.order_store_ready;
}

const itemName = (plan) => `Ghost Detection Pro lisansı: ${plan.name}, ${plan.cycle_name}`;
const hmacHex = (secret, text) => crypto.createHmac("sha256", secret).update(text, "utf8").digest("hex");

function sameHex(given, expected) {
  const a = Buffer.from(String(given), "hex");
  const b = Buffer.from(expected, "hex");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

/* ---------------- iyzico ---------------- */

async function iyzico(path, request) {
  const { api, secret } = iyzicoKeys();
  const body = JSON.stringify(request);
  const random = `${Date.now()}${crypto.randomBytes(4).toString("hex")}`;
  const auth = `apiKey:${api}&randomKey:${random}&signature:${hmacHex(secret, random + path + body)}`;
  const res = await fetch(`https://${iyzicoSandbox() ? "sandbox-api" : "api"}.iyzipay.com${path}`, {
    method: "POST",
    headers: { Authorization: `IYZWSv2 ${Buffer.from(auth).toString("base64")}`, "x-iyzi-rnd": random, "Content-Type": "application/json" },
    body,
    signal: AbortSignal.timeout(15000),
  });
  return res.json();
}

async function createIyzicoCheckout(order, ip) {
  const { plan, buyer } = order;
  const price = (order.amount / 100).toFixed(2);
  const lastWord = buyer.name.lastIndexOf(" ");
  const place = { address: buyer.address, city: buyer.city, country: "Turkey" };
  const data = await iyzico("/payment/iyzipos/checkoutform/initialize/auth/ecom", {
    locale: "tr",
    conversationId: order.id,
    basketId: order.id, // comes back with the result; conversationId there is only the echo of our question
    price,
    paidPrice: price,
    currency: order.currency,
    paymentGroup: "PRODUCT",
    callbackUrl: `${siteUrl()}/api/webhook/iyzico`,
    enabledInstallments: [1, 2, 3, 6, 9, 12],
    buyer: {
      id: order.id,
      name: buyer.name.slice(0, lastWord),
      surname: buyer.name.slice(lastWord + 1),
      identityNumber: buyer.tax_id,
      email: buyer.email,
      gsmNumber: buyer.phone,
      registrationAddress: buyer.address,
      city: buyer.city,
      country: "Turkey",
      ...(ip ? { ip } : {}),
    },
    billingAddress: { contactName: buyer.name, ...place },
    basketItems: [{ id: `${plan.tier}-${plan.cycle}`, name: itemName(plan), category1: "Yazılım lisansı", itemType: "VIRTUAL", price }],
  });
  if (data.status !== "success" || !data.paymentPageUrl) throw new Error(data.errorMessage || "iyzico ödeme sayfasını açmadı");
  return data.paymentPageUrl;
}

/** Fields joined with ":", prices without trailing zeros: https://docs.iyzico.com/ek-servisler/imza-yanitinin-dogrulanmasi */
const iyzicoSignature = (fields) => hmacHex(iyzicoKeys().secret, fields.join(":"));

/** Asks iyzico what became of the payment form with this token. */
async function iyzicoPayment(token) {
  const d = await iyzico("/payment/iyzipos/checkoutform/auth/ecom/detail", { locale: "tr", conversationId: token, token });
  const reason = d.errorMessage || "";
  if (!d.paymentStatus) return { state: "unknown", reason };
  if (d.paymentStatus === "FAILURE" || d.paymentStatus.endsWith("THREEDS") || Number(d.fraudStatus) === -1) return { state: "refused", reason };

  const ref = String(d.paymentId || "");
  // fraudStatus 1: approved, 2: approved after a check, 0: still being checked
  if (d.paymentStatus !== "SUCCESS" || ![1, 2].includes(Number(d.fraudStatus))) return { state: "waiting", ref };

  const signed = [d.paymentStatus, d.paymentId, d.currency, d.basketId, d.conversationId, Number(d.paidPrice), Number(d.price), d.token];
  return {
    state: "paid",
    payment: {
      provider: "iyzico",
      orderId: d.basketId,
      ref,
      price: Math.round(Number(d.price) * 100),
      paid: Math.round(Number(d.paidPrice) * 100), // more than the price when the buyer pays in instalments
      currency: d.currency,
      at: Date.now(),
      genuine: !d.signature || sameHex(d.signature, iyzicoSignature(signed)),
    },
  };
}

/* ---------------- Stripe ---------------- */

async function stripe(path, params, idempotencyKey) {
  const res = await fetch(`https://api.stripe.com/v1/${path}`, {
    method: params ? "POST" : "GET",
    headers: {
      Authorization: `Bearer ${stripeKey()}`,
      ...(params ? { "Content-Type": "application/x-www-form-urlencoded", "Idempotency-Key": idempotencyKey } : {}),
    },
    body: params ? new URLSearchParams(params).toString() : undefined,
    signal: AbortSignal.timeout(15000),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(`Stripe: ${(data.error && data.error.message) || res.status}`);
  return data;
}

async function createStripeCheckout(order) {
  const { plan } = order;
  const item = "line_items[0][price_data]";
  const session = await stripe(
    "checkout/sessions",
    {
      mode: order.renews ? "subscription" : "payment",
      client_reference_id: order.id,
      [`${order.renews ? "subscription_data" : "payment_intent_data"}[metadata][order]`]: order.id,
      customer_email: order.buyer.email,
      billing_address_collection: "required",
      "tax_id_collection[enabled]": "true",
      "payment_method_types[0]": "card",
      "adaptive_pricing[enabled]": "false", // the contract names the price in dollars
      "line_items[0][quantity]": "1",
      [`${item}[currency]`]: "usd",
      [`${item}[unit_amount]`]: String(order.amount),
      [`${item}[product_data][name]`]: itemName(plan),
      ...(order.renews ? { [`${item}[recurring][interval]`]: plan.cycle === "yearly" ? "year" : "month" } : {}),
      success_url: `${siteUrl()}/api/checkout-result?session_id={CHECKOUT_SESSION_ID}`,
      cancel_url: `${siteUrl()}/#fiyatlandirma`,
    },
    order.id
  );
  return session.url;
}

const stripeSession = (id) => stripe(`checkout/sessions/${encodeURIComponent(id)}`);
const idOf = (x) => (x && typeof x === "object" ? x.id : x) || "";

/** Name and address are typed in on Stripe's own page, so they arrive with the payment. */
function stripeBuyer(name, phone, address, taxIds) {
  const a = address || {};
  const found = {
    name,
    phone,
    address: [a.line1, a.line2, a.postal_code].filter(Boolean).join(", "),
    city: [a.city, a.state, a.country].filter(Boolean).join(", "),
    tax_id: (taxIds || []).map((t) => t.value).filter(Boolean).join(", "),
  };
  return Object.fromEntries(Object.entries(found).filter(([, value]) => value));
}

/**
 * The payment inside a Stripe event, or null when the event is not about a payment for one of our orders.
 * The first payment of a subscription is reported twice, with the session and with the invoice: both carry the
 * invoice number, so settle.js sees one payment.
 */
function stripePayment(type, o) {
  const payment = { provider: "stripe", currency: String(o.currency || "").toUpperCase(), at: Date.now(), genuine: true };
  if (type === "checkout.session.completed" || type === "checkout.session.async_payment_succeeded") {
    const c = o.customer_details || {};
    Object.assign(payment, {
      orderId: o.payment_status === "paid" && o.client_reference_id,
      ref: idOf(o.invoice) || idOf(o.payment_intent),
      price: o.amount_total,
      paid: o.amount_total,
      buyer: stripeBuyer(c.name, c.phone, c.address, c.tax_ids),
    });
  } else if (type === "invoice.paid" && ["subscription_create", "subscription_cycle"].includes(o.billing_reason)) {
    const subscription = (o.parent && o.parent.subscription_details) || o.subscription_details || {}; // moved with API version 2025-03-31
    Object.assign(payment, {
      orderId: subscription.metadata && subscription.metadata.order,
      ref: o.id,
      price: o.amount_paid,
      paid: o.amount_paid,
      renewal: o.billing_reason === "subscription_cycle",
      buyer: stripeBuyer(o.customer_name, o.customer_phone, o.customer_address, o.customer_tax_ids),
    });
  }
  return payment.orderId ? payment : null;
}

function verifyStripeSignature(rawBody, header, secret, toleranceSec = 300) {
  const parts = String(header || "").split(",").map((part) => part.trim().split("="));
  const time = Number((parts.find(([name]) => name === "t") || [])[1]);
  if (!secret || !time || Math.abs(Date.now() / 1000 - time) > toleranceSec) return false;
  const expected = hmacHex(secret, `${time}.${rawBody}`);
  return parts.some(([name, value]) => name === "v1" && sameHex(value, expected));
}

module.exports = {
  providerStatus, salesOpen, createIyzicoCheckout, iyzicoPayment, iyzicoSignature, createStripeCheckout, stripeSession, stripePayment, verifyStripeSignature,
};
