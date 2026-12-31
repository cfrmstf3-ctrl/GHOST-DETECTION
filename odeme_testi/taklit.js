/**
 * Imitations of iyzico, Stripe, Upstash, Resend and Paraşüt. They answer the requests of docs/api in the shape of the
 * providers' documentation, so a whole purchase can be tried without accounts, keys or money.
 */

const crypto = require("crypto");

const KEYS = {
  GHOST_ODEME_DENEME: "1",
  IYZICO_API_KEY: "sandbox-taklit",
  IYZICO_SECRET_KEY: "sandbox-taklit-gizli",
  STRIPE_SECRET_KEY: "sk_test_taklit",
  STRIPE_WEBHOOK_SECRET: "whsec_taklit",
  KV_REST_API_URL: "https://taklit.upstash.io",
  KV_REST_API_TOKEN: "taklit",
  RESEND_API_KEY: "re_taklit",
  GHOST_MAIL_FROM: "Ghost Detection Pro <lisans@ornek.test>",
};

const SELLER = {
  unvan: "Örnek Yazılım (deneme)",
  adres: "Örnek Mah. Deneme Sok. No 1, Kadıköy, İstanbul",
  vergi: "Kadıköy V.D. 1750051846",
  telefon: "0216 000 00 00",
  eposta: "satici@ornek.test",
  satisAcik: true,
};

const world = {};
function reset() {
  Object.assign(world, {
    store: new Map(), // Upstash: key -> { value, until }
    mails: [], // Resend
    mailKeys: new Map(),
    invoices: [], // Paraşüt
    forms: new Map(), // iyzico's payment forms by token
    sessions: new Map(), // Stripe's checkout sessions by id
    down: new Set(), // services that do not answer
    delay: 0, // milliseconds until a service answers
    real: new Set(), // services that are asked for real (deneme.js with sandbox keys)
    count: 0,
  });
}
reset();

const hmac = (key, text) => crypto.createHmac("sha256", key).update(text).digest("hex");

function iyzico(path, headers, text) {
  const fail = (errorMessage) => [200, { status: "failure", errorMessage }];
  const secret = process.env.IYZICO_SECRET_KEY;
  const auth = Object.fromEntries(Buffer.from(headers.Authorization.slice("IYZWSv2 ".length), "base64").toString().split("&").map((part) => part.split(":")));
  if (auth.apiKey !== process.env.IYZICO_API_KEY || auth.signature !== hmac(secret, auth.randomKey + path + text)) return fail("Geçersiz imza");

  const q = JSON.parse(text);
  if (path === "/payment/iyzipos/checkoutform/initialize/auth/ecom") {
    const required = [
      q.price, q.paidPrice, q.currency, q.callbackUrl,
      ...["id", "name", "surname", "identityNumber", "email", "gsmNumber", "registrationAddress", "city", "country"].map((field) => q.buyer[field]),
      ...["contactName", "address", "city", "country"].map((field) => q.billingAddress[field]),
      ...q.basketItems.flatMap((item) => [item.id, item.name, item.category1, item.itemType, item.price]),
    ];
    if (required.some((value) => !value)) return fail("Zorunlu alan eksik");
    if (q.basketItems.reduce((sum, item) => sum + Number(item.price), 0) !== Number(q.price)) return fail("Sepet toplamı tutara eşit değil");
    const token = crypto.randomUUID();
    world.forms.set(token, { asked: q, paymentId: String(24000000 + ++world.count) });
    return [200, { status: "success", token, paymentPageUrl: `${new URL(q.callbackUrl).origin}/taklit-iyzico?token=${token}` }];
  }
  if (path === "/payment/iyzipos/checkoutform/auth/ecom/detail") {
    const form = world.forms.get(q.token);
    if (!form || !form.result) return fail("Ödeme bulunamadı");
    const d = {
      status: "success", paymentStatus: "SUCCESS", fraudStatus: 1, paymentId: form.paymentId, currency: form.asked.currency, basketId: form.asked.basketId,
      price: Number(form.asked.price), paidPrice: Number(form.asked.paidPrice), conversationId: q.conversationId, token: q.token, ...form.result,
    };
    const signed = [d.paymentStatus, d.paymentId, d.currency, d.basketId, d.conversationId, d.paidPrice, d.price, d.token];
    return [200, { signature: hmac(secret, signed.join(":")), ...d }];
  }
  return [404, {}];
}

function stripe(path, headers, text) {
  if (headers.Authorization !== `Bearer ${process.env.STRIPE_SECRET_KEY}`) return [401, { error: { message: "Invalid API Key" } }];
  if (path !== "/v1/checkout/sessions") {
    const session = world.sessions.get(path.split("/").pop());
    return session ? [200, session] : [404, { error: { message: "No such checkout session" } }];
  }
  const q = Object.fromEntries(new URLSearchParams(text));
  const id = `cs_test_${crypto.randomBytes(12).toString("hex")}`;
  world.sessions.set(id, {
    id, mode: q.mode, client_reference_id: q.client_reference_id, payment_status: "unpaid", invoice: null, payment_intent: null,
    currency: q["line_items[0][price_data][currency]"], amount_total: Number(q["line_items[0][price_data][unit_amount]"]),
    success_url: q.success_url, metadata_on_invoices: { order: q["subscription_data[metadata][order]"] },
  });
  return [200, { id, url: `${new URL(q.cancel_url).origin}/taklit-stripe?session=${id}` }];
}

const BUYER = { name: "Jane Doe", phone: "+15551234567", address: { line1: "1 Main St", line2: null, postal_code: "10001", city: "New York", state: "NY", country: "US" }, tax_ids: [] };

/** The buyer pays on Stripe's page. Returns the session as Stripe reports it afterwards. */
function payStripe(id) {
  const session = world.sessions.get(id);
  const paid = session.mode === "subscription" ? { invoice: `in_${++world.count}` } : { payment_intent: `pi_${++world.count}` };
  return Object.assign(session, { payment_status: "paid", customer_details: BUYER, ...paid });
}

/** The invoice of a subscription: its first payment, or a renewal. */
const stripeInvoice = (session, renewal = false) => ({
  id: renewal ? `in_${++world.count}` : session.invoice,
  billing_reason: renewal ? "subscription_cycle" : "subscription_create",
  currency: session.currency, amount_paid: session.amount_total,
  customer_name: BUYER.name, customer_phone: BUYER.phone, customer_address: BUYER.address, customer_tax_ids: [],
  parent: { type: "subscription_details", subscription_details: { metadata: session.metadata_on_invoices } },
});

/** A signed message from Stripe, ready for fetch(). */
function stripeEvent(type, object, { livemode = false, secret = process.env.STRIPE_WEBHOOK_SECRET } = {}) {
  const body = JSON.stringify({ id: `evt_${++world.count}`, type, livemode, data: { object } });
  const time = Math.floor(Date.now() / 1000);
  return { method: "POST", body, headers: { "Content-Type": "application/json", "Stripe-Signature": `t=${time},v1=${hmac(secret, `${time}.${body}`)}` } };
}

function upstash(path, headers, text) {
  if (headers.Authorization !== `Bearer ${process.env.KV_REST_API_TOKEN}`) return [401, { error: "Unauthorized" }];
  const [command, key, ...rest] = JSON.parse(text);
  if (world.store.has(key) && world.store.get(key).until <= Date.now()) world.store.delete(key);
  const found = world.store.get(key);
  const until = rest.includes("EX") ? Date.now() + rest[rest.indexOf("EX") + 1] * 1000 : Infinity;
  switch (command) {
    case "GET":
      return [200, { result: found ? found.value : null }];
    case "SET":
      if (rest.includes("NX") && found) return [200, { result: null }];
      world.store.set(key, { value: rest[0], until });
      return [200, { result: "OK" }];
    case "DEL":
      return [200, { result: Number(world.store.delete(key)) }];
    case "INCR":
      world.store.set(key, { until: Infinity, ...found, value: String(Number(found ? found.value : 0) + 1) });
      return [200, { result: Number(world.store.get(key).value) }];
    case "EXPIRE":
      found.until = Date.now() + rest[0] * 1000;
      return [200, { result: 1 }];
    default:
      return [400, { error: `ERR unknown command '${command}'` }];
  }
}

function resend(path, headers, text) {
  if (headers.Authorization !== `Bearer ${process.env.RESEND_API_KEY}`) return [401, { message: "API key is invalid" }];
  const key = headers["Idempotency-Key"];
  if (world.mailKeys.has(key) && world.mailKeys.get(key) !== text) return [409, { name: "invalid_idempotent_request", message: "Same key, different payload" }];
  if (!world.mailKeys.has(key)) world.mails.push(JSON.parse(text));
  world.mailKeys.set(key, text);
  return [200, { id: key }];
}

function parasut(path, headers, text) {
  if (path === "/oauth/token") return [200, { access_token: "taklit" }];
  const { data } = JSON.parse(text);
  world.invoices.push(data);
  return [201, { data: { id: String(world.invoices.length), type: data.type } }];
}

const SERVICES = {
  "sandbox-api.iyzipay.com": ["iyzico", iyzico],
  "api.stripe.com": ["stripe", stripe],
  "taklit.upstash.io": ["upstash", upstash],
  "api.resend.com": ["resend", resend],
  "api.parasut.com": ["parasut", parasut],
};

const realFetch = globalThis.fetch;
globalThis.fetch = async (url, options = {}) => {
  const { hostname, pathname } = new URL(url);
  const [name, answer] = SERVICES[hostname] || [];
  if (!name) throw new Error(`no imitation for ${hostname}`);
  if (world.down.has(name)) throw new Error(`${name} does not answer`);
  if (world.real.has(name)) return realFetch(url, options);
  await new Promise((resolve) => setTimeout(resolve, world.delay));
  const [status, data] = answer(pathname, options.headers || {}, options.body || "");
  return Response.json(data, { status });
};

module.exports = { KEYS, SELLER, world, reset, payStripe, stripeInvoice, stripeEvent, realFetch };
