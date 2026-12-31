/**
 * node --test odeme_testi/odeme.test.js
 * Whole purchases over HTTP against docs/api, with the imitated providers of taklit.js.
 */

const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { after, before, test } = require("node:test");
const { start } = require("./deneme");
const { KEYS, SELLER, payStripe, realFetch, reset, stripeEvent, stripeInvoice, world } = require("./taklit");
const license = require("../docs/api/_lib/license");
const { iyzicoSignature } = require("../docs/api/_lib/providers");
const { PLANS } = require("../docs/api/_lib/plans");
const { SATICI, SOZLESME_TARIHI } = require("../docs/satici.js");

const TL = {
  provider: "iyzico", tier: "PRO", cycle: "monthly", terms_accepted: true, email: "alici@ornek.test", name: "Ayşe Nur Yılmaz",
  phone: "0532 123 45 67", tax_id: "10000000146", address: "Örnek Mah. Deneme Sok. No 5, Kadıköy", city: "İstanbul",
};
const USD = { provider: "stripe", tier: "PRO", cycle: "monthly", terms_accepted: true, email: "buyer@example.test" };
const PARASUT = { PARASUT_COMPANY_ID: "1", PARASUT_CLIENT_ID: "a", PARASUT_CLIENT_SECRET: "b", PARASUT_USERNAME: "c", PARASUT_PASSWORD: "d" };
const HWID = "GHOST-AAAA-BBBB-CCCC";

let shop;
before(async () => { shop = await start(0); });
after(() => shop.close());

/** A test with an empty world and all settings in place. */
const scene = (name, run) =>
  test(name, async () => {
    reset();
    const others = ["GHOST_RENEWALS_JSON", "GHOST_REVOKED_LICENSE_IDS", "GHOST_BUNDLE_CHECK_KEY", "GHOST_LICENSE_PRIVATE_KEY_HEX"];
    [...Object.keys(PARASUT), ...others].forEach((name) => delete process.env[name]);
    Object.assign(process.env, KEYS);
    Object.assign(SATICI, SELLER);
    await run();
  });

const send = (where, options) => realFetch(process.env.GHOST_SITE_URL + where, options);
const json = (body, headers = {}) => ({ method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body) });

async function order(fields, headers) {
  const res = await send("/api/checkout", json(fields, headers));
  return { status: res.status, ...(await res.json()) };
}

/** Orders in lira and lets iyzico report the given result. Answers with the token of the payment form. */
async function pay(result = {}, fields = {}) {
  const { checkout_url, error } = await order({ ...TL, ...fields });
  assert.ok(checkout_url, error);
  const token = new URL(checkout_url).searchParams.get("token");
  world.forms.get(token).result = result;
  return token;
}

/** What the buyer sees after coming back from iyzico's page. */
const back = async (token) => (await send("/api/webhook/iyzico", { method: "POST", body: new URLSearchParams({ token }) })).text();
const notice = async (body) => (await send("/api/webhook/iyzico", json(body))).status;
const paidNotice = (token) => notice({ iyziEventType: "CHECKOUT_FORM_AUTH", status: "SUCCESS", token });

const keyIn = (text) => (text.match(/GP2-[A-Z]{3}-\d{8}-\d\dC-[0-9A-F]{6}-[A-Z2-7]{103}/) || [])[0];
const mailsTo = (address) => world.mails.filter((mail) => mail.to[0] === address);

/** Reads a key the way the program does, but with the key pair of the trial. */
function read(key, hwid) {
  const seed = Buffer.concat([Buffer.from("302e020100300506032b657004220420", "hex"), Buffer.from(license.signingKeyHex(), "hex")]);
  const pair = crypto.createPublicKey(crypto.createPrivateKey({ key: seed, format: "der", type: "pkcs8" }));
  const found = license.verifyAnySignedLicenseKey(key, hwid, { GP2: [pair.export({ format: "der", type: "spki" }).subarray(-32).toString("hex")] });
  const [, y, m, d] = String(found.expires_ymd).match(/(....)(..)(..)/) || [];
  return { ...found, days: Math.round((Date.UTC(y, m - 1, d) - Date.now()) / 864e5 + 0.5) };
}

scene("a purchase in lira brings one licence, however often it is reported", async () => {
  const token = await pay();
  const key = keyIn(await back(token));
  const found = read(key);
  assert.deepEqual([found.valid, found.tier, found.max_cameras, found.days], [true, "PRO", 8, 31]);

  assert.ok(mailsTo(TL.email)[0].html.includes(key));
  const report = mailsTo(SELLER.eposta)[0].html;
  for (const detail of [TL.name, TL.tax_id, TL.address, TL.email, "+905321234567", "2.490,00 TL", key]) assert.ok(report.includes(detail), detail);

  assert.equal(keyIn(await back(token)), key);
  assert.equal(await paidNotice(token), 200);
  assert.equal(world.mails.length, 2);
});

scene("browser and iyzico's server at the same moment: still one licence and one invoice", async () => {
  Object.assign(process.env, PARASUT);
  const token = await pay();
  world.delay = 30;
  const [first, second, status] = await Promise.all([back(token), back(token), paidNotice(token)]);
  assert.equal(status, 200);
  assert.ok(keyIn(first));
  assert.equal(keyIn(first), keyIn(second));
  assert.deepEqual([world.mails.length, world.invoices.length], [2, 2]); // Paraşüt: the customer and the invoice
});

scene("the order book holds nothing readable and forgets unpaid orders", async () => {
  const days = () => Math.round(([...world.store].find(([key]) => key.startsWith("gd_order:"))[1].until - Date.now()) / 864e5);
  const token = await pay();
  assert.equal(days(), 30);
  await back(token);
  assert.equal(days(), 3 * 366);
  const saved = JSON.stringify([...world.store]);
  for (const detail of [TL.email, "Yılmaz", TL.tax_id, "Kadıköy", "GP2-"]) assert.ok(!saved.includes(detail), detail);
});

scene("a refused card: no licence, and the bank's reason on the page", async () => {
  const text = await back(await pay({ status: "failure", paymentStatus: "FAILURE", errorMessage: "Kart limiti <yetersiz>" }));
  assert.match(text, /Ödeme tamamlanmadı[\s\S]*Kart limiti &lt;yetersiz&gt;/);
  assert.equal(world.mails.length, 0);
});

for (const [what, result] of Object.entries({
  "a smaller amount": { price: 1, paidPrice: 1 },
  "less money than the price": { paidPrice: 100 },
  "another currency": { currency: "USD" },
  "an order that does not exist": { basketId: "GD-00000000000000000000" },
  "a wrong signature": { signature: "00".repeat(32) },
})) {
  scene(`no licence for ${what}, but the seller hears of it`, async () => {
    const text = await back(await pay(result));
    assert.match(text, /elle kontrol edilecek/);
    assert.equal(keyIn(text), undefined);
    assert.equal(mailsTo(TL.email).length, 0);
    assert.equal(mailsTo(SELLER.eposta).length, 1);
  });
}

scene("paying in instalments costs more than the price and is fine", async () => {
  assert.ok(keyIn(await back(await pay({ paidPrice: 2700.5 }))));
  assert.match(mailsTo(SELLER.eposta)[0].html, /2\.700,50 TL/);
});

scene("a payment under review waits; approval brings the licence, refusal does not", async () => {
  for (const [verdict, mails] of [[2, 1], [-1, 0]]) {
    reset();
    const token = await pay({ fraudStatus: 0 });
    assert.match(await back(token), /Ödemeniz inceleniyor/);
    assert.equal(mailsTo(TL.email).length, 0);
    const form = world.forms.get(token);
    form.result = { fraudStatus: verdict };
    assert.equal(await notice({ paymentId: form.paymentId, fraudStatus: verdict }), 200);
    assert.equal(mailsTo(TL.email).length, mails);
  }
});

scene("no e-mail service: the key is on the page, the e-mail follows later, the invoice is not repeated", async () => {
  Object.assign(process.env, PARASUT);
  const token = await pay();
  world.down.add("resend");
  const text = await back(token);
  assert.match(text, /E-posta henüz gönderilemedi/);
  assert.equal(await paidNotice(token), 503);
  world.down.clear();
  assert.equal(await paidNotice(token), 200);
  assert.equal(mailsTo(TL.email).length, 1);
  assert.ok(mailsTo(TL.email)[0].html.includes(keyIn(text)));
  assert.equal(world.invoices.length, 2);
});

scene("no order book after the payment: the seller hears of it, the licence follows later", async () => {
  const token = await pay();
  world.down.add("upstash");
  assert.match(await back(token), /lisansınız hazırlanıyor[\s\S]*<button>Yenile/);
  assert.equal(await paidNotice(token), 503);
  assert.match(mailsTo(SELLER.eposta)[0].subject, /lisans henüz verilemedi/);
  world.down.clear();
  assert.ok(keyIn(await back(token)));
});

scene("iyzico does not answer: nothing is claimed, and iyzico is asked to report again", async () => {
  const token = await pay();
  world.down.add("iyzico");
  assert.match(await back(token), /sonucu okunamadı/);
  assert.equal(await paidNotice(token), 503);
  assert.match(await back("made-up"), /sonucu okunamadı/);
});

scene("the form is checked before anybody pays", async () => {
  const wrong = { email: "ayse@", name: "Ayşe", phone: "123", tax_id: "10000000147", address: "kısa", city: " ", hwid: "ABC" };
  for (const [field, value] of Object.entries(wrong)) {
    const answer = await order({ ...TL, [field]: value });
    assert.deepEqual([answer.status, answer.field], [400, field]);
  }
  assert.equal((await order({ ...TL, tax_id: "1750051846" })).field, "store_name");
  for (const bad of [{ terms_accepted: false }, { tier: "DEF" }, { tier: "" }, { cycle: "" }, { tier: "LFT" }]) assert.equal((await order({ ...TL, ...bad })).status, 400);
  assert.equal(world.forms.size, 0);

  for (const good of [{ tax_id: "1750051846", store_name: "Örnek Ltd." }, { phone: "+90 532 123 45 67" }, { phone: "905321234567" }, { phone: "5321234567" }]) {
    await pay({}, good);
    assert.equal([...world.forms.values()].pop().asked.buyer.gsmNumber, "+905321234567");
  }
});

scene("a computer code binds the licence to that computer", async () => {
  const key = keyIn(await back(await pay({}, { hwid: HWID.toLowerCase(), tier: "LFT", cycle: "lifetime" })));
  assert.equal(read(key, HWID).valid, true);
  assert.equal(read(key, HWID).expires_ymd, "20991231");
  assert.equal(read(key, "GHOST-0000-0000-0000").valid, false);
});

scene("one address cannot open orders without end", async () => {
  const from = { "X-Forwarded-For": "203.0.113.7" };
  for (let i = 0; i < 20; i++) assert.equal((await order(TL, from)).status, 200);
  assert.equal((await order(TL, from)).status, 429);
  assert.equal((await order(TL, { "X-Forwarded-For": "203.0.113.8" })).status, 200);
});

scene("no sale while something needed for the delivery is missing", async () => {
  for (const setting of ["IYZICO_API_KEY", "IYZICO_SECRET_KEY", "KV_REST_API_URL", "KV_REST_API_TOKEN", "RESEND_API_KEY", "GHOST_MAIL_FROM"]) {
    delete process.env[setting];
    assert.equal((await order(TL)).status, 503, setting);
    process.env[setting] = KEYS[setting];
  }
  process.env.IYZICO_API_KEY = "live-key"; // real money while trial licences are given out
  assert.equal((await order(TL)).status, 503);
});

scene("the live site takes neither sandbox money nor a signing key that the program does not know", async () => {
  delete process.env.GHOST_ODEME_DENEME;
  process.env.GHOST_LICENSE_PRIVATE_KEY_HEX = "11".repeat(32);
  assert.equal((await order(TL)).status, 503);
  const { providers } = await (await send("/api/plans")).json();
  assert.deepEqual([providers.seller_ready, providers.iyzico_ready, providers.stripe_ready, providers.license_signer_ready], [true, false, false, false]);
  SATICI.satisAcik = false;
  assert.equal((await (await send("/api/plans")).json()).providers.seller_ready, false);
});

scene("the program refuses a licence bought in a trial", async () => {
  process.env.GHOST_LICENSE_PRIVATE_KEY_HEX = "11".repeat(32); // the real signing key must stay unused
  assert.notEqual(license.signingKeyHex(), process.env.GHOST_LICENSE_PRIVATE_KEY_HEX);
  assert.equal(license.verifyAnySignedLicenseKey(keyIn(await back(await pay()))).reason, "bad_signature");
});

scene("iyzico's signature: the example from its documentation", () => {
  process.env.IYZICO_SECRET_KEY = "sandbox-qaIiLIxhjMgx3LSKIVvp6j17NunHOFtD";
  const fields = ["22416032", "TRY", "basketId", "conversationId", Number("10.50"), 10.5];
  assert.equal(iyzicoSignature(fields), "836c3a6c8db86c81043f2ca74edb13518b54a813f454f8dd762f0dd658610173");
});

scene("a subscription in dollars: session and invoice are one payment, a renewal brings a new key", async () => {
  const { checkout_url } = await order(USD);
  const id = new URL(checkout_url).searchParams.get("session");
  const result = async () => (await send(`/api/checkout-result?session_id=${id}`)).text();
  assert.equal(keyIn(await result()), undefined); // not paid yet

  const session = payStripe(id);
  world.delay = 30;
  const event = async (...args) => (await send("/api/webhook/stripe", stripeEvent(...args))).status;
  const [text, ...statuses] = await Promise.all([result(), event("checkout.session.completed", session), event("invoice.paid", stripeInvoice(session))]);
  assert.deepEqual(statuses, [200, 200]);
  const key = keyIn(text);
  assert.equal(read(key).days, 31 + 7);
  assert.deepEqual([mailsTo(USD.email).length, mailsTo(SELLER.eposta).length], [1, 1]);
  assert.match(mailsTo(SELLER.eposta)[0].html, /69,00 USD[\s\S]*Jane Doe[\s\S]*New York/);

  assert.equal(await event("invoice.paid", stripeInvoice(session, true)), 200);
  const renewal = mailsTo(USD.email)[1];
  assert.match(renewal.subject, /Yeni lisans anahtarınız/);
  assert.equal(read(keyIn(renewal.html)).valid, true);
  assert.notEqual(keyIn(renewal.html), key);
});

scene("a single payment in dollars, and messages that Stripe did not send", async () => {
  const { checkout_url } = await order({ ...USD, tier: "LFT", cycle: "lifetime" });
  const session = payStripe(new URL(checkout_url).searchParams.get("session"));
  const event = async (object, options) => (await send("/api/webhook/stripe", stripeEvent("checkout.session.completed", object, options))).status;
  assert.equal(await event(session, { secret: "whsec_other" }), 400);
  assert.equal(await event(session, { livemode: true }), 200); // real money while trial licences are given out: left alone
  assert.equal(await event({ ...session, payment_status: "unpaid" }), 200);
  assert.equal(world.mails.length, 0);
  assert.equal(await event({ ...session, amount_total: 100 }), 200);
  assert.equal(mailsTo(USD.email).length, 0);
  assert.equal(await event(session), 200);
  assert.equal(read(keyIn(mailsTo(USD.email)[0].html)).expires_ymd, "20991231");
});

scene("the invoice is written once, with the buyer's own data", async () => {
  Object.assign(process.env, PARASUT);
  const token = await pay({}, { tax_id: "1750051846", store_name: "Örnek Ltd." });
  await back(token);
  await paidNotice(token);
  assert.equal(world.invoices.length, 2);
  const [contact, invoice] = world.invoices;
  assert.deepEqual([contact.attributes.name, contact.attributes.tax_number, contact.attributes.city], ["Örnek Ltd.", "1750051846", TL.city]);
  assert.equal(invoice.relationships.details.data[0].attributes.unit_price, 2075);

  world.down.add("parasut");
  assert.ok(keyIn(await back(await pay())));
  assert.match(mailsTo(SELLER.eposta)[1].html, /Fatura: siz keseceksiniz/);
});

/** The daily question of an installed program. */
const QUESTION = "00112233445566778899aabbccddeeff";
const sync = async (body) => (await send("/api/license/sync", json({ hwid: HWID, question: QUESTION, ...body }))).json();

scene("a renewed key is only given to the computer it was entered for, and keeps the number of the licence", async () => {
  process.env.GHOST_RENEWALS_JSON = JSON.stringify({ [HWID]: { tier: "PRO", duration_days: 31, max_cameras: 8 }, ABC123: { tier: "ENT" } });
  for (const hwid of [undefined, "ABC123", "GHOST-AAAA-BBBB-CCCD"]) {
    const { status, renewed_key } = await sync({ license_id: "ABC123", hwid });
    assert.deepEqual([status, renewed_key], ["active", ""]);
  }
  const { status, renewed_key, signature } = await sync({ license_id: "ABC123" });
  const found = read(renewed_key, HWID);
  assert.deepEqual([status, found.valid, found.license_id, found.tier, found.days], ["renewed", true, "ABC123", "PRO", 31]);
  assert.equal(signature, license.signAnswer("renewed", "ABC123", HWID, QUESTION));
  assert.equal(read(renewed_key, "GHOST-AAAA-BBBB-CCCD").valid, false);

  process.env.GHOST_REVOKED_LICENSE_IDS = "ABC123";
  assert.deepEqual([(await sync({ license_id: "ABC123" })).status, (await sync({ license_id: "ABC123" })).renewed_key], ["revoked", ""]);
  for (const slip of ["{", "null", "[]"]) {
    process.env.GHOST_RENEWALS_JSON = slip;
    assert.equal((await sync({ license_id: "ABC124" })).status, "active");
  }
});

scene("a refunded licence is called revoked, in words that only the site can sign", async () => {
  assert.equal((await sync({ license_id: "A530E3" })).status, "active");
  assert.equal((await sync({ license_id: "" })).status, "active");
  for (const list of ["b00000, a530e3", "A530E3", "A530E3\n"]) {
    process.env.GHOST_REVOKED_LICENSE_IDS = list;
    const { status, signature } = await sync({ license_id: "a530e3" });
    // The same line stands in GHOST DETECTION/ai_engine/test_v26_licence.py: the program accepts it
    assert.deepEqual([status, signature], ["revoked", "Qv4oht+iGNu0z/JSXOd1BGzdMmCPxzE8mNT1B9heJS6THOVoOa1IzMQqUo6St/uveNxcJhK4LJMwEHP82QI/Bg=="]);
  }
  assert.equal((await sync({ license_id: "A530E" })).status, "active");
  for (const other of [{ question: "x|y" }, { question: "" }, { hwid: "" }, { license_id: "A530E3|" }]) {
    assert.equal((await sync({ license_id: "A530E3", ...other })).signature, "", JSON.stringify(other)); // nothing but answers to a program
  }
  process.env.GHOST_ODEME_DENEME = "0";
  assert.equal((await sync({ license_id: "A530E3" })).signature, ""); // a site without its key
});

scene("only Ghost Defender's server learns who bought", async () => {
  await back(await pay());
  process.env.GHOST_BUNDLE_CHECK_KEY = "shared";
  const ask = async (email, key) => (await send("/api/bundle/check-email", json({ email }, key ? { "X-Ghost-Bundle-Key": key } : {}))).json();
  assert.equal((await ask(TL.email.toUpperCase(), "shared")).eligible, true);
  assert.equal((await ask("somebody@ornek.test", "shared")).eligible, false);
  assert.equal((await ask(TL.email)).eligible, undefined);
});

test("form, contract and price list say the same as the payment code", () => {
  const docs = (name) => fs.readFileSync(path.join(__dirname, "..", "docs", name), "utf8").replace(/\r/g, "");
  const site = docs("index.html");
  const contract = docs("satis.html");
  const shown = new Function(`return ${site.match(/const BILL_PRICES = (\{[\s\S]*?\n {4}\});/)[1]}`)();
  const tr = (n) => n.toLocaleString("tr-TR");
  assert.deepEqual(Object.keys(shown), Object.keys(PLANS));
  for (const [tier, plan] of Object.entries(PLANS)) {
    for (const [cycle, spec] of Object.entries(plan.cycles)) {
      assert.deepEqual(shown[tier][cycle], { try: `₺${tr(spec.price_try)}`, usd: `$${tr(spec.price_usd)}` });
      assert.ok(contract.includes(`${tr(spec.price_try)} TL<span data-dolar hidden> ya da ${tr(spec.price_usd)} $</span>`), `${tier} ${cycle}`);
    }
  }
  assert.ok(contract.includes(`Son güncelleme: ${SOZLESME_TARIHI}.`));
  const form = site.slice(site.indexOf('id="ckForm"'), site.indexOf("</form>"));
  const names = [...form.matchAll(/ name="(\w+)"/g)].map((match) => match[1]).sort();
  assert.deepEqual(names, ["address", "city", "email", "hwid", "name", "phone", "store_name", "tax_id"]);
});
