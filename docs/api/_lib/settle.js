/**
 * From a confirmed payment to a delivered licence.
 *
 * The same payment is reported several times: by the buyer's browser, by the provider's server and by its repeats,
 * sometimes at the same moment. A lock lets one of them work, and every finished step is written into the order, so the
 * others find it done. One payment gives one licence, one invoice and one e-mail.
 *
 * Every function here answers { state, retry }: state is what the buyer is told (page.js), retry asks the provider to
 * report again because something is still open.
 */

const { recordPaidEmail } = require("./entitlements");
const { createCustomerInvoice } = require("./invoicing");
const { issueSignedLicense, licenseIdFor } = require("./license");
const { sendLicenseEmail, tellSeller } = require("./mailer");
const { loadOrder, saveOrder, lockOrder, unlockOrder, rememberWaiting } = require("./orders");
const { expiryText, money } = require("./plans");
const { iyzicoPayment } = require("./providers");

const WAIT_MS = 15000;
const GRACE_DAYS = 7; // somebody has to type in the key of a renewed subscription: the old one lasts a week longer

const now = () => new Date().toISOString();

function buyerLines({ id, buyer, hwid, terms }) {
  return [
    `Sipariş: ${id}`,
    `Alıcı: ${buyer.name || "-"}`,
    `Unvan: ${buyer.store || "-"}`,
    `Vergi / kimlik no: ${buyer.tax_id || "-"}`,
    `Adres: ${[buyer.address, buyer.city].filter(Boolean).join(", ") || "-"}`,
    `Telefon: ${buyer.phone || "-"}`,
    `E-posta: ${buyer.email}`,
    `Cihaz kodu: ${hwid || "yazılmadı, anahtar her bilgisayarda çalışır"}`,
    `Sözleşme onayı: ${terms.accepted_at} (${terms.version} tarihli metin)`,
  ];
}

async function runSteps(order, d, payment) {
  const { plan, buyer } = order;
  if (!d.license_key) {
    const issued = issueSignedLicense({
      tier: plan.tier,
      maxCameras: plan.max_cameras,
      hwid: order.hwid,
      durationDays: plan.duration_days + (order.renews ? GRACE_DAYS : 0),
      from: payment.at,
      licenseId: licenseIdFor(payment.ref),
    });
    if (!issued.ok) throw new Error(issued.error);
    Object.assign(d, { license_key: issued.license_key, license_id: issued.license_id, expires_ymd: issued.expires_ymd });
    Object.assign(buyer, payment.buyer);
    await saveOrder(order);
  }
  if (!d.mailed && (await sendLicenseEmail({ order, delivery: d, ref: payment.ref, renewal: payment.renewal })).ok) {
    d.mailed = now();
    await saveOrder(order);
  }
  if (!d.invoice) {
    d.invoice = "sonucu bilinmiyor, fatura programında kontrol edin"; // written first: a crash must not lead to a second invoice
    await saveOrder(order);
    const made = await createCustomerInvoice({ order, delivery: d, ref: payment.ref });
    d.invoice = made.ok ? `${made.provider}, kayıt ${made.invoice_id}` : `siz keseceksiniz (${made.reason})`;
    await saveOrder(order);
  }
  if (!d.reported) {
    await recordPaidEmail({ email: buyer.email, tier: plan.tier, licenseId: d.license_id, expiresYmd: d.expires_ymd });
    const told = await tellSeller({
      subject: `${payment.renewal ? "Yenilenen abonelik" : "Yeni satış"}: ${plan.name}, ${money(d.amount, d.currency)}`,
      lines: [
        `Paket: ${plan.name}, ${plan.cycle_name}, ${plan.max_cameras} kamera`,
        `Tahsilat: ${money(d.amount, d.currency)} (${payment.provider}, ödeme no ${payment.ref})`,
        `Fatura: ${d.invoice}`,
        ...buyerLines(order),
        `Lisans: ${d.license_key}`,
        `Geçerlilik: ${expiryText(d.expires_ymd)}`,
        d.mailed ? "Anahtar alıcıya e-postayla gitti." : "Anahtar alıcıya e-postayla GİTMEDİ. Birazdan yeniden denenir; gelmezse siz iletin.",
      ],
      key: `sale-${payment.ref}`,
    });
    if (told.ok) d.reported = now();
  }
  d.done = Boolean(d.mailed && d.reported);
  await saveOrder(order);
}

async function deliver(orderId, payment) {
  const until = Date.now() + WAIT_MS;
  let lock;
  for (;;) {
    const order = await loadOrder(orderId);
    const made = order.deliveries[payment.ref];
    if (made && made.done) return { state: "delivered", order, delivery: made };
    lock = await lockOrder(orderId);
    if (lock) break;
    if (Date.now() > until) {
      return made && made.license_key ? { state: "delivered", order, delivery: made, retry: true } : { state: "later", ref: payment.ref, retry: true };
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  try {
    const order = await loadOrder(orderId); // again: the one who had the lock may have finished
    const d = (order.deliveries[payment.ref] ||= { paid_at: new Date(payment.at).toISOString(), amount: payment.paid, currency: payment.currency });
    if (!d.done) await runSteps(order, d, payment);
    return { state: "delivered", order, delivery: d, retry: !d.done };
  } finally {
    await unlockOrder(lock);
  }
}

/** Money has arrived. Whatever happens now, either the buyer gets the licence or the seller hears about it. */
async function settle(payment) {
  const paidLine = `Ödeme: ${money(payment.paid, payment.currency)} (${payment.provider}, ödeme no ${payment.ref})`;
  try {
    const order = await loadOrder(payment.orderId);
    const rightAmount = payment.renewal || (order && payment.price === order.amount && payment.paid >= order.amount);
    if (order && payment.genuine && payment.currency === order.currency && rightAmount) return await deliver(order.id, payment);

    const told = await tellSeller({
      subject: "Ödeme siparişle eşleşmedi, lisans verilmedi",
      lines: [
        paidLine,
        order ? `Siparişin tutarı: ${money(order.amount, order.currency)}` : `Sipariş bulunamadı: ${payment.orderId || "-"}`,
        payment.genuine ? "" : "Ödeme kuruluşunun imzası tutmadı.",
        ...(order ? buyerLines(order) : []),
        "Ödemeyi ödeme kuruluşunun panelinden kontrol edin; doğruysa anahtarı siz verin, değilse iade edin.",
      ],
      key: `mismatch-${payment.ref}`,
    });
    return { state: "mismatch", ref: payment.ref, retry: !told.ok };
  } catch (err) {
    console.error(`payment ${payment.ref}: ${err.message}`);
    await tellSeller({
      subject: "Ödeme alındı, lisans henüz verilemedi",
      lines: [paidLine, `Sipariş: ${payment.orderId || "-"}`, `Hata: ${err.message}`, "Ödeme kuruluşu haber verdikçe yeniden denenir. Yarım saat içinde satış e-postası gelmezse anahtarı siz verin."],
      key: `failed-${payment.ref}`,
    });
    return { state: "later", ref: payment.ref, retry: true };
  }
}

/** The buyer comes back from iyzico's page, or iyzico's server reports: both only bring the token of the payment form. */
async function settleIyzico(token) {
  const found = await iyzicoPayment(token);
  if (found.state === "paid") return settle(found.payment);
  if (found.state === "waiting") {
    await rememberWaiting(found.ref, token);
    await tellSeller({
      subject: "iyzico bir ödemeyi inceliyor",
      lines: [`Ödeme no: ${found.ref}`, "Onaylanınca lisans kendiliğinden gider. iyzico panelinde onaylandığı hâlde gitmezse anahtarı siz verin."],
      key: `waiting-${found.ref}`,
    });
  }
  return { ...found, retry: found.state === "unknown" };
}

module.exports = { settle, settleIyzico };
