/**
 * The order book: one record per purchase. What was ordered and by whom, when the contract was accepted, and what has
 * been delivered for every payment.
 *
 * It lives in Upstash Redis (Vercel: Storage > Upstash for Redis fills in the two settings by itself). A record is
 * encrypted before it leaves this function: AES-256-GCM with a key derived from the licence signing key.
 */

const crypto = require("crypto");
const { signingKeyHex } = require("./license");

const DAY_SEC = 86400;
const PAID_SEC = 3 * 366 * DAY_SEC; // three years, as the contract and the privacy page say
const UNPAID_SEC = 30 * DAY_SEC;
const LOCK_SEC = 60;
const MAX_ORDERS_PER_HOUR = 20;

const storeUrl = () => process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL || "";
const storeToken = () => process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN || "";
const storeReady = () => Boolean(storeUrl() && storeToken());

async function redis(...command) {
  const res = await fetch(storeUrl(), {
    method: "POST",
    headers: { Authorization: `Bearer ${storeToken()}`, "Content-Type": "application/json" },
    body: JSON.stringify(command),
    signal: AbortSignal.timeout(5000),
  });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(`order book: ${data.error || res.status}`);
  return data.result;
}

const derivedKey = (purpose) => Buffer.from(crypto.hkdfSync("sha256", Buffer.from(signingKeyHex(), "hex"), "", purpose, 32));
const keyedHash = (purpose, text) => crypto.createHmac("sha256", derivedKey(purpose)).update(text).digest("hex");

function seal(order) {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", derivedKey("ghost-orders"), iv);
  cipher.setAAD(Buffer.from(order.id));
  const text = Buffer.concat([cipher.update(JSON.stringify(order), "utf8"), cipher.final()]);
  return Buffer.concat([iv, cipher.getAuthTag(), text]).toString("base64");
}

function unseal(id, sealed) {
  const raw = Buffer.from(sealed, "base64");
  const decipher = crypto.createDecipheriv("aes-256-gcm", derivedKey("ghost-orders"), raw.subarray(0, 12));
  decipher.setAAD(Buffer.from(id));
  decipher.setAuthTag(raw.subarray(12, 28));
  return JSON.parse(Buffer.concat([decipher.update(raw.subarray(28)), decipher.final()]).toString("utf8"));
}

async function saveOrder(order) {
  const keep = Object.keys(order.deliveries).length ? PAID_SEC : UNPAID_SEC;
  await redis("SET", `gd_order:${order.id}`, seal(order), "EX", keep);
  return order;
}

const createOrder = (fields) =>
  saveOrder({ id: `GD-${crypto.randomBytes(10).toString("hex").toUpperCase()}`, created: new Date().toISOString(), ...fields, deliveries: {} });

async function loadOrder(id) {
  if (!/^GD-[0-9A-F]{20}$/.test(String(id || ""))) return null;
  const sealed = await redis("GET", `gd_order:${id}`);
  return sealed ? unseal(id, sealed) : null;
}

async function lockOrder(id) {
  const since = Date.now();
  return (await redis("SET", `gd_lock:${id}`, "1", "NX", "EX", LOCK_SEC)) ? { id, since } : null;
}

/** Near its end the lock may already belong to somebody else: then it is left to run out. */
async function unlockOrder(lock) {
  if (Date.now() - lock.since < (LOCK_SEC - 10) * 1000) await redis("DEL", `gd_lock:${lock.id}`).catch(() => {});
}

/** iyzico reports the end of a fraud check with the payment number alone; the result is read with the token. */
const rememberWaiting = (paymentId, token) => redis("SET", `gd_wait:${paymentId}`, token, "EX", UNPAID_SEC);
const waitingToken = async (paymentId) => (/^\d{1,30}$/.test(String(paymentId || "")) && (await redis("GET", `gd_wait:${paymentId}`))) || "";

async function tooManyOrders(ip) {
  const key = `gd_rate:${keyedHash("ghost-rate", ip).slice(0, 32)}`;
  const count = await redis("INCR", key);
  if (count === 1) await redis("EXPIRE", key, 3600);
  return count > MAX_ORDERS_PER_HOUR;
}

module.exports = {
  PAID_SEC, storeReady, redis, keyedHash, createOrder, loadOrder, saveOrder, lockOrder, unlockOrder, rememberWaiting, waitingToken, tooManyOrders,
};
