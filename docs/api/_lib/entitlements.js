/**
 * Who bought Ghost Detection, for the %50 discount in Ghost Defender's shop (api/bundle/check-email.js asks).
 * Kept in the order book's store under a keyed hash: the store itself holds no readable e-mail address.
 * GHOST_BUNDLE_VIP_EMAILS (comma separated) adds addresses by hand.
 */

const { PAID_SEC, keyedHash, redis, storeReady } = require("./orders");

const normalizeEmail = (raw) => String(raw || "").trim().toLowerCase();
const storeKey = (email) => `gd_entitlement:${keyedHash("ghost-entitlements", email)}`;

async function recordPaidEmail({ email, tier, licenseId, expiresYmd }) {
  try {
    await redis("SET", storeKey(normalizeEmail(email)), JSON.stringify({ tier, license_id: licenseId, expires_ymd: expiresYmd }), "EX", PAID_SEC);
  } catch (err) {
    console.error(`entitlement: ${err.message}`); // only a discount: it must not hold up the licence
  }
}

async function checkPaidEmail(raw) {
  const email = normalizeEmail(raw);
  if (!email.includes("@")) return { ok: true, eligible: false, discount_pct: 0, reason: "invalid_email" };
  const vip = String(process.env.GHOST_BUNDLE_VIP_EMAILS || "").split(",").map(normalizeEmail);
  if (vip.includes(email)) return { ok: true, eligible: true, discount_pct: 50, tier: "PRO", source: "vip_list" };
  const found = storeReady() ? await redis("GET", storeKey(email)) : null;
  if (!found) return { ok: true, eligible: false, discount_pct: 0, source: "none" };
  return { ok: true, eligible: true, discount_pct: 50, tier: JSON.parse(found).tier, source: "orders" };
}

module.exports = { recordPaidEmail, checkPaidEmail };
