/**
 * Cross-Product Email Entitlement Bridge (Ghost Detection -> Ghost Defender %50 Discount).
 *
 * Stores SHA-256(normalized_email) when a customer completes a Ghost Detection purchase so
 * Ghost Defender automatically applies %50 OFF whenever that SAME email logs in or checks out.
 *
 * Backends supported automatically (zero npm dependencies):
 *   1) Upstash Redis / Vercel KV (UPSTASH_REDIS_REST_URL + UPSTASH_REDIS_REST_TOKEN)
 *   2) Firebase Firestore (`ghost-detection-2413b`, collection `bundle_entitlements/{sha256}`)
 *   3) Optional GHOST_BUNDLE_VIP_EMAILS comma-separated allowlist (testing / manual grants)
 */

const crypto = require("crypto");

const DETECTION_FIREBASE_PROJECT = process.env.GHOST_DETECTION_FIREBASE_PROJECT || "ghost-detection-2413b";
const _memCache = new Map();

function normalizeEmail(raw) {
  return String(raw || "").trim().toLowerCase();
}

function emailHash(raw) {
  const clean = normalizeEmail(raw);
  if (!clean || !clean.includes("@")) return "";
  return crypto.createHash("sha256").update(clean).digest("hex");
}

async function recordPaidEmail({ email, tier = "PRO", licenseId = "", expiresYmd = "" }) {
  const hash = emailHash(email);
  if (!hash) return { ok: false, reason: "invalid_email" };

  const record = {
    product: "GHOST_DETECTION",
    tier: String(tier || "PRO").toUpperCase(),
    license_id: String(licenseId || ""),
    expires_ymd: String(expiresYmd || ""),
    discount_pct: 50,
    updated_at: new Date().toISOString(),
  };
  _memCache.set(hash, record);

  const results = { memory: true, kv: false, firestore: false };

  // 1) Upstash / Vercel KV (optional)
  const kvUrl = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL || "";
  const kvTok = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN || "";
  if (kvUrl && kvTok) {
    try {
      const r = await fetch(`${kvUrl.replace(/\/+$/, "")}/set/gd_entitlement:${hash}/${encodeURIComponent(JSON.stringify(record))}`, {
        method: "POST",
        headers: { Authorization: `Bearer ${kvTok}` },
      });
      results.kv = r.ok;
    } catch {}
  }

  // 2) Firebase Firestore REST API (`ghost-detection-2413b` -> `bundle_entitlements/{hash}`)
  try {
    const fsUrl = `https://firestore.googleapis.com/v1/projects/${DETECTION_FIREBASE_PROJECT}/databases/(default)/documents/bundle_entitlements/${hash}`;
    const headers = { "Content-Type": "application/json" };
    if (process.env.FIREBASE_REST_AUTH_TOKEN) {
      headers.Authorization = `Bearer ${process.env.FIREBASE_REST_AUTH_TOKEN}`;
    }
    const r = await fetch(fsUrl, {
      method: "PATCH",
      headers,
      body: JSON.stringify({
        fields: {
          product: { stringValue: record.product },
          tier: { stringValue: record.tier },
          license_id: { stringValue: record.license_id },
          expires_ymd: { stringValue: record.expires_ymd },
          discount_pct: { integerValue: "50" },
          updated_at: { stringValue: record.updated_at },
        },
      }),
    });
    results.firestore = r.ok;
  } catch {}

  return { ok: true, hash, results };
}

async function checkPaidEmail(email) {
  const clean = normalizeEmail(email);
  const hash = emailHash(clean);
  if (!hash) {
    return { ok: true, eligible: false, discount_pct: 0, reason: "invalid_email" };
  }

  // 0) Optional manual VIP / test email list
  const vipRaw = String(process.env.GHOST_BUNDLE_VIP_EMAILS || "");
  if (vipRaw) {
    const vips = vipRaw.split(",").map((v) => normalizeEmail(v)).filter(Boolean);
    if (vips.includes(clean)) {
      return { ok: true, eligible: true, discount_pct: 50, tier: "PRO", source: "vip_list" };
    }
  }

  // 1) Warm in-memory cache
  const hit = _memCache.get(hash);
  if (hit) {
    return { ok: true, eligible: true, discount_pct: 50, tier: hit.tier, source: "memory" };
  }

  // 2) Upstash / Vercel KV
  const kvUrl = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL || "";
  const kvTok = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN || "";
  if (kvUrl && kvTok) {
    try {
      const r = await fetch(`${kvUrl.replace(/\/+$/, "")}/get/gd_entitlement:${hash}`, {
        headers: { Authorization: `Bearer ${kvTok}` },
      });
      if (r.ok) {
        const j = await r.json();
        if (j && j.result) {
          const parsed = typeof j.result === "string" ? JSON.parse(j.result) : j.result;
          return { ok: true, eligible: true, discount_pct: 50, tier: parsed.tier || "PRO", source: "kv" };
        }
      }
    } catch {}
  }

  // 3) Firebase Firestore (`ghost-detection-2413b` -> `bundle_entitlements/{hash}`)
  try {
    const fsUrl = `https://firestore.googleapis.com/v1/projects/${DETECTION_FIREBASE_PROJECT}/databases/(default)/documents/bundle_entitlements/${hash}`;
    const r = await fetch(fsUrl);
    if (r.ok) {
      const doc = await r.json();
      const fields = (doc && doc.fields) || {};
      const tier = (fields.tier && fields.tier.stringValue) || "PRO";
      return { ok: true, eligible: true, discount_pct: 50, tier, source: "firestore" };
    }
  } catch {}

  return { ok: true, eligible: false, discount_pct: 0, source: "none" };
}

module.exports = { normalizeEmail, emailHash, recordPaidEmail, checkPaidEmail };
