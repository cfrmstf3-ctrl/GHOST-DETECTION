/**
 * Lightweight Online License Sync Endpoint (POST /api/license/sync)
 *
 * Allows installed Ghost Detection Pro PCs (when online, once per 24h or on manual click) to:
 *  1. Check if a license ID has been remotely revoked (via GHOST_REVOKED_LICENSE_IDS env var).
 *  2. Automatically pull a freshly signed GP2- renewal key if a subscription was extended
 *     (via GHOST_RENEWALS_JSON env var: {"OLD_LIC_ID": {"tier":"PRO","duration_days":31,"max_cameras":8}}).
 *
 * Offline-first guarantee: If the store has no internet, the local app continues working with its
 * offline Ed25519 GP2- key without interruption.
 */

const { issueSignedLicense } = require("../_lib/license");

module.exports = function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const licId = String(body.license_id || "").trim().toUpperCase();
  const hwid = String(body.hwid || "").replace(/\s+/g, "").toUpperCase();
  const tier = String(body.tier || "TRL").trim().toUpperCase();

  const revokedSet = new Set(
    String(process.env.GHOST_REVOKED_LICENSE_IDS || "")
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean)
  );

  if (licId && revokedSet.has(licId)) {
    return res.status(200).json({
      ok: true,
      status: "revoked",
      revoked: true,
      message: "Bu lisans iptal edildi veya iade edildi. Lütfen aboneliğinizi yenileyin.",
      renewed_key: null,
      server_time_utc: new Date().toISOString(),
    });
  }

  // Optional automated subscription renewal lookup (keyed by license_id or hwid)
  let renewedKey = null;
  let renewedExpires = null;
  try {
    const raw = process.env.GHOST_RENEWALS_JSON || "";
    if (raw) {
      const map = JSON.parse(raw);
      const spec = (licId && map[licId]) || (hwid && map[hwid]) || null;
      if (spec && typeof spec === "object") {
        const issued = issueSignedLicense({
          tier: spec.tier || tier,
          durationDays: Number(spec.duration_days || 31),
          maxCameras: Number(spec.max_cameras || 8),
          hwid: spec.bind_hwid === false ? "" : hwid,
        });
        if (issued.ok) {
          renewedKey = issued.license_key;
          renewedExpires = issued.expires_ymd;
        }
      }
    }
  } catch {
    // Ignore malformed optional override JSON
  }

  return res.status(200).json({
    ok: true,
    status: renewedKey ? "renewed" : "active",
    revoked: false,
    renewed_key: renewedKey,
    renewed_expires_ymd: renewedExpires,
    server_time_utc: new Date().toISOString(),
  });
};
