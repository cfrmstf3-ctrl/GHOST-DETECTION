const crypto = require("crypto");
const { checkPaidEmail } = require("../_lib/entitlements");

/**
 * POST /api/bundle/check-email  { "email": "..." }  with the header X-Ghost-Bundle-Key
 * Tells Ghost Defender's own server whether this address bought Ghost Detection (%50 off).
 * Without the shared key (env GHOST_BUNDLE_CHECK_KEY on both servers) nothing is answered:
 * whether somebody is a customer is personal data and must not be open to everybody.
 */
function keyMatches(given) {
  const expected = process.env.GHOST_BUNDLE_CHECK_KEY || "";
  const digest = text => crypto.createHash("sha256").update(text).digest();
  return Boolean(expected) && crypto.timingSafeEqual(digest(String(given || "")), digest(expected));
}

module.exports = async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });
  if (!keyMatches(req.headers["x-ghost-bundle-key"])) return res.status(403).json({ ok: false, error: "Forbidden" });

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  return res.status(200).json(await checkPaidEmail(String(body.email || "")));
};
