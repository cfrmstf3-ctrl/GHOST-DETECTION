/**
 * Ed25519 GP2 License Key Signer (Node.js native crypto).
 * Produces keys 100% byte-for-byte compatible with ai_engine/license_manager.py:
 *   GP2-<TIER>-<YYYYMMDD>-<NN>C-<ID6>-<SIGNATURE_BASE32_103>
 *
 * Security:
 *   The 32-byte Ed25519 private seed is ONLY read from process.env.GHOST_LICENSE_PRIVATE_KEY_HEX.
 *   Never hardcode or commit the private key.
 */

const crypto = require("crypto");

const BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
const ED25519_PKCS8_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");

function base32EncodeNoPad(buf) {
  let bits = 0;
  let value = 0;
  let out = "";
  for (let i = 0; i < buf.length; i++) {
    value = (value << 8) | buf[i];
    bits += 8;
    while (bits >= 5) {
      out += BASE32_ALPHABET[(value >>> (bits - 5)) & 31];
      bits -= 5;
    }
  }
  if (bits > 0) {
    out += BASE32_ALPHABET[(value << (5 - bits)) & 31];
  }
  return out;
}

function formatYmdUtc(dateObj) {
  const y = dateObj.getUTCFullYear();
  const m = String(dateObj.getUTCMonth() + 1).padStart(2, "0");
  const d = String(dateObj.getUTCDate()).padStart(2, "0");
  return `${y}${m}${d}`;
}

function canonicalPayload(tier, expiryYmd, maxCams, licId, hwidBind = "") {
  const bind = String(hwidBind || "").replace(/\s+/g, "").toUpperCase() || "*";
  const cams = String(Number(maxCams)).padStart(2, "0");
  return Buffer.from(`GP2|${tier}|${expiryYmd}|${cams}|${licId}|${bind}`, "utf8");
}

function issueSignedLicense({
  tier,
  durationDays,
  maxCameras,
  hwid = "",
  privateKeyHex = process.env.GHOST_LICENSE_PRIVATE_KEY_HEX || "",
}) {
  const seedHex = String(privateKeyHex || "").trim();
  if (!/^[0-9a-fA-F]{64}$/.test(seedHex)) {
    return {
      ok: false,
      error: "GHOST_LICENSE_PRIVATE_KEY_HEX ortam degiskeni tanimli degil.",
    };
  }
  const cleanTier = String(tier || "PRO").toUpperCase();
  const expiryYmd =
    cleanTier === "LFT" || Number(durationDays) >= 36000
      ? "20991231"
      : formatYmdUtc(new Date(Date.now() + Number(durationDays || 31) * 86400 * 1000));
  const licId = crypto.randomBytes(3).toString("hex").toUpperCase();
  const payload = canonicalPayload(cleanTier, expiryYmd, maxCameras, licId, hwid);

  const pkcs8Der = Buffer.concat([ED25519_PKCS8_PREFIX, Buffer.from(seedHex, "hex")]);
  const keyObj = crypto.createPrivateKey({ key: pkcs8Der, format: "der", type: "pkcs8" });
  const sig = crypto.sign(null, payload, keyObj);
  const sigB32 = base32EncodeNoPad(sig);
  const cams = String(Number(maxCameras)).padStart(2, "0");
  const key = `GP2-${cleanTier}-${expiryYmd}-${cams}C-${licId}-${sigB32}`;

  return {
    ok: true,
    license_key: key,
    tier: cleanTier,
    expires_ymd: expiryYmd,
    max_cameras: Number(maxCameras),
    license_id: licId,
    hwid_bound: Boolean(String(hwid || "").trim()),
  };
}

module.exports = { issueSignedLicense, canonicalPayload, base32EncodeNoPad };
