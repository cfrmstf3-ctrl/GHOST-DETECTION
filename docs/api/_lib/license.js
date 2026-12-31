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
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

// PUBLIC keys only; must match ai_engine/vendor_signing.py and ai_engine/license_manager.py.
const VENDOR_PUBLIC_KEY_HEX = Buffer.from("8lVuGrJUUHc+zub95nUg1CI33iPHg2UQJUnsxT6eLC4=", "base64").toString("hex");
const GP2_BILLING_PUBLIC_KEY_HEX = "4844d71485782ee3c0eb02edfb9ae5301ec8c624894dd185481d079c167f40b9";
// Any cryptographically signed Ghost Detection key (paid tiers + signed TRL keys).
const ANY_SIGNED_KEY_RE = /^(GP2?)-(STD|PRO|ENT|LFT|TRL)-(\d{8})-(\d{2})C-([A-Z0-9]{6})-([A-Z2-7]{103})$/;

/** Trial purchases (GHOST_ODEME_DENEME=1, sandbox money) are signed with this well-known key, which the program refuses. */
const TRIAL_KEY_HEX = crypto.createHash("sha256").update("ghost-odeme-deneme").digest("hex");
const trialMode = () => process.env.GHOST_ODEME_DENEME === "1";

function signingKeyHex() {
  if (trialMode()) return TRIAL_KEY_HEX;
  const hex = String(process.env.GHOST_LICENSE_PRIVATE_KEY_HEX || "").trim();
  return /^[0-9a-fA-F]{64}$/.test(hex) ? hex : "";
}

const privateKey = (seedHex) =>
  crypto.createPrivateKey({ key: Buffer.concat([ED25519_PKCS8_PREFIX, Buffer.from(seedHex, "hex")]), format: "der", type: "pkcs8" });

/** False also for a key the program does not know: it would refuse every licence sold with it. */
function signerReady() {
  if (trialMode()) return true;
  const hex = signingKeyHex();
  if (!hex) return false;
  const publicHex = crypto.createPublicKey(privateKey(hex)).export({ format: "der", type: "spki" }).subarray(-32).toString("hex");
  return [VENDOR_PUBLIC_KEY_HEX, GP2_BILLING_PUBLIC_KEY_HEX].includes(publicHex);
}

/** The same payment always gets the same licence number. */
const licenseIdFor = (paymentRef) =>
  crypto.createHmac("sha256", signingKeyHex()).update(`licence|${paymentRef}`).digest("hex").slice(0, 6).toUpperCase();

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

function base32Decode(text) {
  let bits = 0;
  let value = 0;
  const out = [];
  for (const ch of text) {
    value = ((value << 5) | BASE32_ALPHABET.indexOf(ch)) & 0xfff;
    bits += 5;
    if (bits >= 8) {
      out.push((value >>> (bits - 8)) & 255);
      bits -= 8;
    }
  }
  return Buffer.from(out);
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
  privateKeyHex = signingKeyHex(),
  licenseId = crypto.randomBytes(3).toString("hex").toUpperCase(),
  from = Date.now(),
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
      : formatYmdUtc(new Date(from + Number(durationDays || 31) * 86400 * 1000));
  const licId = licenseId;
  const payload = canonicalPayload(cleanTier, expiryYmd, maxCameras, licId, hwid);

  const sig = crypto.sign(null, payload, privateKey(seedHex));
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

/** Licences whose money was given back: the setting holds their numbers, separated by commas. */
const isRevoked = (licenseId) =>
  Boolean(licenseId) && String(process.env.GHOST_REVOKED_LICENSE_IDS || "").toUpperCase().split(/[\s,;]+/).includes(licenseId);

/** What the site says of a licence, in the words the program checks (`licence_answer` in ai_engine/license_manager.py). `question` is
 * a random number of the program: no answer can be used a second time. */
function signAnswer(status, licenseId, hwid, question) {
  const words = `GHOST-LICENCE-1|${status}|${licenseId}|${hwid}|${question}`;
  if (!signingKeyHex() || !/^GHOST-LICENCE-1\|[a-z]+\|[A-Z0-9]{6}\|GHOST(-[0-9A-F]{4}){3}\|[0-9a-f]{32}$/.test(words)) return "";
  return crypto.sign(null, Buffer.from(words), privateKey(signingKeyHex())).toString("base64");
}

/** Verify any Ed25519-signed Ghost Detection key (STD/PRO/ENT/LFT/TRL) and return parsed metadata. */
function verifyAnySignedLicenseKey(
  keyRaw,
  hwidRaw = "",
  publicKeysHex = { GP: [VENDOR_PUBLIC_KEY_HEX], GP2: [VENDOR_PUBLIC_KEY_HEX, GP2_BILLING_PUBLIC_KEY_HEX] }
) {
  const m = String(keyRaw || "").replace(/\s+/g, "").toUpperCase().match(ANY_SIGNED_KEY_RE);
  if (!m) return { valid: false, reason: "invalid_format" };
  const [, prefix, tier, expiryYmd, cams, licId, sigB32] = m;
  if (expiryYmd < formatYmdUtc(new Date())) return { valid: false, reason: "expired", license_id: licId, tier };
  if (isRevoked(licId)) return { valid: false, reason: "revoked", license_id: licId, tier };

  const sig = base32Decode(sigB32);
  const scheme = prefix === "GP2" ? "GP2" : "GPLIC1";
  const hwid = String(hwidRaw || "").replace(/\s+/g, "").toUpperCase();
  const payloads = ["*", hwid].filter(Boolean).map((bind) =>
    Buffer.from(`${scheme}|${tier}|${expiryYmd}|${cams}|${licId}|${bind}`, "utf8")
  );
  const sigOk = publicKeysHex[prefix].some((hex) => {
    const key = crypto.createPublicKey({
      key: Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(hex, "hex")]),
      format: "der",
      type: "spki",
    });
    return payloads.some((payload) => crypto.verify(null, payload, key, sig));
  });
  if (!sigOk) return { valid: false, reason: "bad_signature", license_id: licId, tier };
  return {
    valid: true,
    license_id: licId,
    tier,
    is_paid: tier !== "TRL",
    expires_ymd: expiryYmd,
    max_cameras: Number(cams),
  };
}

module.exports = {
  trialMode, signingKeyHex, signerReady, licenseIdFor, issueSignedLicense, isRevoked, signAnswer, verifyAnySignedLicenseKey, canonicalPayload,
  base32EncodeNoPad,
};
