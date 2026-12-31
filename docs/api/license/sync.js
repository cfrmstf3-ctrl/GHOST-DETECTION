/**
 * POST /api/license/sync {license_id, hwid, question}: the installed program asks once a day what became of its licence.
 *  - "revoked": the number of the licence is in GHOST_REVOKED_LICENSE_IDS (separated by commas), for example after a refund.
 *  - "renewed": the code of the computer is in GHOST_RENEWALS_JSON,
 *    {"GHOST-XXXX-XXXX-XXXX": {"tier": "PRO", "duration_days": 31, "max_cameras": 8}}. The new key keeps the number of the licence
 *    and works on that computer only. The program takes it in the last 14 days of the old one: the licence goes on for as long as
 *    the entry stands.
 *  - "active": neither.
 * The program believes nothing that is not signed, and without an answer it goes on working.
 */

const { isRevoked, issueSignedLicense, signAnswer } = require("../_lib/license");

/** By the code of the computer only: the number of a licence has six characters and can be guessed. */
function renewedKey(licenseId, hwid) {
  let entries;
  try {
    entries = JSON.parse(process.env.GHOST_RENEWALS_JSON || "{}");
  } catch {
    return ""; // a slip in the setting
  }
  if (!/^GHOST(-[0-9A-F]{4}){3}$/.test(hwid) || !entries?.[hwid]) return "";
  const { tier = "PRO", duration_days: durationDays = 31, max_cameras: maxCameras = 8 } = entries[hwid];
  const known = /^[0-9A-F]{6}$/.test(licenseId) ? { licenseId } : {};
  return issueSignedLicense({ tier, durationDays, maxCameras, hwid, ...known }).license_key || "";
}

module.exports = function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const licenseId = String(body.license_id || "").trim().toUpperCase();
  const hwid = String(body.hwid || "").trim().toUpperCase();

  const renewed = isRevoked(licenseId) ? "" : renewedKey(licenseId, hwid);
  const status = isRevoked(licenseId) ? "revoked" : renewed ? "renewed" : "active";
  return res.status(200).json({ ok: true, status, renewed_key: renewed, signature: signAnswer(status, licenseId, hwid, String(body.question || "")) });
};
