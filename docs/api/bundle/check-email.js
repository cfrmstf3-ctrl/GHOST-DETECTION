const { checkPaidEmail } = require("../_lib/entitlements");

/**
 * GET /api/bundle/check-email?email=musteri@mail.com
 * Called by Ghost Defender web/checkout to auto-apply %50 OFF when the SAME email purchased Ghost Detection.
 */
module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();

  let email = "";
  if (req.method === "POST") {
    const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
    email = String(body.email || "");
  } else {
    email = String((req.query && req.query.email) || "");
  }

  const out = await checkPaidEmail(email);
  return res.status(200).json(out);
};
