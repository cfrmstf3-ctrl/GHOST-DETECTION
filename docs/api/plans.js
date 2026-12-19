const { PLANS } = require("./_lib/plans");
const { providerStatus } = require("./_lib/providers");

module.exports = function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "GET") return res.status(405).json({ ok: false, error: "Method not allowed" });

  return res.status(200).json({
    ok: true,
    plans: PLANS,
    providers: providerStatus(),
  });
};
