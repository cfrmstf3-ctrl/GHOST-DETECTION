const { trialMode } = require("../_lib/license");
const { stripePayment, verifyStripeSignature } = require("../_lib/providers");
const { settle } = require("../_lib/settle");

/** The signature covers the exact bytes: the stream is read before anybody touches the parsed req.body. */
async function rawBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(Buffer.from(chunk));
  return Buffer.concat(chunks).toString("utf8");
}

/** POST /api/webhook/stripe: Stripe's events. Anything but 2xx makes Stripe send the event again. */
module.exports = async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });
  const raw = await rawBody(req);
  if (!verifyStripeSignature(raw, req.headers["stripe-signature"], process.env.STRIPE_WEBHOOK_SECRET)) {
    return res.status(400).json({ ok: false, error: "Invalid Stripe signature" });
  }
  const event = JSON.parse(raw);
  const payment = event.livemode === !trialMode() && stripePayment(event.type, event.data.object);
  if (!payment) return res.status(200).json({ ok: true, ignored: event.type });
  const result = await settle(payment);
  return res.status(result.retry ? 503 : 200).json({ ok: !result.retry, state: result.state });
};

module.exports.config = { api: { bodyParser: false } };
