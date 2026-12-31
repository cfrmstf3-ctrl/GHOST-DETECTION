const { resultPage } = require("./_lib/page");
const { stripePayment, stripeSession } = require("./_lib/providers");
const { settle } = require("./_lib/settle");

/**
 * GET /api/checkout-result?session_id=cs_...: where Stripe sends the buyer after the payment. The licence is shown here,
 * also when the buyer is faster than Stripe's own notice (webhook/stripe.js); settle.js keeps it at one licence.
 */
module.exports = async function handler(req, res) {
  const session_id = new URL(req.url, "http://localhost").searchParams.get("session_id") || "";
  let result = { state: "unknown" };
  if (/^cs_\w{10,200}$/.test(session_id)) {
    try {
      const payment = stripePayment("checkout.session.completed", await stripeSession(session_id));
      result = payment ? await settle(payment) : { state: "waiting" };
    } catch (err) {
      console.error(`stripe result: ${err.message}`);
    }
  }
  return resultPage(res, result, { session_id });
};
