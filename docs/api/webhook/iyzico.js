const { waitingToken } = require("../_lib/orders");
const { resultPage } = require("../_lib/page");
const { settleIyzico } = require("../_lib/settle");

/**
 * POST /api/webhook/iyzico, for two callers:
 *  - the buyer's browser, sent back from iyzico's payment page with a form field "token"; it gets a page to read;
 *  - iyzico's server (address set in the merchant panel): JSON about a payment form, or { paymentId, fraudStatus } at the
 *    end of a fraud check. Anything but 200 makes iyzico report again.
 * Neither is believed: the token only says which payment iyzico has to be asked about.
 */
module.exports = async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).send("Method not allowed");
  const body = (typeof req.body === "string" ? Object.fromEntries(new URLSearchParams(req.body)) : req.body) || {};
  const fromServer = Boolean(body.iyziEventType) || body.fraudStatus !== undefined;
  let token = String(body.token || "");
  let result;
  try {
    token ||= await waitingToken(body.paymentId);
    result = token ? await settleIyzico(token) : { state: "unknown" };
  } catch (err) {
    console.error(`iyzico: ${err.message}`);
    result = { state: "unknown", retry: true };
  }
  if (fromServer) return res.status(result.retry ? 503 : 200).json({ ok: !result.retry, state: result.state });
  return resultPage(res, result, { token });
};
