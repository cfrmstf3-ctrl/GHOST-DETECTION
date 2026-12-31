/**
 * Invoice records in Paraşüt or BizimHesap for sales in lira (%20 KDV is included in the price).
 * Settings in Vercel, one of the two:
 *   Paraşüt:    PARASUT_COMPANY_ID, PARASUT_CLIENT_ID, PARASUT_CLIENT_SECRET, PARASUT_USERNAME, PARASUT_PASSWORD
 *   BizimHesap: BIZIMHESAP_FIRM_ID, BIZIMHESAP_API_KEY
 * The record is a draft there: the seller turns it into the official e-Arşiv or e-Fatura.
 */

const VAT = 1.2;
const has = (...names) => names.every((name) => process.env[name]);
const today = () => new Date().toISOString().slice(0, 10);
const round = (n) => Number(n.toFixed(2));

function invoicingProvider() {
  if (has("PARASUT_COMPANY_ID", "PARASUT_CLIENT_ID", "PARASUT_CLIENT_SECRET", "PARASUT_USERNAME", "PARASUT_PASSWORD")) return "parasut";
  if (has("BIZIMHESAP_FIRM_ID", "BIZIMHESAP_API_KEY")) return "bizimhesap";
  return null;
}

async function post(url, token, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(10000),
  });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(String(data.error_description || data.error || `HTTP ${res.status}`));
  return data;
}

async function parasutInvoice({ title, buyer, item, note, total }) {
  const auth = await post("https://api.parasut.com/oauth/token", "", {
    grant_type: "password",
    client_id: process.env.PARASUT_CLIENT_ID,
    client_secret: process.env.PARASUT_CLIENT_SECRET,
    username: process.env.PARASUT_USERNAME,
    password: process.env.PARASUT_PASSWORD,
    redirect_uri: "urn:ietf:wg:oauth:2.0:oob",
  });
  const base = `https://api.parasut.com/v4/${process.env.PARASUT_COMPANY_ID}`;
  const contact = await post(`${base}/contacts`, auth.access_token, {
    data: {
      type: "contacts",
      attributes: {
        name: title,
        email: buyer.email,
        phone: buyer.phone,
        address: buyer.address,
        city: buyer.city,
        contact_type: buyer.tax_id.length === 10 ? "company" : "person",
        tax_number: buyer.tax_id,
        account_type: "customer",
      },
    },
  });
  const invoice = await post(`${base}/sales_invoices`, auth.access_token, {
    data: {
      type: "sales_invoices",
      attributes: { item_type: "invoice", description: note, issue_date: today(), due_date: today(), currency: "TRL" },
      relationships: {
        contact: { data: { id: String(contact.data.id), type: "contacts" } },
        details: {
          data: [{ type: "sales_invoice_details", attributes: { quantity: 1, unit_price: round(total / VAT), vat_rate: 20, description: item } }],
        },
      },
    },
  });
  return invoice.data.id;
}

async function bizimHesapInvoice({ title, buyer, item, note, total, ref, productId }) {
  const net = round(total / VAT);
  const sums = { net, tax: round(total - net), total, discount: "0.00" };
  const invoice = await post("https://bizimhesap.com/api/b2b/addinvoice", process.env.BIZIMHESAP_API_KEY, {
    firmId: process.env.BIZIMHESAP_FIRM_ID,
    invoiceNo: `GP-${ref}`,
    invoiceType: 3, // sales invoice
    note,
    dates: { invoiceDate: today(), dueDate: today() },
    customer: { customerId: buyer.email, title, taxNo: buyer.tax_id, email: buyer.email, phone: buyer.phone, address: `${buyer.address}, ${buyer.city}` },
    amounts: { currency: "TL", gross: net, ...sums },
    details: [{ productId, productName: item, quantity: 1, unitPrice: net, grossPrice: net, taxRate: 20, ...sums }],
  });
  return invoice.guid || invoice.invoiceNo;
}

/** Answers { ok, provider, invoice_id } or { ok: false, reason }: then the seller writes the invoice. */
async function createCustomerInvoice({ order, delivery, ref }) {
  const provider = invoicingProvider();
  if (!provider) return { ok: false, reason: "otomatik fatura kurulu değil" };
  if (order.currency !== "TRY") return { ok: false, reason: "dolarlı satış, KDV'si farklı olabilir" };
  const { plan, buyer } = order;
  const sale = {
    title: buyer.tax_id.length === 10 ? buyer.store : buyer.name,
    buyer,
    item: `Ghost Detection Pro lisansı: ${plan.name}, ${plan.cycle_name}, ${plan.max_cameras} kamera`,
    note: `Sipariş ${order.id}, ödeme ${ref}`,
    total: delivery.amount / 100,
    ref,
    productId: `GP2-${plan.tier}-${plan.cycle}`,
  };
  try {
    return { ok: true, provider, invoice_id: String(await (provider === "parasut" ? parasutInvoice(sale) : bizimHesapInvoice(sale))) };
  } catch (err) {
    return { ok: false, reason: `${provider}: ${err.message}` };
  }
}

module.exports = { createCustomerInvoice, invoicingProvider };
