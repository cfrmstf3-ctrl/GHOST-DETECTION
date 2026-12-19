/**
 * Turkish e-Arşiv / e-Fatura Auto-Invoicing Adapter (Paraşüt + BizimHesap)
 * Zero external npm dependencies (native Node.js fetch).
 *
 * Configure EITHER Paraşüt OR BizimHesap in Vercel Environment Variables:
 *   Paraşüt:
 *     PARASUT_COMPANY_ID, PARASUT_CLIENT_ID, PARASUT_CLIENT_SECRET,
 *     PARASUT_USERNAME, PARASUT_PASSWORD
 *   BizimHesap:
 *     BIZIMHESAP_FIRM_ID, BIZIMHESAP_API_KEY
 */

function invoicingProvider() {
  if (
    process.env.PARASUT_COMPANY_ID &&
    process.env.PARASUT_CLIENT_ID &&
    process.env.PARASUT_CLIENT_SECRET &&
    process.env.PARASUT_USERNAME &&
    process.env.PARASUT_PASSWORD
  ) {
    return "parasut";
  }
  if (process.env.BIZIMHESAP_FIRM_ID && process.env.BIZIMHESAP_API_KEY) {
    return "bizimhesap";
  }
  return null;
}

function todayYmd() {
  return new Date().toISOString().slice(0, 10);
}

/* ---------------- Paraşüt v4 API ---------------- */

async function createParasutInvoice({ customerName, email, taxId, plan, currency, amountTotal, paymentRef }) {
  const tokenRes = await fetch("https://api.parasut.com/oauth/token", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      grant_type: "password",
      client_id: process.env.PARASUT_CLIENT_ID,
      client_secret: process.env.PARASUT_CLIENT_SECRET,
      username: process.env.PARASUT_USERNAME,
      password: process.env.PARASUT_PASSWORD,
      redirect_uri: "urn:ietf:wg:oauth:2.0:oob",
    }),
  });
  const tokenData = await tokenRes.json();
  if (!tokenRes.ok || !tokenData.access_token) {
    return { ok: false, provider: "parasut", error: tokenData.error_description || "parasut_auth_failed" };
  }

  const companyId = process.env.PARASUT_COMPANY_ID;
  const authHeader = {
    Authorization: `Bearer ${tokenData.access_token}`,
    "Content-Type": "application/json",
  };

  // 1. Create customer contact
  const contactRes = await fetch(`https://api.parasut.com/v4/${companyId}/contacts`, {
    method: "POST",
    headers: authHeader,
    body: JSON.stringify({
      data: {
        type: "contacts",
        attributes: {
          email: email || "",
          name: customerName || "Mağaza Müşterisi",
          contact_type: taxId && taxId.length === 10 ? "company" : "person",
          tax_number: taxId || "11111111111",
          account_type: "customer",
        },
      },
    }),
  });
  const contactJson = await contactRes.json();
  const contactId = contactJson && contactJson.data && contactJson.data.id;
  if (!contactRes.ok || !contactId) {
    return { ok: false, provider: "parasut", error: "parasut_contact_failed" };
  }

  // 2. Create sales invoice (20% KDV included -> net unit_price = total / 1.20)
  const netPrice = Number((Number(amountTotal) / 1.2).toFixed(2));
  const curCode = String(currency || "TRY").toUpperCase() === "USD" ? "USD" : "TRL";
  const invRes = await fetch(`https://api.parasut.com/v4/${companyId}/sales_invoices`, {
    method: "POST",
    headers: authHeader,
    body: JSON.stringify({
      data: {
        type: "sales_invoices",
        attributes: {
          item_type: "invoice",
          description: `Ghost Detection Pro — ${plan.name} (${plan.cycle_label}) [Ref: ${paymentRef || "-"}]`,
          issue_date: todayYmd(),
          due_date: todayYmd(),
          currency: curCode,
          withholding_rate: 0,
          vat_withholding_rate: 0,
        },
        relationships: {
          contact: { data: { id: String(contactId), type: "contacts" } },
          details: {
            data: [
              {
                type: "sales_invoice_details",
                attributes: {
                  quantity: 1,
                  unit_price: netPrice,
                  vat_rate: 20,
                  description: `Ghost Detection Pro ${plan.name} (${plan.max_cameras} Kamera)`,
                },
              },
            ],
          },
        },
      },
    }),
  });
  const invJson = await invRes.json();
  const invId = invJson && invJson.data && invJson.data.id;
  if (!invRes.ok || !invId) {
    return { ok: false, provider: "parasut", error: "parasut_invoice_failed" };
  }
  return { ok: true, provider: "parasut", invoice_id: String(invId) };
}

/* ---------------- BizimHesap B2B API ---------------- */

async function createBizimHesapInvoice({ customerName, email, taxId, plan, currency, amountTotal, paymentRef }) {
  const total = Number(Number(amountTotal).toFixed(2));
  const net = Number((total / 1.2).toFixed(2));
  const tax = Number((total - net).toFixed(2));
  const cur = String(currency || "TRY").toUpperCase() === "USD" ? "USD" : "TL";

  const payload = {
    firmId: process.env.BIZIMHESAP_FIRM_ID,
    invoiceNo: `GP-${Date.now().toString().slice(-8)}`,
    invoiceType: 3, // Sales invoice (Satış Faturası)
    note: `Ghost Detection Pro — ${plan.name} (${plan.cycle_label}) Ref: ${paymentRef || "-"}`,
    dates: { invoiceDate: todayYmd(), dueDate: todayYmd() },
    customer: {
      customerId: email || `C-${Date.now()}`,
      title: customerName || "Mağaza Müşterisi",
      taxNo: taxId || "11111111111",
      email: email || "",
      address: "Türkiye (Dijital Yazılım Lisansı)",
    },
    amounts: { currency: cur, gross: net, discount: "0.00", net, tax, total },
    details: [
      {
        productId: `GP2-${plan.tier}-${plan.cycle}`,
        productName: `Ghost Detection Pro — ${plan.name} (${plan.cycle_label})`,
        quantity: 1,
        unitPrice: net,
        grossPrice: net,
        discount: "0.00",
        net,
        taxRate: 20,
        tax,
        total,
      },
    ],
  };

  const res = await fetch("https://bizimhesap.com/api/b2b/addinvoice", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${process.env.BIZIMHESAP_API_KEY}`,
    },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.error) {
    return { ok: false, provider: "bizimhesap", error: data.error || "bizimhesap_invoice_failed" };
  }
  return {
    ok: true,
    provider: "bizimhesap",
    invoice_id: String(data.guid || data.invoiceNo || payload.invoiceNo),
    invoice_url: data.url || null,
  };
}

async function createCustomerInvoice(params) {
  const prov = invoicingProvider();
  if (!prov) {
    return { ok: false, skipped: true, reason: "invoicing_not_configured" };
  }
  try {
    if (prov === "parasut") return await createParasutInvoice(params);
    if (prov === "bizimhesap") return await createBizimHesapInvoice(params);
    return { ok: false, skipped: true, reason: "unknown_provider" };
  } catch (err) {
    return { ok: false, provider: prov, error: String(err.message || err) };
  }
}

module.exports = { createCustomerInvoice, invoicingProvider };
