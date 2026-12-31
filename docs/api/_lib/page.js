/** The pages a buyer sees after paying (iyzico's callback and Stripe's return address). */

const { trialMode } = require("./license");
const { expiryText } = require("./plans");

const escapeHtml = (s) => String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const OTHER = {
  waiting: ["Ödemeniz inceleniyor", "Ödeme kuruluşu ödemenizi henüz onaylamadı. Onaylayınca lisans anahtarınız e-postayla gelir. Yeniden ödemeyin."],
  refused: ["Ödeme tamamlanmadı", "Lisans verilmedi. Ana sayfadan yeniden deneyebilir ya da başka bir kart kullanabilirsiniz."],
  mismatch: ["Ödemeniz elle kontrol edilecek", "Ödeme siparişinizle kendiliğinden eşleşmedi. Satıcıya haber verdik, en geç 1 iş günü içinde size yazacak. Yeniden ödemeyin."],
  later: ["Ödemeniz alındı, lisansınız hazırlanıyor", "Anahtarınız birazdan e-postayla gelir. Hemen görmek için aşağıdaki düğmeyle yenileyin. Yeniden ödemeyin."],
  unknown: ["Ödemenin sonucu okunamadı", "Kartınızdan para çekildiyse yeniden ödemeyin, aşağıdaki düğmeyle yenileyin. Sonuç yine gelmezse satıcıya yazın."],
};

function delivered({ order, delivery }) {
  const { plan, buyer } = order;
  return `
    <p>Paket: <b>${escapeHtml(plan.name)}, ${escapeHtml(plan.cycle_name)}</b>, ${plan.max_cameras} kamera. Geçerlilik: <b>${expiryText(delivery.expires_ymd)}</b></p>
    <p>Lisans anahtarınız:</p>
    <code>${escapeHtml(delivery.license_key)}</code>
    ${trialMode() ? "<p><b>Bu bir denemedir.</b> Para çekilmedi, bu anahtar programda çalışmaz.</p>" : ""}
    <p>${delivery.mailed ? `Anahtar <b>${escapeHtml(buyer.email)}</b> adresine de gönderildi.` : "E-posta henüz gönderilemedi. Anahtarı şimdi kopyalayıp saklayın."} Faturanız ayrıca e-postayla gelir.</p>
    <p>Programın panelinde <b>Ayarlar</b> sayfasını açın, <b>Lisans gir</b> düğmesine basın ve anahtarı yapıştırın.</p>`;
}

/** again: the address or the token with which the same page can be asked for once more. */
function resultPage(res, result, again = {}) {
  const [title, text] = result.state === "delivered" ? ["Ödemeniz alındı", ""] : OTHER[result.state] || OTHER.unknown;
  const retry = ["later", "unknown"].includes(result.state)
    ? `<form method="${again.token ? "post" : "get"}">${Object.entries(again).map(([k, v]) => `<input type="hidden" name="${escapeHtml(k)}" value="${escapeHtml(v)}">`).join("")}<button>Yenile</button></form>`
    : "";
  const body = result.state === "delivered"
    ? delivered(result)
    : `<p>${text}</p>${result.reason ? `<p>Ödeme kuruluşunun açıklaması: ${escapeHtml(result.reason)}</p>` : ""}${result.ref ? `<p>Ödeme no: ${escapeHtml(result.ref)}</p>` : ""}${retry}`;
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  return res.status(200).send(`<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex"><title>${title} | Ghost Detection Pro</title>
<style>
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:20px;box-sizing:border-box;background:#070b14;color:#e2e8f0;font:16px/1.6 system-ui,sans-serif}
main{max-width:620px;background:#111a2e;border:1px solid #233354;border-radius:16px;padding:28px}
h1{margin:0 0 12px;font-size:1.5rem;color:#f1f5f9}
code{display:block;padding:14px;border-radius:10px;background:#070d1b;color:#34d399;word-break:break-all;user-select:all}
button{padding:10px 22px;border:0;border-radius:10px;background:#38bdf8;color:#06121f;font:inherit;font-weight:600;cursor:pointer}
a{color:#38bdf8}
</style></head><body><main><h1>${title}</h1>${body}<p><a href="/">Ana sayfaya dön</a></p></main></body></html>`);
}

module.exports = { escapeHtml, resultPage };
