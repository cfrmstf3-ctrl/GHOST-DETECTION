/**
 * Checks what the buyer typed into the order form: readBuyer(body, provider) -> { buyer, hwid } or { error, field }.
 * iyzico and the invoice need name, phone, address and tax number; Stripe asks for them on its own page.
 */

const digits = (text) => [...text].map(Number);

/** T.C. kimlik no: 11 digits, the last two are check digits. */
function validTckn(text) {
  if (!/^[1-9]\d{10}$/.test(text)) return false;
  const d = digits(text);
  const odd = d[0] + d[2] + d[4] + d[6] + d[8];
  const even = d[1] + d[3] + d[5] + d[7];
  const sum = d.slice(0, 10).reduce((a, b) => a + b, 0);
  return (((odd * 7 - even) % 10) + 10) % 10 === d[9] && sum % 10 === d[10];
}

/** Vergi kimlik no: 10 digits, the last one is the check digit. */
function validVkn(text) {
  if (!/^\d{10}$/.test(text)) return false;
  const d = digits(text);
  const sum = d.slice(0, 9).reduce((total, digit, i) => {
    const shifted = (digit + 9 - i) % 10;
    const rest = (shifted * 2 ** (9 - i)) % 9;
    return total + (shifted && !rest ? 9 : rest);
  }, 0);
  return (10 - (sum % 10)) % 10 === d[9];
}

function readBuyer(body, provider) {
  const text = (key, max) => String(body[key] || "").replace(/\s+/g, " ").trim().slice(0, max);
  const wrong = (field, error) => ({ field, error });

  const buyer = { email: text("email", 100), store: text("store_name", 120) };
  if (!/^[^\s@<>"]+@[^\s@<>"]+\.[^\s@<>".]{2,}$/.test(buyer.email)) return wrong("email", "Geçerli bir e-posta adresi yazın. Lisans anahtarı oraya gelir.");

  if (provider === "iyzico") {
    const phone = text("phone", 30).replace(/\D/g, "").replace(/^(90|0)(?=\d{10}$)/, "");
    Object.assign(buyer, {
      name: text("name", 80),
      phone: `+90${phone}`,
      tax_id: text("tax_id", 20).replace(/\s/g, ""),
      address: text("address", 200),
      city: text("city", 40),
    });
    if (!/^\p{L}\S+( \S+)* \p{L}\S+$/u.test(buyer.name)) return wrong("name", "Adınızı ve soyadınızı yazın.");
    if (!/^[2-5]\d{9}$/.test(phone)) return wrong("phone", "Telefon numarasını 05xx xxx xx xx biçiminde yazın.");
    if (!validVkn(buyer.tax_id) && !validTckn(buyer.tax_id)) return wrong("tax_id", "Vergi numarası (10 hane) ya da T.C. kimlik numarası (11 hane) hatalı görünüyor.");
    if (buyer.tax_id.length === 10 && !buyer.store) return wrong("store_name", "Vergi numarası bir şirketin. Fatura unvanını da yazın.");
    if (buyer.address.length < 10) return wrong("address", "Fatura adresini açık yazın: mahalle, sokak, numara, ilçe.");
    if (!/^\p{L}{2}/u.test(buyer.city)) return wrong("city", "İli yazın.");
  }

  const hwid = text("hwid", 40).toUpperCase();
  if (hwid && !/^GHOST(-[0-9A-F]{4}){3}$/.test(hwid)) return wrong("hwid", "Cihaz kodu GHOST-XXXX-XXXX-XXXX biçimindedir. Programdan kopyalayın ya da boş bırakın.");
  return { buyer, hwid };
}

module.exports = { readBuyer, validTckn, validVkn };
