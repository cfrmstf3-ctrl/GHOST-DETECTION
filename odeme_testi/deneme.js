/**
 * The website with its payment functions on this computer:  node odeme_testi/deneme.js  ->  http://localhost:4242
 *
 * Buying works from the form to the licence, with imitated providers (taklit.js) and a made-up seller. E-mails are shown
 * at /postalar. After typing your own iyzico sandbox keys at /anahtarlar, the payment page is iyzico's real sandbox; the
 * keys stay in this program's memory. Licences bought here are refused by Ghost Detection Pro.
 */

const fs = require("fs");
const http = require("http");
const path = require("path");
const { KEYS, SELLER, payStripe, stripeEvent, realFetch, world } = require("./taklit");
const { SATICI } = require("../docs/satici.js");

const DOCS = path.join(__dirname, "..", "docs");
const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json", ".png": "image/png", ".ico": "image/x-icon", ".svg": "image/svg+xml", ".webp": "image/webp", ".jpg": "image/jpeg", ".mp4": "video/mp4" };
const escape = (text) => String(text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const page = (title, body) => `<!doctype html><html lang="tr"><meta charset="utf-8"><title>${title}</title>
<style>body{font:17px/1.6 system-ui;max-width:640px;margin:40px auto;padding:0 20px}button,input{font:inherit;padding:8px 16px;margin:4px 0}input{width:100%;box-sizing:border-box}iframe{width:100%;height:520px;border:1px solid #ccc}</style>
<h1>${title}</h1>${body}</html>`;

async function read(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

/** Calls a function of docs/api with the helpers that Vercel adds to req and res. */
async function callApi(req, res, pathname) {
  const file = path.join(DOCS, `${pathname}.js`);
  if (!/^\/api(\/[a-z-]+){1,2}$/.test(pathname) || !fs.existsSync(file)) return res.writeHead(404).end();
  const handler = require(file);
  res.status = (code) => Object.assign(res, { statusCode: code });
  res.send = (text) => res.end(text);
  res.json = (data) => res.setHeader("Content-Type", "application/json; charset=utf-8").end(JSON.stringify(data));
  if (!handler.config) {
    const text = await read(req);
    const type = req.headers["content-type"] || "";
    const parse = type.includes("json") ? JSON.parse : (form) => Object.fromEntries(new URLSearchParams(form));
    Object.defineProperty(req, "body", { get: () => (type ? parse(text) : undefined) });
  }
  return handler(req, res);
}

/** iyzico's payment page, and what the buyer decides there. */
async function iyzicoPage(req, url) {
  if (req.method === "GET") {
    const token = escape(url.searchParams.get("token"));
    const { asked } = world.forms.get(url.searchParams.get("token"));
    return page("Taklit iyzico ödeme sayfası", `<p>${escape(asked.basketItems[0].name)}</p><p>Tutar: <b>${escape(asked.price)} ${escape(asked.currency)}</b></p>
<form method="post"><input type="hidden" name="token" value="${token}">
<button name="karar" value="ode">Öde</button> <button name="karar" value="red">Kart reddedilsin</button> <button name="karar" value="incele">Ödeme incelemeye alınsın</button></form>`);
  }
  const { token, karar } = Object.fromEntries(new URLSearchParams(await read(req)));
  const form = world.forms.get(token);
  form.result = { ode: {}, red: { status: "failure", paymentStatus: "FAILURE", errorMessage: "Kart limiti yetersiz" }, incele: { fraudStatus: 0 } }[karar];
  return page("Dükkâna dönülüyor", `<form method="post" action="${escape(form.asked.callbackUrl)}"><input type="hidden" name="token" value="${escape(token)}"><button>Devam</button></form><script>document.forms[0].submit()</script>`);
}

/** Stripe's payment page. Like Stripe, it reports to the shop's server as well. */
async function stripePage(req, res, url) {
  const id = url.searchParams.get("session");
  if (req.method === "GET") return page("Taklit Stripe ödeme sayfası", `<p>Tutar: <b>${world.sessions.get(id).amount_total / 100} USD</b></p><form method="post"><button>Öde</button></form>`);
  const session = payStripe(id);
  realFetch(`${url.origin}/api/webhook/stripe`, stripeEvent("checkout.session.completed", session));
  res.writeHead(303, { Location: session.success_url.replace("{CHECKOUT_SESSION_ID}", id) });
  return "";
}

async function keysPage(req) {
  let note = "Anahtarlar yalnız bu programın belleğinde durur, program kapanınca silinir.";
  if (req.method === "POST") {
    const { api, secret } = Object.fromEntries(new URLSearchParams(await read(req)));
    if (/^sandbox-/.test(api.trim()) && secret.trim()) {
      Object.assign(process.env, { IYZICO_API_KEY: api.trim(), IYZICO_SECRET_KEY: secret.trim() });
      world.real.add("iyzico");
      note = "Tamam. Artık ödeme sayfası iyzico'nun kendi deneme sayfası olacak.";
    } else {
      note = "Bu bir deneme anahtarı değil. Deneme anahtarları sandbox- ile başlar. Gerçek anahtarınızı buraya yazmayın.";
    }
  }
  return page("iyzico deneme anahtarları", `<p>${note}</p><form method="post" autocomplete="off">
<label>API anahtarı<input name="api" placeholder="sandbox-..."></label><label>Güvenlik anahtarı<input name="secret" type="password"></label><button>Kullan</button></form><p><a href="/#fiyatlandirma">Dükkâna dön</a></p>`);
}

const mailsPage = () =>
  page("Gönderilen e-postalar", world.mails.map((m) => `<h2>${escape(m.subject)}</h2><p>Kime: ${escape(m.to.join(", "))}</p><iframe sandbox srcdoc="${escape(m.html)}"></iframe>`).join("") || "<p>Henüz yok.</p>");

function staticFile(res, pathname) {
  const file = path.join(DOCS, pathname === "/" ? "index.html" : decodeURIComponent(pathname));
  if (!file.startsWith(DOCS + path.sep) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return res.writeHead(404).end();
  let content = fs.readFileSync(file);
  if (pathname === "/satici.js") content = String(content).replace(/const SATICI = \{[\s\S]*?\n\};/, () => `const SATICI = ${JSON.stringify(SATICI)};`);
  return res.writeHead(200, { "Content-Type": `${TYPES[path.extname(file)] || "application/octet-stream"}; charset=utf-8`, "Cache-Control": "no-store" }).end(content);
}

/** Starts the shop and answers with the server once it listens. The tests use it too. */
function start(port) {
  Object.assign(process.env, KEYS);
  Object.assign(SATICI, SELLER);
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, `http://${req.headers.host}`);
    try {
      if (url.pathname.startsWith("/api/")) return await callApi(req, res, url.pathname);
      const html = {
        "/taklit-iyzico": () => iyzicoPage(req, url),
        "/taklit-stripe": () => stripePage(req, res, url),
        "/anahtarlar": () => keysPage(req),
        "/postalar": mailsPage,
      }[url.pathname];
      if (!html) return staticFile(res, url.pathname);
      const text = await html();
      if (!res.headersSent) res.setHeader("Content-Type", "text/html; charset=utf-8");
      return res.end(text);
    } catch (err) {
      console.error(err);
      return res.writeHead(500).end();
    }
  });
  return new Promise((resolve) => {
    server.listen(port, "127.0.0.1", () => {
      process.env.GHOST_SITE_URL ||= `http://localhost:${server.address().port}`;
      resolve(server);
    });
  });
}

if (require.main === module) {
  start(4242).then(() => {
    console.log("Deneme dükkânı:          http://localhost:4242/#fiyatlandirma");
    console.log("Gönderilen e-postalar:   http://localhost:4242/postalar");
    console.log("iyzico deneme anahtarı:  http://localhost:4242/anahtarlar");
    console.log("Kapatmak için Ctrl+C.");
  });
}

module.exports = { start };
