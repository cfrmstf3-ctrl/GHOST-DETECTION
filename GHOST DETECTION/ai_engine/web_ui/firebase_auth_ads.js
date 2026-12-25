/**
 * Google sign-in (Firebase) and the advertisement bar at the bottom of the window.
 *
 * Every installation shows the bar, with or without a paid licence, and it has no close button. What it shows, in
 * this order: the sponsors in Firestore (`ads/active`), those of the JSON feed `ad_feed_url`, else the page of the
 * ad network (`ad_iframe_url`: Adsterra 728x90 on the project's own website). Next to that banner video ads play, one
 * after another, as soon as `ads.json` on the same website holds the video address of the ad network.
 */

const FIREBASE_CONFIG = {
  apiKey: "AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw",
  authDomain: "ghost-detection-2413b.firebaseapp.com",
  projectId: "ghost-detection-2413b",
  storageBucket: "ghost-detection-2413b.firebasestorage.app",
  messagingSenderId: "163181667243",
  appId: "1:163181667243:web:1748b4ef2f748dfe4328ee",
  measurementId: "G-5K0FJ4G4W1",
};
const FB_CDN = "https://www.gstatic.com/firebasejs/11.1.0";
const AD_PAGE = "https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/ad-frame.html";
const AD_MIN_WINDOW = 840; // the network's banner is 728 px wide and may not be cut
const VIDEO_MIN_WINDOW = 1180; // room for the banner and a video next to it: neither may cover or cut the other
const VIDEO_AGAIN_MS = 60000; // the network had no video: ask again after this time
const SPONSOR_TURN_MS = 45000;
const SPONSOR_WAIT_MS = 5000;
const NOTICE_SKIP_SEC = 10;

const el = (id) => document.getElementById(id);
const wait = (ms, value) => new Promise((done) => setTimeout(() => done(value), ms));

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function say(msg) {
  if (typeof window.toast === "function") window.toast(msg);
  else if (el("pairErr")) el("pairErr").textContent = msg; // the phone page has no toast
}

async function localConfig() {
  try {
    const r = await fetch("/api/firebase/web-config", { cache: "no-store" });
    if (r.ok) return await r.json();
  } catch { /* the engine is restarting: the built-in values do */ }
  return { firebase: FIREBASE_CONFIG, google_account: {}, ads: { enabled: true } };
}

/* ==================== ADVERTISEMENT BAR ==================== */
let logEvent = () => {};
function track(name, campaign) {
  try { logEvent(name, { campaign_id: String(campaign.id || "default") }); } catch { /* statistics only */ }
}

const reachable = (url) => fetch(url, { mode: "no-cors", cache: "no-store", signal: AbortSignal.timeout(8000) }).then(() => true, () => false);
const pictureLoads = (url) => new Promise((done) => {
  const img = new Image();
  img.onload = () => done(true);
  img.onerror = () => done(false);
  img.src = url;
});

/** True when something on this PC keeps advertisements out: the internet works, but neither the network of this ad
    nor a second, unrelated one can be reached. (One of them alone may simply be down.) */
async function adsBlocked(pageUrl) {
  let network = new URL(pageUrl).origin;
  try {
    const html = await (await fetch(pageUrl, { cache: "no-store", signal: AbortSignal.timeout(8000) })).text();
    network = (html.match(/<script[^>]+src=["'](https?:\/\/[^/"']+)/i) || [])[1] || network;
  } catch { /* a page on another website may not be readable from here */ }
  if (await reachable(`${network}/favicon.ico`)) return false;
  if (await Promise.race([pictureLoads(`https://ad.doubleclick.net/favicon.ico?${Date.now()}`), wait(8000, false)])) return false;
  return reachable("https://www.gstatic.com/generate_204");
}

function askToUnblock(bar) {
  const how = navigator.brave
    ? "Adres çubuğundaki aslan simgesine tıklayın ve kalkanı bu sayfa için kapatın."
    : "Tarayıcınızdaki reklam engelleyici eklentisini bu sayfa için kapatın.";
  const notice = () => window.showCover?.({
    title: "Programı çalıştırmak için reklam engelleyiciyi kapatın",
    text: how,
    note: "Bu sırada kameralar izlenmeye ve uyarılar gelmeye devam eder.",
    button: "Kapattım, yeniden dene",
    onClick: () => location.reload(),
    later: NOTICE_SKIP_SEC,
  });
  bar.innerHTML = `<span class="bar-tag">Reklam</span><div class="bar-text"><b>Reklam engelleyici açık</b><span>Programı çalıştırmak için reklam engelleyiciyi kapatın.</span></div><button class="btn btn-sm">Nasıl kapatılır?</button>`;
  bar.querySelector("button").onclick = notice;
  notice();
}

function safeHref(url) {
  const s = String(url || "").trim();
  return /^(https?:\/\/|\/)/.test(s) ? s : "/setup";
}

function showSponsor(bar, c) {
  const url = safeHref(c.url);
  const img = /^https?:\/\//.test(c.image_url || "") ? `<img src="${esc(c.image_url)}" alt="">` : "";
  bar.innerHTML = `<span class="bar-tag">Reklam</span>${img}<div class="bar-text"><b>${esc(c.title)}</b><span>${esc(c.text)}</span></div>
    <a class="btn btn-primary btn-sm" href="${esc(url)}"${url.startsWith("/") ? "" : ' target="_blank" rel="noopener noreferrer"'}>${esc(c.cta || "İncele")}</a>`;
  bar.querySelector("a").onclick = () => track("ghost_ad_click", c);
  track("ghost_ad_impression", c);
}

/** The ad network's own page. It is loaded once per opening of this window: the network counts views itself.
    A window too narrow for the banner keeps the bar, which then asks for more room; a hidden ad must not run on. */
function showNetworkAd(bar, c) {
  const wide = matchMedia(`(min-width: ${AD_MIN_WINDOW}px)`);
  const askForRoom = () => { // the phone page has no such text and stays without a bar
    bar.innerHTML = bar.dataset.narrow ? `<span class="bar-tag">Reklam</span><div class="bar-text"><span>${esc(bar.dataset.narrow)}</span></div>` : "";
  };
  const open = async () => {
    if (!wide.matches) { askForRoom(); return; }
    if (bar.dataset.busy || bar.querySelector("iframe, button")) return;
    bar.dataset.busy = "1";
    const online = await reachable(c.iframe_url);
    if (online && wide.matches) {
      bar.innerHTML = `<span class="bar-tag">Reklam</span><iframe src="${esc(c.iframe_url)}" title="Reklam" referrerpolicy="no-referrer-when-downgrade"
        sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox allow-same-origin"></iframe>`;
      track("ghost_ad_impression", c);
      if (await adsBlocked(c.iframe_url)) askToUnblock(bar);
      else showVideos(bar, c.iframe_url);
    }
    delete bar.dataset.busy;
    if (online) { open(); return; } // the window may have changed its width meanwhile
    bar.innerHTML = "";
    setTimeout(open, 60000); // no internet: nothing to show yet
  };
  wide.addEventListener("change", open);
  window.addEventListener("online", open);
  open();
}

/** Video ads without sound, the next one as soon as one is over (ad-video.html plays them). They belong to the website,
    so a new video address needs no new installation. While the network has no video the banner stands there alone. */
async function showVideos(bar, pageUrl) {
  const site = await fetch(new URL("ads.json", pageUrl), { cache: "no-store" }).then((r) => r.json()).catch(() => ({}));
  if (!/^https:\/\//.test(site.video_tag || "")) return;
  const roomy = matchMedia(`(min-width: ${VIDEO_MIN_WINDOW}px)`);
  let film = null, pause = 0, told = 0;
  const close = () => { film?.remove(); film = null; };
  const open = () => {
    clearTimeout(pause);
    if (!roomy.matches) close();
    if (!roomy.matches || !bar.querySelector("iframe") || bar.querySelector(".bar-film")) return;
    film = document.createElement("iframe");
    film.className = "bar-film";
    film.title = "Video reklam";
    film.allow = "autoplay";
    film.referrerPolicy = "no-referrer-when-downgrade";
    film.setAttribute("sandbox", "allow-scripts allow-popups allow-popups-to-escape-sandbox allow-same-origin");
    film.src = new URL("ad-video.html", pageUrl);
    bar.append(film);
  };
  window.addEventListener("message", (e) => {
    if (!film || e.source !== film.contentWindow || e.data?.ghostAd !== "empty") return;
    close();
    pause = setTimeout(open, VIDEO_AGAIN_MS);
  });
  // The network pays for people who watch, and closes accounts whose ads play to an empty room.
  const seen = () => {
    if (!film || Date.now() - told < 20000) return;
    told = Date.now();
    film.contentWindow.postMessage({ ghostAd: "seen" }, "*");
  };
  for (const name of ["pointermove", "pointerdown", "keydown", "wheel"]) window.addEventListener(name, seen, { passive: true });
  roomy.addEventListener("change", open);
  open();
}

async function sponsorFeed(url) {
  if (!/^https?:\/\//.test(url || "")) return [];
  try {
    const r = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(SPONSOR_WAIT_MS) });
    return r.ok ? (await r.json()).campaigns || [] : [];
  } catch { return []; }
}

async function startAds(ads, fromFirestore) {
  const bar = el("ghostAdBanner");
  if (!bar || !ads || !ads.enabled) return;
  // The page leaves room for the bar, whatever its content needs.
  new ResizeObserver(() => document.documentElement.style.setProperty("--bar-h", `${bar.offsetHeight}px`)).observe(bar);
  const sponsors = [
    ...await Promise.race([fromFirestore, wait(SPONSOR_WAIT_MS, [])]),
    ...await sponsorFeed(ads.ad_feed_url),
  ];
  const isPage = (c) => /^https?:\/\//.test(c.iframe_url || "");
  const page = sponsors.length ? sponsors.find(isPage) : { id: "adsterra-728x90", iframe_url: ads.ad_iframe_url || AD_PAGE };
  if (page) { showNetworkAd(bar, page); return; }
  let turn = 0;
  const next = () => showSponsor(bar, sponsors[turn++ % sponsors.length]);
  next();
  if (sponsors.length > 1) setInterval(next, SPONSOR_TURN_MS);
}

async function firestoreSponsors(app) {
  try {
    const fs = await import(`${FB_CDN}/firebase-firestore-lite.js`); // one plain request; the full SDK would keep asking
    const snap = await fs.getDoc(fs.doc(fs.getFirestore(app), "ads", "active"));
    const data = snap.exists() ? snap.data() || {} : {};
    if (Array.isArray(data.campaigns)) return data.campaigns.filter((c) => c && c.active !== false);
    return data.title || data.iframe_url ? [{ id: "firestore-active", ...data }] : [];
  } catch { return []; }
}

/* ==================== GOOGLE SIGN-IN ==================== */
let fb = null; // { app, auth, mod } once the SDK is loaded
let person = null;

function showPerson(user) {
  person = user && (user.email || user.displayName) ? user : null;
  const name = person ? person.displayName || person.email : "";
  const top = el("btnGoogleAuth"), row = el("btnGoogleAccount"), phone = el("btnMobileGoogle");
  if (top) top.textContent = person ? name : "Google ile giriş";
  if (row) row.textContent = person ? "Çıkış yap" : "Google ile giriş";
  if (el("googleName")) el("googleName").textContent = person ? person.email || name : "Giriş yapılmadı.";
  if (phone) phone.textContent = person ? `${name} (çıkış yap)` : "Google ile giriş yap";
}

async function saveProfile(user) {
  try {
    await fetch("/api/auth/google-profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ uid: user.uid || "", email: user.email || "", display_name: user.displayName || "", photo_url: user.photoURL || "" }),
    });
  } catch { /* saved at the next start of the page */ }
}

async function signIn() {
  if (!fb) { say("Google ile giriş için internet bağlantısı gerekir."); return; }
  try {
    const provider = new fb.mod.GoogleAuthProvider();
    provider.setCustomParameters({ prompt: "select_account" });
    const res = await fb.mod.signInWithPopup(fb.auth, provider);
    say(`Google ile giriş yapıldı: ${res.user.displayName || res.user.email}`);
  } catch (e) {
    const code = (e && e.code) || "";
    if (code === "auth/popup-closed-by-user" || code === "auth/cancelled-popup-request") return;
    if (code === "auth/popup-blocked") say("Tarayıcı Google penceresini engelledi. Bu sayfa için açılır pencerelere izin verin.");
    else if (code === "auth/unauthorized-domain") say(`Google girişi ${location.hostname} adresinde açık değil. Paneli http://localhost:8080 adresinden açın.`);
    else say(`Google ile giriş yapılamadı. ${code || (e && e.message) || ""}`);
  }
}

async function leaveGoogle() {
  if (fb && fb.auth.currentUser) await fb.mod.signOut(fb.auth).catch(() => {});
  await fetch("/api/auth/google-logout", { method: "POST" }).catch(() => {});
  showPerson(null);
  say("Google hesabından çıkıldı.");
}

async function loadFirebase(config) {
  const [{ initializeApp }, mod] = await Promise.all([import(`${FB_CDN}/firebase-app.js`), import(`${FB_CDN}/firebase-auth.js`)]);
  const app = initializeApp(config || FIREBASE_CONFIG);
  fb = { app, mod, auth: mod.getAuth(app) };
  mod.onAuthStateChanged(fb.auth, (user) => { if (user) { showPerson(user); saveProfile(user); } });
  import(`${FB_CDN}/firebase-analytics.js`).then(async (a) => {
    if (await a.isSupported()) { const an = a.getAnalytics(app); logEvent = (name, params) => a.logEvent(an, name, params); }
  }).catch(() => {});
  return app;
}

async function start() {
  // Signed in: the name in the header leads to the settings, where one can sign out.
  if (el("btnGoogleAuth")) el("btnGoogleAuth").onclick = () => (person ? window.switchSection("settings") : signIn());
  for (const id of ["btnGoogleAccount", "btnMobileGoogle"]) if (el(id)) el(id).onclick = () => (person ? leaveGoogle() : signIn());

  const cfg = await localConfig();
  const linked = cfg.google_account || {};
  showPerson({ email: linked.email, displayName: linked.display_name });
  const app = loadFirebase(cfg.firebase).catch((err) => { console.warn("Firebase yuklenemedi:", err); return null; });
  startAds(cfg.ads, app.then((a) => (a && cfg.ads && cfg.ads.enabled ? firestoreSponsors(a) : [])));
}

start();
