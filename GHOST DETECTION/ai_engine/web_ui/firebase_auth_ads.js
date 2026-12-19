/**
 * Ghost Detection Pro — Firebase (`ghost-detection-2413b`) Google Sign-In,
 * Analytics (G-5K0FJ4G4W1), and REAL Working Remote Sponsor / Iframe Ad Engine.
 *
 * Why NOT raw AdSense on localhost:8080?
 *   Google AdSense blocks localhost/desktop apps. Instead, this module supports
 *   3 real revenue paths that ACTUALLY work inside Windows .exe / localhost:8080:
 *     1) Firebase Firestore (`ghost-detection-2413b` -> collection `ads`, doc `active`)
 *        live sponsor / affiliate campaigns (update anytime from Firebase Console!)
 *     2) Remote JSON Ad Feed (`ad_feed_url`, e.g. Vercel `/api/ads`)
 *     3) Hosted HTTPS Ad-Network Iframe (`ad_iframe_url`, e.g. Adsterra/Monetag on your domain)
 *   Paid PRO/ENTERPRISE stores automatically hide all ads (`is_paid_license === true`).
 */

const FALLBACK_FIREBASE_CONFIG = {
  apiKey: "AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw",
  authDomain: "ghost-detection-2413b.firebaseapp.com",
  projectId: "ghost-detection-2413b",
  storageBucket: "ghost-detection-2413b.firebasestorage.app",
  messagingSenderId: "163181667243",
  appId: "1:163181667243:web:1748b4ef2f748dfe4328ee",
  measurementId: "G-5K0FJ4G4W1",
};

const DEFAULT_AD_IFRAME_URL = "https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/ad-frame.html";
const FB_CDN = "https://www.gstatic.com/firebasejs/11.1.0";
let _analyticsLog = null;
let _rotateTimer = null;

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function safeHref(url) {
  const s = String(url || "").trim();
  if (s.startsWith("https://") || s.startsWith("http://") || s.startsWith("/")) return s;
  return "/setup";
}

function showMsg(msg) {
  if (typeof window.showToast === "function") {
    window.showToast(msg);
  } else {
    const t = document.getElementById("toast");
    if (t) {
      t.textContent = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 3200);
    }
  }
}

async function fetchLocalConfig() {
  try {
    const r = await fetch("/api/firebase/web-config", { cache: "no-store" });
    if (r.ok) return await r.json();
  } catch {}
  return {
    ok: true,
    firebase: FALLBACK_FIREBASE_CONFIG,
    google_auth_enabled: true,
    google_account: {},
    ads: { enabled: true, is_paid_license: false, ad_feed_url: "", ad_iframe_url: "" },
  };
}

function trackAdEvent(eventName, campaign) {
  if (!_analyticsLog) return;
  try {
    _analyticsLog(eventName, {
      campaign_id: String((campaign && campaign.id) || "default"),
      mode: String((campaign && campaign.mode) || "sponsor"),
    });
  } catch {}
}

function renderCampaign(host, campaign) {
  if (!host || !campaign) return;
  host.style.display = "flex";
  const mode = String(campaign.mode || "sponsor").toLowerCase();
  const iframeUrl = safeHref(campaign.iframe_url || "");

  if (mode === "iframe" && (iframeUrl.startsWith("https://") || iframeUrl.startsWith("http://"))) {
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:10px">
        <span style="font-size:10px;font-weight:700;letter-spacing:.06em;color:#94a3b8;padding:2px 6px;border:1px solid rgba(148,163,184,.25);border-radius:4px">REKLAM</span>
        <div style="flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden">
          <iframe src="${escHtml(iframeUrl)}" title="Reklam" loading="lazy" referrerpolicy="no-referrer-when-downgrade"
            sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox allow-same-origin"
            style="width:728px;max-width:100%;height:90px;border:0;border-radius:6px;overflow:hidden;background:#0f172a"></iframe>
        </div>
        <button id="btnCloseAdBar" class="btn btn-ghost btn-sm" style="padding:4px 8px;font-size:11px" title="Bu oturum için gizle">✕</button>
      </div>`;
  } else {
    const badge = escHtml(campaign.badge || "SPONSOR");
    const title = escHtml(campaign.title || "Ghost Detection PRO — Reklamsız & Sınırsız Kamera");
    const text = escHtml(campaign.text || "Ücretsiz sürümde reklam gösterilir. Sınırsız kamera ve reklamsız ekran için PRO lisansa geçin.");
    const cta = escHtml(campaign.cta || "İncele");
    const url = safeHref(campaign.url || "/setup");
    const imgHtml = campaign.image_url && safeHref(campaign.image_url).startsWith("http")
      ? `<img src="${escHtml(campaign.image_url)}" alt="" style="height:36px;width:auto;max-width:96px;border-radius:6px;object-fit:cover;border:1px solid rgba(148,163,184,.25)">`
      : "";
    const external = url.startsWith("http") ? ' target="_blank" rel="noopener noreferrer"' : "";

    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:12px;flex-wrap:wrap">
        <div style="display:flex;align-items:center;gap:10px;min-width:0;flex:1">
          <span style="font-size:10px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#fbbf24;background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.35);padding:2px 7px;border-radius:999px;white-space:nowrap">${badge}</span>
          ${imgHtml}
          <div style="min-width:0;overflow:hidden">
            <div style="font-size:12.5px;font-weight:700;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${title}</div>
            <div style="font-size:11.5px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${text}</div>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          <a id="ghostAdCta" href="${escHtml(url)}"${external} class="btn btn-primary btn-sm" style="padding:5px 12px;font-size:12px;text-decoration:none;white-space:nowrap">${cta}</a>
          <button id="btnCloseAdBar" class="btn btn-ghost btn-sm" style="padding:4px 8px;font-size:11px" title="Bu oturum için gizle">✕</button>
        </div>
      </div>`;
    const ctaEl = document.getElementById("ghostAdCta");
    if (ctaEl) ctaEl.addEventListener("click", () => trackAdEvent("ghost_ad_click", campaign));
  }

  trackAdEvent("ghost_ad_impression", campaign);
  const closeBtn = document.getElementById("btnCloseAdBar");
  if (closeBtn) {
    closeBtn.onclick = () => {
      sessionStorage.setItem("ghost_ad_collapsed", "1");
      if (_rotateTimer) clearInterval(_rotateTimer);
      host.style.display = "none";
    };
  }
}

async function resolveRemoteCampaigns(adsCfg, firestoreCampaigns) {
  const list = [];
  if (Array.isArray(firestoreCampaigns) && firestoreCampaigns.length) {
    list.push(...firestoreCampaigns);
  }
  const feedUrl = (adsCfg && adsCfg.ad_feed_url ? String(adsCfg.ad_feed_url).trim() : "");
  if (feedUrl && (feedUrl.startsWith("https://") || feedUrl.startsWith("http://"))) {
    try {
      const r = await fetch(feedUrl, { cache: "no-store" });
      if (r.ok) {
        const j = await r.json();
        if (Array.isArray(j.campaigns) && j.campaigns.length) list.push(...j.campaigns);
      }
    } catch {}
  }
  const iframeUrl = (adsCfg && adsCfg.ad_iframe_url ? String(adsCfg.ad_iframe_url).trim() : "") || DEFAULT_AD_IFRAME_URL;
  if (iframeUrl && !list.length) {
    list.push({ id: "adsterra-728x90", mode: "iframe", iframe_url: iframeUrl });
  }
  if (!list.length) {
    list.push({
      id: "ghost-pro-default",
      mode: "sponsor",
      badge: "ÜCRETSİZ PLAN",
      title: "Ghost Detection PRO — Reklamsız, Sınırsız Kamera & Öncelikli Destek",
      text: "Bu reklam alanı Firebase Firestore (ads/active) veya kendi sponsor sunucunuzdan uzaktan yönetilir.",
      cta: "PRO’ya Geç",
      url: "/setup",
    });
  }
  return list;
}

async function renderDefenderBundlePerk(host) {
  if (!host || sessionStorage.getItem("ghost_defender_perk_closed") === "1") return;
  try {
    const r = await fetch("/api/billing/defender-offer", { cache: "no-store" });
    if (!r.ok) return;
    const offer = await r.json();
    if (!offer || !offer.eligible || !offer.coupon_code) return;
    host.style.display = "flex";
    host.style.minHeight = "48px";
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:12px;flex-wrap:wrap">
        <div style="display:flex;align-items:center;gap:10px;min-width:0;flex:1">
          <span style="font-size:10px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:#34d399;background:rgba(16,185,129,.16);border:1px solid rgba(52,211,153,.4);padding:2px 8px;border-radius:999px;white-space:nowrap">YAN ÜRÜN • %50 İNDİRİM</span>
          <span style="font-size:12.5px;color:#e2e8f0">Ghost Detection lisansınızla <strong>Ghost Defender %50 indirimli!</strong> Kupon: <code style="color:#34d399;font-weight:700">${escHtml(offer.coupon_code)}</code></span>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          <button id="btnCopyDefCoupon" class="btn btn-ghost btn-sm" style="padding:4px 10px;font-size:12px">Kuponu Kopyala</button>
          <a href="${escHtml(safeHref(offer.checkout_url || offer.website_url || offer.repo_url))}" target="_blank" rel="noopener" class="btn btn-primary btn-sm" style="padding:4px 11px;font-size:12px;text-decoration:none">Ghost Defender (%50) →</a>
          <button id="btnCloseDefPerk" class="btn btn-ghost btn-sm" style="padding:4px 8px;font-size:11px" title="Kapat">✕</button>
        </div>
      </div>`;
    const cp = document.getElementById("btnCopyDefCoupon");
    if (cp) {
      cp.onclick = () => {
        navigator.clipboard?.writeText(offer.coupon_code).catch(() => {});
        showMsg(`Ghost Defender %50 indirim kuponu kopyalandı: ${offer.coupon_code}`);
      };
    }
    const cl = document.getElementById("btnCloseDefPerk");
    if (cl) {
      cl.onclick = () => {
        sessionStorage.setItem("ghost_defender_perk_closed", "1");
        host.style.display = "none";
      };
    }
  } catch {}
}

function mountAdRotation(adsCfg, firestoreCampaigns) {
  const host = document.getElementById("ghostAdBanner");
  if (!host) return;
  if (adsCfg && adsCfg.is_paid_license) {
    host.style.display = "none";
    host.innerHTML = "";
    renderDefenderBundlePerk(host);
    return;
  }
  if (!adsCfg || !adsCfg.enabled || sessionStorage.getItem("ghost_ad_collapsed") === "1") {
    host.style.display = "none";
    host.innerHTML = "";
    return;
  }
  resolveRemoteCampaigns(adsCfg, firestoreCampaigns).then((campaigns) => {
    let idx = 0;
    renderCampaign(host, campaigns[0]);
    if (_rotateTimer) clearInterval(_rotateTimer);
    if (campaigns.length > 1) {
      _rotateTimer = setInterval(() => {
        idx = (idx + 1) % campaigns.length;
        renderCampaign(host, campaigns[idx]);
      }, 45000);
    }
  });
}

function updateGoogleButton(user) {
  const btn = document.getElementById("btnGoogleAuth");
  const mobileBtn = document.getElementById("btnMobileGoogle");
  const label = user ? `${escHtml(user.displayName || user.email || "Google Hesabı")}` : "Google ile Giriş";

  if (btn) {
    if (user) {
      const av = user.photoURL
        ? `<img src="${escHtml(user.photoURL)}" alt="" style="width:18px;height:18px;border-radius:50%;object-fit:cover;vertical-align:middle;margin-right:6px">`
        : "";
      btn.innerHTML = `${av}<span>${label}</span>`;
      btn.title = `${user.email || ""} — Çıkış yapmak için tıklayın`;
      btn.dataset.signedIn = "1";
    } else {
      btn.innerHTML = `<span>Google ile Giriş</span>`;
      btn.title = "Firebase Google Hesabı ile Giriş Yap";
      btn.dataset.signedIn = "0";
    }
  }
  if (mobileBtn) {
    if (user) {
      mobileBtn.textContent = `Google: ${user.displayName || user.email} (Çıkış)`;
      mobileBtn.dataset.signedIn = "1";
    } else {
      mobileBtn.textContent = "Google ile Giriş Yap";
      mobileBtn.dataset.signedIn = "0";
    }
  }
}

async function initFirebaseAndAds() {
  const cfg = await fetchLocalConfig();
  if (cfg.google_account && (cfg.google_account.email || cfg.google_account.display_name)) {
    updateGoogleButton({
      displayName: cfg.google_account.display_name,
      email: cfg.google_account.email,
      photoURL: "",
    });
  }

  let auth = null;
  let GoogleAuthProvider = null;
  let signInWithPopup = null;
  let signOut = null;
  let fsCampaigns = [];

  try {
    const [{ initializeApp }, authMod, analyticsMod, fsMod] = await Promise.all([
      import(`${FB_CDN}/firebase-app.js`),
      import(`${FB_CDN}/firebase-auth.js`),
      import(`${FB_CDN}/firebase-analytics.js`).catch(() => null),
      import(`${FB_CDN}/firebase-firestore.js`).catch(() => null),
    ]);
    const app = initializeApp(cfg.firebase || FALLBACK_FIREBASE_CONFIG);
    auth = authMod.getAuth(app);
    GoogleAuthProvider = authMod.GoogleAuthProvider;
    signInWithPopup = authMod.signInWithPopup;
    signOut = authMod.signOut;

    if (analyticsMod && typeof analyticsMod.isSupported === "function") {
      analyticsMod.isSupported().then((ok) => {
        if (ok) {
          const an = analyticsMod.getAnalytics(app);
          _analyticsLog = (name, params) => analyticsMod.logEvent(an, name, params);
        }
      }).catch(() => {});
    }

    // Pull live sponsor / iframe ads directly from Firebase Firestore (`ghost-detection-2413b` -> `ads/active`)
    if (fsMod && cfg.ads && cfg.ads.enabled && !cfg.ads.is_paid_license) {
      try {
        const db = fsMod.getFirestore(app);
        const snap = await fsMod.getDoc(fsMod.doc(db, "ads", "active"));
        if (snap.exists()) {
          const data = snap.data() || {};
          if (Array.isArray(data.campaigns) && data.campaigns.length) {
            fsCampaigns = data.campaigns.filter((c) => c && c.active !== false);
          } else if (data.title || data.iframe_url) {
            fsCampaigns = [{ id: "firestore-active", ...data }];
          }
        }
      } catch {}
    }

    authMod.onAuthStateChanged(auth, async (user) => {
      updateGoogleButton(user);
      if (user) {
        try {
          await fetch("/api/auth/google-profile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              uid: user.uid || "",
              email: user.email || "",
              display_name: user.displayName || "",
              photo_url: user.photoURL || "",
            }),
          });
        } catch {}
      }
    });
  } catch (err) {
    console.warn("Firebase Web SDK cevrimdisi veya yuklenemedi:", err);
  }

  mountAdRotation(cfg.ads, fsCampaigns);

  const handleClick = async (el) => {
    if (!auth || !GoogleAuthProvider || !signInWithPopup) {
      showMsg("Google ile giriş için internet bağlantısı gereklidir.");
      return;
    }
    if (el.dataset.signedIn === "1" && auth.currentUser) {
      await signOut(auth);
      try {
        await fetch("/api/auth/google-logout", { method: "POST" });
      } catch {}
      updateGoogleButton(null);
      showMsg("Google oturumu kapatıldı.");
      return;
    }
    try {
      const provider = new GoogleAuthProvider();
      provider.setCustomParameters({ prompt: "select_account" });
      const res = await signInWithPopup(auth, provider);
      if (res && res.user) {
        updateGoogleButton(res.user);
        showMsg(`Google ile giriş yapıldı: ${res.user.displayName || res.user.email}`);
      }
    } catch (e) {
      const code = e && e.code ? e.code : "";
      if (code === "auth/unauthorized-domain") {
        showMsg("Bu alan adı Firebase Authentication > Authorized Domains listesine eklenmeli.");
      } else if (code !== "auth/popup-closed-by-user") {
        showMsg(`Google girişi başarısız: ${e.message || code}`);
      }
    }
  };

  for (const id of ["btnGoogleAuth", "btnMobileGoogle"]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", () => handleClick(el));
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initFirebaseAndAds);
} else {
  initFirebaseAndAds();
}
