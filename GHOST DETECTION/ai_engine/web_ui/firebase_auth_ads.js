/**
 * Ghost Detection Pro — Firebase (`ghost-detection-2413b`) Google Sign-In,
 * Analytics (G-5K0FJ4G4W1) and Non-Intrusive Free-Tier Ad Banner Module.
 *
 * Works gracefully both online (loads Firebase v11 ESM + Google Sign-In popup +
 * optional Google AdSense) and completely offline (never blocks the store panel).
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

const FB_CDN = "https://www.gstatic.com/firebasejs/11.1.0";

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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

async function fetchConfig() {
  try {
    const r = await fetch("/api/firebase/web-config", { cache: "no-store" });
    if (r.ok) return await r.json();
  } catch {}
  return {
    ok: true,
    firebase: FALLBACK_FIREBASE_CONFIG,
    google_auth_enabled: true,
    google_account: {},
    ads: { enabled: true, is_paid_license: false, adsense_client_id: "", adsense_slot_id: "" },
  };
}

function renderAdBanner(adsCfg) {
  const host = document.getElementById("ghostAdBanner");
  if (!host) return;
  if (!adsCfg || !adsCfg.enabled || adsCfg.is_paid_license) {
    host.style.display = "none";
    host.innerHTML = "";
    return;
  }
  if (sessionStorage.getItem("ghost_ad_collapsed") === "1") {
    host.style.display = "none";
    return;
  }

  host.style.display = "flex";
  const client = (adsCfg.adsense_client_id || "").trim();
  const slot = (adsCfg.adsense_slot_id || "").trim();

  if (client && slot) {
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:10px">
        <span style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:#94a3b8;padding:2px 6px;border:1px solid rgba(148,163,184,.25);border-radius:4px">Reklam</span>
        <div style="flex:1;min-height:54px;display:flex;align-items:center;justify-content:center;overflow:hidden">
          <ins class="adsbygoogle" style="display:inline-block;width:100%;max-width:728px;height:56px" data-ad-client="${escHtml(client)}" data-ad-slot="${escHtml(slot)}"></ins>
        </div>
        <button id="btnCloseAdBar" class="btn btn-ghost btn-sm" style="padding:4px 8px;font-size:11px" title="Bu oturum için gizle">✕</button>
      </div>`;
    if (!document.querySelector('script[src*="pagead2.googlesyndication.com"]')) {
      const s = document.createElement("script");
      s.async = true;
      s.src = `https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client=${encodeURIComponent(client)}`;
      s.crossOrigin = "anonymous";
      document.head.appendChild(s);
    }
    try {
      (window.adsbygoogle = window.adsbygoogle || []).push({});
    } catch {}
  } else {
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:12px;flex-wrap:wrap">
        <div style="display:flex;align-items:center;gap:10px;min-width:0">
          <span style="font-size:10px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#fbbf24;background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.35);padding:2px 7px;border-radius:999px">REKLAM • ÜCRETSİZ PLAN</span>
          <span style="font-size:12.5px;color:#cbd5e1">Ghost Detection Pro sınırsız kamera, reklamsız ekran ve öncelikli destek için <strong>PRO lisansa geçin</strong> veya Ayarlar’dan AdSense ID ekleyin.</span>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          <a href="/setup" class="btn btn-primary btn-sm" style="padding:5px 11px;font-size:12px;text-decoration:none">Reklamsız PRO</a>
          <button id="btnCloseAdBar" class="btn btn-ghost btn-sm" style="padding:4px 8px;font-size:11px" title="Bu oturum için gizle">✕</button>
        </div>
      </div>`;
  }

  const closeBtn = document.getElementById("btnCloseAdBar");
  if (closeBtn) {
    closeBtn.onclick = () => {
      sessionStorage.setItem("ghost_ad_collapsed", "1");
      host.style.display = "none";
    };
  }
}

function updateGoogleButton(user) {
  const btn = document.getElementById("btnGoogleAuth");
  const mobileBtn = document.getElementById("btnMobileGoogle");
  const label = user
    ? `${escHtml(user.displayName || user.email || "Google Hesabı")}`
    : "Google ile Giriş";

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
      const devInput = document.getElementById("devName");
      if (devInput && !devInput.value.trim() && user.displayName) {
        devInput.value = user.displayName;
      }
    } else {
      mobileBtn.textContent = "Google ile Giriş Yap";
      mobileBtn.dataset.signedIn = "0";
    }
  }
}

async function initFirebaseAndAds() {
  const cfg = await fetchConfig();
  renderAdBanner(cfg.ads);

  // Restore saved Google label immediately before network SDK finishes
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

  try {
    const [{ initializeApp }, authMod, analyticsMod] = await Promise.all([
      import(`${FB_CDN}/firebase-app.js`),
      import(`${FB_CDN}/firebase-auth.js`),
      import(`${FB_CDN}/firebase-analytics.js`).catch(() => null),
    ]);
    const app = initializeApp(cfg.firebase || FALLBACK_FIREBASE_CONFIG);
    auth = authMod.getAuth(app);
    GoogleAuthProvider = authMod.GoogleAuthProvider;
    signInWithPopup = authMod.signInWithPopup;
    signOut = authMod.signOut;

    if (analyticsMod && typeof analyticsMod.isSupported === "function") {
      analyticsMod.isSupported().then((ok) => {
        if (ok) analyticsMod.getAnalytics(app);
      }).catch(() => {});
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
