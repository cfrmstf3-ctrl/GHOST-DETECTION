const crypto = require("crypto");

/**
 * Ghost Detection Pro — Billing Plans & Pricing Catalog
 * Tiers map 1-to-1 to ai_engine/license_manager.py (STD, PRO, ENT, LFT) + companion Ghost Defender (%50 bundle).
 */

const GHOST_DEFENDER_BUNDLE = {
  product_id: "GHOST_DEFENDER",
  name: "Ghost Defender",
  website_url: "https://docs-chi-ashen-50.vercel.app",
  repo_url: "https://github.com/gezgin1314/GHOST-DEFENDER",
  discount_pct: 50,
  coupon_prefix: "GDEF50",
  tagline: "Ghost Detection alan tüm işletmelere yan ürün Ghost Defender otomatik %50 indirimli!",
};

const PLANS = {
  STD: {
    tier: "STD",
    name: "Standart Mağaza",
    tagline: "Tek şubeli market, tekel ve butikler için",
    max_cameras: 4,
    popular: false,
    features: [
      "4 kameraya kadar eşzamanlı yapay zekâ analizi",
      "Windows 10/11 & Linux yerel kurulum",
      "30 sn RAM halka tamponu kanıt MP4 kaydı",
      "APK'sız QR + 4G/5G mobil tarayıcı erişimi",
      "KVKK uyumlu yerel işlem (buluta video gitmez)",
    ],
    cycles: {
      monthly: { label: "Aylık", duration_days: 31, price_try: 1490, price_usd: 39, recurring: true },
      yearly: { label: "Yıllık (%20 İndirim)", duration_days: 365, price_try: 14300, price_usd: 375, recurring: true },
    },
  },
  PRO: {
    tier: "PRO",
    name: "Ghost Detection Pro",
    tagline: "Orta ve büyük mağazalar için önerilen paket",
    max_cameras: 8,
    popular: true,
    features: [
      "8 kameraya kadar eşzamanlı yapay zekâ analizi",
      "Eğitimli Alarm Kapısı + Çift Aşamalı Doğrulama",
      "Yönetici Video Test Laboratuvarı (1.0x canlı test)",
      "Müşteri Yoğunluk Isı Haritası & Kayıp Raporları",
      "Öncelikli model güncellemeleri ve uzaktan destek",
    ],
    cycles: {
      monthly: { label: "Aylık", duration_days: 31, price_try: 2490, price_usd: 69, recurring: true },
      yearly: { label: "Yıllık (%20 İndirim)", duration_days: 365, price_try: 23900, price_usd: 660, recurring: true },
    },
  },
  ENT: {
    tier: "ENT",
    name: "Kurumsal (Çoklu Şube)",
    tagline: "Zincir mağazalar ve büyük süpermarketler için",
    max_cameras: 32,
    popular: false,
    features: [
      "32 kameraya kadar yüksek kapasiteli analiz",
      "Merkezi çoklu şube filo sağlık & sürüm paneli",
      "RBAC kullanıcı rolleri + tam denetim kaydı",
      "Pilot mağaza özel eşik kalibrasyonu (Active Learning)",
      "Öncelikli SLA ve kurulum mühendisliği desteği",
    ],
    cycles: {
      monthly: { label: "Aylık", duration_days: 31, price_try: 5990, price_usd: 159, recurring: true },
      yearly: { label: "Yıllık (%20 İndirim)", duration_days: 365, price_try: 57500, price_usd: 1525, recurring: true },
    },
  },
  LFT: {
    tier: "LFT",
    name: "Pro Ömür Boyu Lisans",
    tagline: "Aylık ödeme olmadan tek seferlik kalıcı lisans",
    max_cameras: 16,
    popular: false,
    features: [
      "16 kameraya kadar sınırsız süreli Pro lisans",
      "Tek seferlik ödeme — abonelik yenilemesi yok",
      "Tüm Pro özellikleri + 1.0x Video Test Laboratuvarı",
      "Offline Ed25519 donanım/şube lisans anahtarı",
      "Ücretsiz 2.x güvenlik ve motor güncellemeleri",
    ],
    cycles: {
      lifetime: { label: "Tek Seferlik (Ömür Boyu)", duration_days: 36500, price_try: 49900, price_usd: 1390, recurring: false },
    },
  },
  DEF: {
    tier: "DEF",
    name: "Ghost Defender",
    tagline: "Ghost Detection yan ürünü — Ghost Detection sahiplerine otomatik %50 indirimli",
    max_cameras: 0,
    popular: false,
    repo_url: GHOST_DEFENDER_BUNDLE.repo_url,
    features: [
      "Ghost Detection ile tam uyumlu yan güvenlik katmanı",
      "Ghost Detection lisans sahiplerine anında %50 indirim (GDEF50 kuponu)",
      "Aylık veya yıllık esnek abonelik",
      "Öncelikli güncellemeler ve destek",
    ],
    cycles: {
      monthly: { label: "Aylık", duration_days: 31, price_try: 990, price_usd: 29, recurring: true },
      yearly: { label: "Yıllık (%20 İndirim)", duration_days: 365, price_try: 9500, price_usd: 279, recurring: true },
    },
  },
};

// No built-in fallback: this repo is public, so a default secret would let anyone forge coupons.
function _defenderCouponSecret() {
  return process.env.GHOST_DEFENDER_COUPON_SECRET || process.env.GHOST_LICENSE_PRIVATE_KEY_HEX || "";
}

function issueDefenderCoupon(seedRaw) {
  if (!_defenderCouponSecret()) return "";
  const clean = String(seedRaw || "GHOST").trim().toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 12) || "GHOST";
  const tag = clean.slice(0, 4).padEnd(4, "X");
  const sig = crypto.createHmac("sha256", _defenderCouponSecret()).update(`GDEF50|${tag}`).digest("hex").slice(0, 8).toUpperCase();
  return `${GHOST_DEFENDER_BUNDLE.coupon_prefix}-${tag}-${sig}`;
}

function verifyDefenderCoupon(codeRaw) {
  const cleaned = String(codeRaw || "").trim().toUpperCase();
  const m = cleaned.match(/^GDEF50-([A-Z0-9]{4})-([A-F0-9]{8})$/);
  if (!m || !_defenderCouponSecret()) return false;
  const expected = crypto.createHmac("sha256", _defenderCouponSecret()).update(`GDEF50|${m[1]}`).digest("hex").slice(0, 8).toUpperCase();
  return crypto.timingSafeEqual(Buffer.from(m[2]), Buffer.from(expected));
}

function resolvePlan(tierRaw, cycleRaw, opts = {}) {
  const tier = String(tierRaw || "PRO").trim().toUpperCase();
  const plan = PLANS[tier];
  if (!plan) return null;
  const fallbackCycle = tier === "LFT" ? "lifetime" : "monthly";
  const cycle = String(cycleRaw || fallbackCycle).trim().toLowerCase();
  const spec = plan.cycles[cycle];
  if (!spec) return null;
  const applyHalf = tier === "DEF" && Boolean(opts && opts.defenderDiscount);
  const priceTry = applyHalf ? Math.round(spec.price_try * 0.5) : spec.price_try;
  const priceUsd = applyHalf ? Math.round(spec.price_usd * 0.5) : spec.price_usd;
  return {
    tier: plan.tier,
    name: applyHalf ? `${plan.name} (%50 Ghost Detection İndirimi)` : plan.name,
    max_cameras: plan.max_cameras,
    cycle,
    cycle_label: spec.label,
    duration_days: spec.duration_days,
    price_try: priceTry,
    price_usd: priceUsd,
    original_price_try: spec.price_try,
    original_price_usd: spec.price_usd,
    discount_pct: applyHalf ? 50 : 0,
    recurring: spec.recurring,
  };
}

module.exports = { PLANS, GHOST_DEFENDER_BUNDLE, issueDefenderCoupon, verifyDefenderCoupon, resolvePlan };
