const crypto = require("crypto");

const GHOST_DEFENDER_SHOP = "https://docs-chi-ashen-50.vercel.app";

/** The packages of Ghost Detection Pro. The tiers are those of ai_engine/license_manager.py. */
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
      "Uyarılar Telegram ile telefona gelir",
      "Görüntüler mağazanın kendi bilgisayarında incelenir",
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
  return `GDEF50-${tag}-${sig}`;
}

/** The chosen package as it is written into the order, or null: nothing is guessed when something is missing. */
function resolvePlan(tierRaw, cycleRaw) {
  const tier = String(tierRaw || "").trim().toUpperCase();
  const cycle = String(cycleRaw || "").trim().toLowerCase();
  const plan = Object.hasOwn(PLANS, tier) && PLANS[tier];
  const spec = plan && Object.hasOwn(plan.cycles, cycle) && plan.cycles[cycle];
  if (!spec) return null;
  return {
    tier,
    name: plan.name,
    max_cameras: plan.max_cameras,
    cycle,
    cycle_name: { monthly: "Aylık", yearly: "Yıllık", lifetime: "Ömür boyu" }[cycle],
    duration_days: spec.duration_days,
    price_try: spec.price_try,
    price_usd: spec.price_usd,
    recurring: spec.recurring,
  };
}
/** 249000, "TRY" -> "2.490,00 TL" */
const money = (amount, currency) =>
  `${(amount / 100).toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ${currency === "TRY" ? "TL" : currency}`;

/** "20271231" -> "31.12.2027" */
const expiryText = (ymd) => (ymd === "20991231" ? "süresiz" : `${ymd.slice(6, 8)}.${ymd.slice(4, 6)}.${ymd.slice(0, 4)}`);

module.exports = { PLANS, GHOST_DEFENDER_SHOP, issueDefenderCoupon, resolvePlan, money, expiryText };
