/**
 * Ghost Detection Pro — Billing Plans & Pricing Catalog
 * Tiers map 1-to-1 to ai_engine/license_manager.py (STD, PRO, ENT, LFT).
 */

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
};

function resolvePlan(tierRaw, cycleRaw) {
  const tier = String(tierRaw || "PRO").trim().toUpperCase();
  const plan = PLANS[tier];
  if (!plan) return null;
  const fallbackCycle = tier === "LFT" ? "lifetime" : "monthly";
  const cycle = String(cycleRaw || fallbackCycle).trim().toLowerCase();
  const spec = plan.cycles[cycle];
  if (!spec) return null;
  return {
    tier: plan.tier,
    name: plan.name,
    max_cameras: plan.max_cameras,
    cycle,
    cycle_label: spec.label,
    duration_days: spec.duration_days,
    price_try: spec.price_try,
    price_usd: spec.price_usd,
    recurring: spec.recurring,
  };
}

module.exports = { PLANS, resolvePlan };
