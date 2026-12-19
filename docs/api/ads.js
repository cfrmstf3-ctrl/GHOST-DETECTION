/**
 * Ghost Detection Pro — Central Remote Ad & Sponsor Feed (Vercel Serverless).
 *
 * All free/trial desktop installations fetch this endpoint (or Firebase Firestore
 * `ghost-detection-2413b` -> `ads/active`) so you can rotate real sponsors, affiliate
 * banners, or hosted iframe ad-network tags WITHOUT rebuilding the .exe!
 *
 * Configure via Vercel Env Vars (optional):
 *   AD_MODE            = "sponsor" | "iframe" | "upgrade"
 *   AD_TITLE           = "Sponsor Baslik"
 *   AD_TEXT            = "Kisa aciklama"
 *   AD_CTA             = "Incele"
 *   AD_URL             = "https://..."
 *   AD_IMAGE_URL       = "https://..."
 *   AD_IFRAME_URL      = "https://your-domain.vercel.app/ad-frame.html"
 *   AD_TELEGRAM_FOOTER = "Ghost Detection Ucretsiz Surum • PRO: https://..."
 */
export default function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Cache-Control", "public, s-maxage=300, stale-while-revalidate=600");

  const mode = (process.env.AD_MODE || "sponsor").trim().toLowerCase();
  const payload = {
    ok: true,
    updated_at: new Date().toISOString(),
    rotate_seconds: Number(process.env.AD_ROTATE_SECONDS || 45),
    telegram_footer:
      process.env.AD_TELEGRAM_FOOTER ||
      "Ghost Detection Ücretsiz Sürüm • Reklamsız PRO & Sınırsız Kamera için yükseltin.",
    campaigns: [
      {
        id: process.env.AD_CAMPAIGN_ID || "ghost-pro-launch",
        mode,
        badge: process.env.AD_BADGE || "SPONSOR",
        title: process.env.AD_TITLE || "Ghost Detection PRO — Reklamsız & Sınırsız Kamera",
        text:
          process.env.AD_TEXT ||
          "Sınırsız IP kamera, 7/24 öncelikli destek ve reklamsız yönetim paneli için hemen PRO’ya geçin.",
        cta: process.env.AD_CTA || "PRO’ya Geç",
        url: process.env.AD_URL || "https://github.com/cfrmstf3-ctrl/GHOST-DETECTION",
        image_url: process.env.AD_IMAGE_URL || "",
        iframe_url: process.env.AD_IFRAME_URL || "",
      },
    ],
  };

  res.status(200).json(payload);
}
