/**
 * Ghost Detection Pro — Cloud VLM Verification Gateway (POST /api/vlm/verify)
 *
 * Dual-backend zero-dependency serverless proxy:
 *   1. Custom GPU Server (e.g. Hetzner GEX44 + Qwen2.5-VL OpenAI-compatible):
 *      Set CLOUD_VLM_URL (+ optional CLOUD_VLM_API_KEY, CLOUD_VLM_MODEL)
 *   2. Google Gemini 2.5 Flash (default Pay-as-you-go, ~0.03 TL / clip, 0 TL fixed):
 *      Set GEMINI_API_KEY (+ optional GEMINI_MODEL=gemini-2.5-flash)
 *
 * Security:
 *   - Provider API keys stay strictly on Vercel (NEVER shipped to store PCs).
 *   - Checks GHOST_REVOKED_LICENSE_IDS to block cancelled/refunded licenses.
 *   - Store PC blurs faces locally before sending 6-8 small JPEG frames (~150-300 KB).
 *   - Frames are processed in RAM only and never written to disk.
 */

const { verifyAnySignedLicenseKey } = require("../_lib/license");

const QUOTA_STORE = (globalThis.__ghostVlmQuota = globalThis.__ghostVlmQuota || new Map());
const BURST_STORE = (globalThis.__ghostVlmBurst = globalThis.__ghostVlmBurst || new Map());

function utcDayKey() {
  return new Date().toISOString().slice(0, 10);
}

function getClientIp(req) {
  const xf = String((req.headers && req.headers["x-forwarded-for"]) || "").split(",")[0].trim();
  return xf || String((req.socket && req.socket.remoteAddress) || "unknown").slice(0, 48);
}

async function incrementCounter(bucketKey, ttlSec) {
  // Optional distributed Upstash Redis / Vercel KV atomic counter (falls back to per-instance memory Map)
  const redisUrl = String(process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL || "").trim();
  const redisTok = String(process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN || "").trim();
  if (redisUrl && redisTok) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 1500);
      const r = await fetch(`${redisUrl.replace(/\/+$/, "")}/pipeline`, {
        method: "POST",
        headers: { Authorization: `Bearer ${redisTok}`, "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify([
          ["INCR", bucketKey],
          ["EXPIRE", bucketKey, String(ttlSec)],
        ]),
      });
      clearTimeout(t);
      if (r.ok) {
        const arr = await r.json();
        const val = Number(arr && arr[0] && arr[0].result);
        if (Number.isFinite(val) && val > 0) return val;
      }
    } catch {
      // Fall back to in-memory counter
    }
  }
  const now = Date.now();
  const store = ttlSec <= 120 ? BURST_STORE : QUOTA_STORE;
  // Prune expired buckets lazily
  if (store.size > 2000) {
    for (const [k, v] of store.entries()) {
      if (v.exp <= now) store.delete(k);
    }
  }
  const cur = store.get(bucketKey);
  if (!cur || cur.exp <= now) {
    store.set(bucketKey, { count: 1, exp: now + ttlSec * 1000 });
    return 1;
  }
  cur.count += 1;
  return cur.count;
}

function authorizeStoreRequest(req, body) {
  const licKey = String(body.license_key || (req.headers && req.headers["x-ghost-license-key"]) || "").trim();
  const licId = String(body.license_id || (req.headers && req.headers["x-ghost-license"]) || "").trim().toUpperCase();
  const hwid = String(body.hwid || (req.headers && req.headers["x-ghost-hwid"]) || "").replace(/\s+/g, "").toUpperCase();
  const ua = String((req.headers && req.headers["user-agent"]) || "");

  const revoked = new Set(
    String(process.env.GHOST_REVOKED_LICENSE_IDS || "")
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean)
  );
  if ((licId && revoked.has(licId)) || (hwid && revoked.has(hwid))) {
    return { ok: false, status: 403, error: "license_revoked" };
  }

  const paidLimit = Math.max(10, Number(process.env.VLM_DAILY_QUOTA_PAID || 250));
  const trialKeyLimit = Math.max(5, Number(process.env.VLM_DAILY_QUOTA_TRIAL || 120));
  const freeHwidLimit = Math.max(5, Number(process.env.VLM_DAILY_QUOTA_FREE_TRIAL || 120));
  const allowHwidTrial = String(process.env.VLM_ALLOW_TRIAL_HWID || "1").trim() !== "0";

  // 1) Cryptographically verified Ed25519 GP2/GP license key (paid or signed trial)
  if (licKey) {
    const ver = verifyAnySignedLicenseKey(licKey, hwid);
    if (!ver.valid) {
      return { ok: false, status: ver.reason === "revoked" ? 403 : 401, error: `license_${ver.reason}` };
    }
    return {
      ok: true,
      subject: `LIC:${ver.license_id}`,
      tier: ver.tier,
      dailyLimit: ver.is_paid ? paidLimit : trialKeyLimit,
    };
  }

  // 2) Active 14-day unpaid trial install identified by store HWID + official client User-Agent (tight daily cap)
  if (allowHwidTrial && /^[A-Z0-9_-]{8,64}$/.test(hwid) && ua.startsWith("GhostDetectionPro-VLM/")) {
    return {
      ok: true,
      subject: `HWID:${hwid}`,
      tier: "TRIAL_HWID",
      dailyLimit: freeHwidLimit,
    };
  }

  return { ok: false, status: 401, error: "license_required" };
}

const PROMPT_TEXT = [
  "You are an expert retail loss-prevention security verifier reviewing 4 to 10 chronological frames (oldest to newest, stamped #1 t=0.0s ... #10) of ONE tracked target shopper.",
  "TARGET SELECTION (CRITICAL FOR CROWDED STORES): Only the single suspect being evaluated is framed by thin bright-green outer corner brackets labeled 'HEDEF'. Focus EXCLUSIVELY on that ONE person inside the green 'HEDEF' corners! Completely ignore all other shoppers, bystanders, or staff visible beside or behind them; NEVER blame the 'HEDEF' target for another shopper's hand movement.",
  "CLEAN FRAMES: Images are clean raw video with NO pose skeleton overlay; ONLY faces/heads are anonymized with contour blur for KVKK privacy. If an image is split side-by-side with 'EL/CEP ZOOM' on the right, the left half shows the full target ('HEDEF') and surroundings while the right half is a sharpened close-up of the target's hands, pockets, waist, or bag.",
  "First observe step-by-step across frames: (1) item_seen: did the person hold/grab any product/object in hand? (2) origin_and_type: is the object a personal item (smartphone/phone, wallet, keys, earbuds/AirPods, glasses, card, lighter, personal pouch) OR did it come OUT of the person's own pocket/waist/shirt/bag, OR was it taken from a store shelf/rack/fridge/display? (3) action_flow: where did the hand/item move? (4) hand_after: did the hand emerge empty after touching a pocket/coat/bag?",
  "CHECK PERSONAL OWN ITEMS FIRST BEFORE CHOOSING 'theft': If the object is clearly a smartphone/mobile phone, wallet, keys, earbuds case, glasses, bank/ID card, lighter/vape, or other personal belonging — OR if the person pulled the item OUT of their own pocket, waist, shirt, hoodie, coat, or bag first and put/tucked it into ANY of their own pockets, belly/waistband/under-shirt, coat, or bag without taking a store product from a shelf/display — OR if the person was looking down at/using their own phone or holding it to their ear and then put it away — ALWAYS classify as 'own_item' with high confidence (0.85-0.98)!",
  "Choose 'theft' ONLY when the object is NOT a personal own item: the person picks up or holds a retail product/merchandise (from a shelf, rack, fridge, counter, table, or store packaging that did NOT come from their own pocket/body) and visually tucks, stuffs, hides, drops, or slips it into a pocket, waistband, inside a jacket/hoodie/shirt, or inside a personal bag/stroller — OR consumes an unpaid store product, OR sprints out / walks out unpaid.",
  "Do NOT require a full supermarket aisle to be visible in tight/demo cameras, BUT if no store shelf pickup is visible and the object looks like a phone, wallet, keys, or came out of their own pocket/waist/clothes/bag, choose 'own_item' — NOT 'theft'!",
  "Cameras may be mounted at high ceiling angles (45-75 deg top-down), 90-deg side aisle profiles, back/diagonal corners, or wide lenses with distant shoppers. From steep/top-down/rear angles, examine shelf-reach followed by elbows pulling tightly inward into chest/waist/coat/open bag, sudden jacket/bag bulge, crouched low-shelf tuck, or an item disappearing from hand before walking away.",
  "Avoid false alarms strictly when: hands are empty throughout (even if resting inside pockets!), merely walking/browsing, touching face/chin/glasses/hair, adjusting shirt/hoodie/collar/belt without hiding an object, placing merchandise into an open store shopping basket or wheeled shopping cart ('normal'), returning an item back onto a shelf/table ('placing_back'), holding an item openly without hiding it, or handling/pocketing/tucking their own personal item ('own_item').",
  "Classify into ONE verdict:",
  '- "own_item": Holds, checks, uses, or pulls their own phone, wallet, keys, earbuds, glasses, or personal item (from own pocket/waist/bag or already in hand without grabbing from a shelf) and puts/tucks it into their own pocket, belly/waistband/under-shirt, jacket, or bag.',
  '- "theft": Conceals/stuffs/drops a store product/unpaid merchandise (NOT own phone/wallet/personal item) into a pocket, jacket, hoodie, under clothes, waistband, or bag, consumes an unpaid item, or flees unpaid.',
  '- "placing_back": Picks up an item and puts it back down onto a shelf, rack, table, or counter.',
  '- "normal": Empty hands, walking, browsing, adjusting clothes without hiding an object, or holding an item openly without concealing it.',
  '- "uncertain": Too blurry, too dark, occluded, or genuinely ambiguous.',
  'Return ONLY valid JSON with observations FIRST: {"item_seen":"yes|no|unclear","action_flow":"short 6-12 word English motion summary","hand_after":"empty|holding|put_back|unclear","verdict":"theft|own_item|placing_back|normal|uncertain","confidence":0.0,"reason_tr":"Kisa 1 cumle Turkce aciklama"}',
].join("\n");

function toAction(verdict, confidence) {
  const v = String(verdict || "uncertain").toLowerCase();
  const c = Math.max(0, Math.min(1, Number(confidence) || 0));
  if (v === "theft" && c >= 0.70) return "alarm";
  if (v === "own_item" && c >= 0.50) return "drop";
  if ((v === "placing_back" || v === "normal") && c >= 0.78) return "drop";
  return "suspect";
}

function parseJsonLoose(text) {
  const s = String(text || "").trim();
  const m = s.match(/\{[\s\S]*\}/);
  if (!m) return null;
  try {
    return JSON.parse(m[0]);
  } catch {
    return null;
  }
}

function isTransientGeminiError(err, status = 0) {
  if ([429, 500, 502, 503, 504].includes(Number(status))) return true;
  const low = String(err || "").toLowerCase();
  return ["high demand", "overloaded", "temporarily", "unavailable", "timeout", "abort", "503", "429"].some((t) => low.includes(t));
}

async function callGeminiModel(framesB64, contextNote, model, extraInstruction = "", timeoutMs = 6000, thinkingBudget = null) {
  const apiKey = String(process.env.GEMINI_API_KEY || "").trim();
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const prompt = extraInstruction
    ? `${PROMPT_TEXT}\n${extraInstruction}\nContext: ${contextNote}`
    : `${PROMPT_TEXT}\nContext: ${contextNote}`;
  const parts = [{ text: prompt }];
  for (const b64 of framesB64) {
    parts.push({ inline_data: { mime_type: "image/jpeg", data: b64 } });
  }

  const genConfig = {
    temperature: 0.1,
    maxOutputTokens: 280,
    responseMimeType: "application/json",
  };
  if (thinkingBudget !== null) {
    genConfig.thinkingConfig = { thinkingBudget };
  }

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res;
  let data;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: ctrl.signal,
      body: JSON.stringify({
        contents: [{ role: "user", parts }],
        generationConfig: genConfig,
      }),
    });
    data = await res.json();
  } catch (err) {
    const msg = String((err && err.message) || err || "gemini_fetch_error");
    return { ok: false, error: msg.slice(0, 140), transient: isTransientGeminiError(msg, 0) };
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    const msg = (data && data.error && data.error.message) || `gemini_http_${res.status}`;
    return { ok: false, error: msg, transient: isTransientGeminiError(msg, res.status) };
  }
  const text =
    data.candidates &&
    data.candidates[0] &&
    data.candidates[0].content &&
    data.candidates[0].content.parts &&
    data.candidates[0].content.parts.filter((p) => !p.thought).map((p) => p.text || "").join("");
  const parsed = parseJsonLoose(text);
  if (!parsed) return { ok: false, error: "gemini_parse_failed", transient: false };
  return {
    ok: true,
    provider: model,
    verdict: String(parsed.verdict || "uncertain").toLowerCase(),
    confidence: Math.max(0, Math.min(1, Number(parsed.confidence) || 0)),
    reason_tr: String(parsed.reason_tr || "").slice(0, 180),
    item_seen: String(parsed.item_seen || "").slice(0, 24),
    hand_after: String(parsed.hand_after || "").slice(0, 24),
  };
}

function shouldEscalateToPro(stage1, escalateBorderline, distantCctv = false) {
  if (!stage1 || !stage1.ok) return false;
  const v = stage1.verdict;
  const c = Number(stage1.confidence || 0);
  if (v === "uncertain") return true;
  if (v === "theft" && c < (distantCctv ? 0.88 : 0.86)) return true;
  if (v === "normal" && c < 0.90) return true;
  if (escalateBorderline && (v === "normal" || v === "placing_back") && c < 0.94) return true;
  if (escalateBorderline && v === "own_item" && c < 0.82) return true;
  return false;
}

async function callGemini(framesB64, contextNote, escalateBorderline = false, distantCctv = false) {
  const liteModel = String(process.env.GEMINI_MODEL || "gemini-3.5-flash-lite").trim();
  const proModel = String(process.env.GEMINI_PRO_MODEL || "gemini-3-flash-preview").trim();

  const stage1Chain = Array.from(new Set([liteModel, "gemini-3.1-flash-lite", "gemini-3-flash-preview"].filter(Boolean)));
  let stage1 = { ok: false, error: "no_models" };
  for (const m of stage1Chain) {
    stage1 = await callGeminiModel(framesB64, contextNote, m, "", 5500, null);
    if (stage1.ok || !stage1.transient) break;
  }
  if (!stage1.ok) return stage1;

  if (shouldEscalateToPro(stage1, escalateBorderline, distantCctv)) {
    const stage2Note = distantCctv
      ? "Second-pass distant ceiling CCTV expert review: compare the left 'RAF' wide-aisle panel and the right 'HD YAKIN' enhanced close-up (including any thin cyan->yellow hand trajectory arrows) across timestamps. First verify whether the object is the person's OWN personal item (phone, wallet, keys, or pulled out of their own pocket/bag -> 'own_item'). Confirm 'theft' ONLY if you see the tracked shopper (green box) take a store product from a shelf/rack and conceal it inside a pocket, jacket, coat, waistband, or personal bag (or consume it); otherwise choose 'own_item', 'normal', 'placing_back', or 'uncertain'."
      : "Second-pass expert review: examine the EL/CEP ZOOM panels and timestamps extra carefully. First verify whether the object is a personal item (smartphone, wallet, keys, earbuds, or pulled from own pocket/waist/bag -> classify as 'own_item'). Classify as 'theft' ONLY when unpaid store merchandise (not a personal item) is concealed into a pocket, coat, waistband, or bag.";
    const stage2Specs = [];
    if (proModel && proModel !== stage1.provider) stage2Specs.push([proModel, null]);
    if ("gemini-3-flash-preview" !== proModel && "gemini-3-flash-preview" !== stage1.provider) stage2Specs.push(["gemini-3-flash-preview", null]);
    stage2Specs.push([liteModel, 512]);
    for (const [m, tb] of stage2Specs) {
      try {
        const stage2 = await callGeminiModel(framesB64, contextNote, m, stage2Note, 5500, tb);
        if (stage2.ok) {
          return {
            ...stage2,
            provider: `${stage1.provider}->${tb ? `${m}[think]` : m}`,
            escalated: true,
            stage1_verdict: stage1.verdict,
            stage1_confidence: stage1.confidence,
          };
        }
      } catch {
        // Try next fallback model
      }
    }
  }
  return { ...stage1, escalated: false };
}

async function callOpenAiCompatible(framesB64, contextNote) {
  const url = String(process.env.CLOUD_VLM_URL || "").trim();
  const apiKey = String(process.env.CLOUD_VLM_API_KEY || "").trim();
  const model = String(process.env.CLOUD_VLM_MODEL || "Qwen/Qwen2.5-VL-7B-Instruct").trim();
  const content = [{ type: "text", text: `${PROMPT_TEXT}\nContext: ${contextNote}` }];
  for (const b64 of framesB64) {
    content.push({ type: "image_url", image_url: { url: `data:image/jpeg;base64,${b64}` } });
  }
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const res = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model,
      temperature: 0.1,
      max_tokens: 260,
      messages: [{ role: "user", content }],
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    return { ok: false, error: (data.error && data.error.message) || `vlm_http_${res.status}` };
  }
  const text = data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content;
  const parsed = parseJsonLoose(text);
  if (!parsed) return { ok: false, error: "vlm_parse_failed" };
  return {
    ok: true,
    provider: model,
    verdict: String(parsed.verdict || "uncertain").toLowerCase(),
    confidence: Math.max(0, Math.min(1, Number(parsed.confidence) || 0)),
    reason_tr: String(parsed.reason_tr || "").slice(0, 180),
  };
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, GET, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, X-Ghost-License, X-Ghost-License-Key, X-Ghost-HWID");
  if (req.method === "OPTIONS") return res.status(204).end();

  const hasCustom = Boolean(String(process.env.CLOUD_VLM_URL || "").trim());
  const hasGemini = Boolean(String(process.env.GEMINI_API_KEY || "").trim());

  if (req.method === "GET") {
    const liteModel = String(process.env.GEMINI_MODEL || "gemini-3.5-flash-lite").trim();
    const proModel = String(process.env.GEMINI_PRO_MODEL || "gemini-3.5-flash").trim();
    return res.status(200).json({
      ok: true,
      ready: hasCustom || hasGemini,
      provider: hasCustom ? "custom-gpu-vlm" : hasGemini ? liteModel : "not_configured",
      escalation_provider: hasCustom ? null : hasGemini ? proModel : null,
      auth_enforced: true,
      daily_quota_paid: Math.max(10, Number(process.env.VLM_DAILY_QUOTA_PAID || 250)),
      daily_quota_trial: Math.max(5, Number(process.env.VLM_DAILY_QUOTA_FREE_TRIAL || 120)),
    });
  }
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });

  let body = {};
  try {
    body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  } catch {
    return res.status(400).json({ ok: false, available: false, error: "invalid_json" });
  }

  // 1) License / HWID authorization + revocation check (blocks anonymous Gemini bill abuse)
  const auth = authorizeStoreRequest(req, body);
  if (!auth.ok) {
    return res.status(auth.status).json({
      ok: false,
      available: false,
      error: auth.error,
      reason: auth.error === "license_required" ? "Gecerli Ghost Detection lisansi veya HWID gerekli." : auth.error,
    });
  }

  if (!hasCustom && !hasGemini) {
    return res.status(200).json({
      ok: true,
      available: false,
      verdict: "uncertain",
      action: "suspect",
      reason: "GEMINI_API_KEY veya CLOUD_VLM_URL henuz Vercel ortam degiskenlerine eklenmedi.",
    });
  }

  // 2) Per-minute burst protection (15/min) + per-store daily quota (250/day paid, 30/day unpaid trial)
  const day = utcDayKey();
  const minBucket = Math.floor(Date.now() / 60000);
  const burstLimit = Math.max(5, Number(process.env.VLM_BURST_PER_MIN || 15));
  const burstCount = await incrementCounter(`vlm:burst:${auth.subject}:${minBucket}`, 75);
  if (burstCount > burstLimit) {
    return res.status(429).json({
      ok: false,
      available: false,
      error: "rate_limited",
      reason: "Dakikalik VLM hiz limiti asildi; yerel motor kesintisiz devam eder.",
    });
  }
  const dayCount = await incrementCounter(`vlm:day:${day}:${auth.subject}`, 90000);
  if (dayCount > auth.dailyLimit) {
    return res.status(429).json({
      ok: false,
      available: false,
      error: "daily_quota_exceeded",
      quota: { used: dayCount, limit: auth.dailyLimit, tier: auth.tier, day },
      reason: `Gunluk Bulut AI kotasi (${auth.dailyLimit}) doldu; yerel motor kesintisiz devam eder.`,
    });
  }
  if (auth.tier === "TRIAL_HWID") {
    const ip = getClientIp(req);
    const ipCount = await incrementCounter(`vlm:ip:${day}:${ip}`, 90000);
    if (ipCount > auth.dailyLimit) {
      return res.status(429).json({
        ok: false,
        available: false,
        error: "ip_trial_quota_exceeded",
        quota: { used: ipCount, limit: auth.dailyLimit, tier: auth.tier, day },
      });
    }
  }

  const rawFrames = Array.isArray(body.frames_b64) ? body.frames_b64 : [];
  const frames = rawFrames
    .filter((f) => typeof f === "string" && f.length > 100 && f.length < 480000)
    .slice(0, 10);
  if (frames.length === 0) {
    return res.status(400).json({ ok: false, error: "No valid JPEG frames provided" });
  }

  const trigger = String(body.trigger || "unknown").slice(0, 48);
  const cam = String(body.camera_name || "Kamera").slice(0, 48);
  const escalateBorderline = Boolean(body.escalate_borderline);
  const distantCctv = Boolean(body.distant_cctv || trigger === "overhead_conceal" || trigger === "shelf_delta_conceal" || trigger === "departure_final_check");
  const trajHint = body.has_trajectory ? " Thin cyan->yellow arrows on the zoomed panel ('EL/CEP ZOOM' or 'HD YAKIN') trace the shopper's wrist/hand movement path." : "";
  const targetHint = body.crowded_scene
    ? " | CROWDED STORE TARGET LOCK ('HEDEF'): Multiple shoppers are visible in the store! Evaluate EXCLUSIVELY the single person framed inside the thin bright-green 'HEDEF' corner brackets and ignore all bystanders."
    : (body.has_target_box ? " | TARGET LOCK ('HEDEF'): Focus strictly on the person framed inside the thin bright-green 'HEDEF' corner brackets." : "");
  const hasPost = Boolean(body.has_post_trigger);
  const storeCtx = String(body.store_context || "").replace(/[\r\n\t]+/g, " ").trim().slice(0, 280);
  let extraScene = "";
  if (trigger === "team_handoff") {
    extraScene = " | MULTI-PERSON HANDOFF CHECK: Two shoppers are in frame; check if Person A took a store item from a shelf and passed/dropped it to Person B's hands, clothes, or bag.";
  } else if (trigger === "team_shielding") {
    extraScene = " | TEAM SHIELDING CHECK: Two overlapping shoppers near a shelf; check if one partially shields the camera while the other conceals a store item into a pocket, coat, or bag.";
  } else if (trigger === "shelf_sweep") {
    extraScene = " | BULK SHELF-SWEEP CHECK: Check if the shopper rapidly sweeps multiple unpaid items from a shelf into a bag, backpack, or coat.";
  } else if (trigger === "open_bag_drop") {
    extraScene = " | OPEN BAG / STROLLER DROP CHECK: The shopper's hand hovered above an open bag/backpack/stroller mouth right after shelf interaction and plunged downward into the opening. Verify whether an unpaid store item was dropped inside the bag.";
  } else if (trigger === "back_turn_conceal") {
    extraScene = " | BACK-TURN BODY-SHIELDING CONCEALMENT CHECK: Frame #1 shows the shopper interacting with the shelf/item, then they turned their back/side to the camera hiding their wrists with elbows tucked inward before turning away. Compare BEFORE (holding item) vs AFTER (empty hands / coat or bag bulge) to confirm concealment.";
  } else if (trigger === "waistband_tuck") {
    extraScene = " | TWO-HAND WAISTBAND / INNER-JACKET TUCK CHECK: After shelf interaction, both hands converged at the central torso/belt/inner-jacket (classic lift-jacket-and-stuff concealment). Verify carefully across frames.";
  } else if (trigger === "crouch_conceal") {
    extraScene = " | LOW-SHELF CROUCH CONCEALMENT CHECK: Shopper crouched down near a bottom shelf after shelf interaction and lingered/tucked near low coat/backpack/ankles before standing up. Verify whether an unpaid store item was concealed rather than merely inspecting low-shelf labels.";
  } else if (trigger === "in_store_consumption") {
    extraScene = " | IN-STORE CONSUMPTION CHECK: After shelf interaction, the shopper repeatedly/sustainedly brought an item to their mouth (not a phone call at the ear). Confirm 'theft' if they are eating/drinking unpaid store merchandise in the aisle.";
  } else if (trigger === "package_tamper_detag") {
    extraScene = " | PACKAGE RIPPING / DETAGGING CHECK: After shelf grab, both hands worked closely together in front of chest/waist with tearing/prying motion (opening a box or removing a security tag). Verify carefully across frames.";
  } else if (trigger === "grab_and_run") {
    extraScene = " | GRAB-AND-RUN SPRINT CHECK: Immediately after shelf interaction / picking an item, the shopper suddenly sprinted rapidly toward the exit without stopping at the cashier. Confirm 'theft' if fleeing with unpaid merchandise.";
  } else if (trigger === "multi_cue_corroborated") {
    extraScene = " | MULTI-CUE CORROBORATED CHECK: Multiple independent physical signals (e.g. tracked object disappearance, palm vanish, coat/bag bulge, shelf change, counter-surveillance head scan) fired together within 10s. Review all frames carefully for theft concealment.";
  } else if (trigger === "bulge_conceal") {
    extraScene = " | COAT / BAG BULGE COMPARISON: Frame #1 shows the shopper BEFORE shelf interaction (flat coat/bag), while later frames show a noticeable coat/hoodie/bag volume expansion after shelf interaction. Compare silhouette before vs after to confirm if unpaid merchandise was stuffed inside.";
  } else if (trigger === "walkout_unpaid_exit") {
    extraScene = " | OPEN-CARRY WALK-OUT CHECK: The shopper held an object openly after shelf interaction and walked directly toward the exit without stopping at the cashier. Confirm 'theft' if they are walking out carrying unpaid store merchandise, or 'normal' if empty-handed / own item.";
  } else if (trigger === "object_tracked_conceal") {
    extraScene = " | TRACKED OBJECT CONCEALMENT: The persistent object tracker locked onto a specific item held in the shopper's hand across multiple frames, tracked its trajectory into a pocket/jacket/bag, and verified the item vanished from both hands and was NOT left behind on the shelf or table. Verify concealment carefully.";
  } else if (trigger === "item_vanish_conceal") {
    extraScene = " | ITEM-IN-HAND VANISH CHECK: Local palm analysis detected an object visibly held in the shopper's hand that disappeared right after the hand went into a pocket, jacket, hoodie, waistband, or bag and emerged empty. Verify carefully across timestamps.";
  } else if (trigger === "departure_final_check") {
    extraScene = ` | FULL-ARC DEPARTURE CHECK: This distant shopper interacted with a shelf and is now leaving the aisle. Review earliest frames (#1-#3 at shelf) vs latest frames (#6-#8 departing) to confirm if an item taken from the shelf disappeared into a pocket, coat, waistband, or personal bag.${trajHint}`;
  } else if (trigger === "shelf_delta_conceal") {
    extraScene = ` | SHELF-DELTA + DISTANT CCTV CHECK: Shelf pixels visibly changed where this shopper paused before departing. Compare left 'RAF' wide panel and right 'HD YAKIN' close-up to confirm if a store item was concealed into a pocket, coat, or personal bag.${trajHint}`;
  } else if (distantCctv) {
    extraScene = ` | DISTANT CEILING CCTV MODE: Left panel ('RAF') shows the wide aisle/shelf with a thin green box around the tracked shopper; right panel ('HD YAKIN') is a contrast-enhanced close-up of that shopper (face blurred for KVKK). Stay conservative on ordinary browsing/walking, and confirm 'theft' only when the shopper clearly takes a store item from the shelf and tucks/conceals it into a pocket, coat, waistband, or personal bag.${trajHint}`;
  }
  if (!distantCctv && trajHint) {
    extraScene += trajHint;
  }
  if (targetHint) {
    extraScene += targetHint;
  }
  if (hasPost) {
    extraScene += " | POST-TRIGGER OUTCOME FRAMES INCLUDED: The final 2-3 frames were captured 1.0-1.5s AFTER the concealment motion so you can verify whether the hand emerged empty (item hidden -> theft) or still holds/returned the item.";
  }
  if (storeCtx) {
    extraScene += ` | ${storeCtx}`;
  }
  const contextNote = `trigger=${trigger}, camera=${cam}, frames=${frames.length}${extraScene}`;

  try {
    const out = hasCustom
      ? await callOpenAiCompatible(frames, contextNote)
      : await callGemini(frames, contextNote, escalateBorderline, distantCctv);
    if (!out.ok) {
      return res.status(200).json({
        ok: true,
        available: false,
        verdict: "uncertain",
        action: "suspect",
        reason: out.error || "vlm_error",
      });
    }
    return res.status(200).json({
      ok: true,
      available: true,
      provider: out.provider,
      escalated: Boolean(out.escalated),
      verdict: out.verdict,
      confidence: out.confidence,
      item_seen: String(out.item_seen || ""),
      hand_after: String(out.hand_after || ""),
      action: toAction(out.verdict, out.confidence),
      reason_tr: out.reason_tr,
      quota: { used: dayCount, limit: auth.dailyLimit, tier: auth.tier, day },
    });
  } catch (err) {
    return res.status(200).json({
      ok: true,
      available: false,
      verdict: "uncertain",
      action: "suspect",
      reason: String(err.message || err).slice(0, 120),
    });
  }
};
