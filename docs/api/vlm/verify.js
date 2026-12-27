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

const PROMPT_TEXT = [
  "You are a conservative retail loss-prevention security verifier reviewing 4 to 8 chronological frames (oldest to newest, stamped #1 t=0.0s ... #8) of one store shopper.",
  "Faces are blurred for KVKK privacy. If an image is split side-by-side with 'EL/CEP ZOOM' on the right, the left half shows the full shopper and shelf context while the right half is a close-up of the shopper's hands, pockets, waist, or bag.",
  "Be strict and avoid false alarms: ONLY choose 'theft' when you CLEARLY see an unpaid store item taken from a shelf/rack/fridge and visually concealed into a pocket, inside a jacket/clothes, waistband, or bag (or consumed).",
  "Do NOT guess 'theft' when hands look empty, when a shopper merely browses/reaches/walks, when an item is returned to a shelf, when holding merchandise openly in hand, or when low resolution makes it unclear whether any store item was concealed.",
  "Classify into ONE verdict:",
  '- "theft": Clearly takes an unpaid store item and conceals it into a pocket, jacket, under clothes, waistband, or personal bag (or consumes it).',
  '- "own_item": Takes their own phone, wallet, or keys from their own pocket/bag and returns it to their own pocket/bag.',
  '- "placing_back": Picks up a store item and returns it onto a shelf, rack, or counter.',
  '- "normal": Empty hands, walking, browsing, adjusting clothes, touching own pocket without hiding a store item, or carrying merchandise openly.',
  '- "uncertain": Too blurry, too dark, occluded, or ambiguous to confirm concealment.',
  'Return ONLY valid JSON: {"verdict":"theft|own_item|placing_back|normal|uncertain","confidence":0.0,"reason_tr":"Kisa 1 cumle Turkce aciklama"}',
].join("\n");

function toAction(verdict, confidence) {
  const v = String(verdict || "uncertain").toLowerCase();
  const c = Math.max(0, Math.min(1, Number(confidence) || 0));
  if (v === "theft" && c >= 0.70) return "alarm";
  if ((v === "own_item" || v === "placing_back" || v === "normal") && c >= 0.78) return "drop";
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
    maxOutputTokens: 180,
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
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    return { ok: false, error: (data && data.error && data.error.message) || `gemini_http_${res.status}` };
  }
  const text =
    data.candidates &&
    data.candidates[0] &&
    data.candidates[0].content &&
    data.candidates[0].content.parts &&
    data.candidates[0].content.parts.map((p) => p.text || "").join("");
  const parsed = parseJsonLoose(text);
  if (!parsed) return { ok: false, error: "gemini_parse_failed" };
  return {
    ok: true,
    provider: model,
    verdict: String(parsed.verdict || "uncertain").toLowerCase(),
    confidence: Math.max(0, Math.min(1, Number(parsed.confidence) || 0)),
    reason_tr: String(parsed.reason_tr || "").slice(0, 180),
  };
}

function shouldEscalateToPro(stage1, escalateBorderline) {
  if (!stage1 || !stage1.ok) return false;
  const v = stage1.verdict;
  const c = Number(stage1.confidence || 0);
  if (v === "uncertain") return true;
  if (v === "theft" && c < 0.80) return true;
  if (v === "normal" && c < 0.80) return true;
  if (escalateBorderline && v === "normal" && c < 0.83) return true;
  return false;
}

async function callGemini(framesB64, contextNote, escalateBorderline = false) {
  const liteModel = String(process.env.GEMINI_MODEL || "gemini-3.5-flash-lite").trim();
  const proModel = String(process.env.GEMINI_PRO_MODEL || "gemini-3.5-flash").trim();

  const stage1 = await callGeminiModel(framesB64, contextNote, liteModel, "", 5500, null);
  if (!stage1.ok) return stage1;

  if (proModel && proModel !== liteModel && shouldEscalateToPro(stage1, escalateBorderline)) {
    try {
      const stage2 = await callGeminiModel(
        framesB64,
        contextNote,
        proModel,
        "Second-pass expert review: examine the EL/CEP ZOOM panels and timestamps extra carefully for fast sleight-of-hand pocket, coat, waistband, or bag concealment vs normal shopping.",
        5000,
        0
      );
      if (stage2.ok) {
        return {
          ...stage2,
          provider: `${liteModel}->${proModel}`,
          escalated: true,
          stage1_verdict: stage1.verdict,
          stage1_confidence: stage1.confidence,
        };
      }
    } catch {
      // Fall back gracefully to Stage 1 result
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
      max_tokens: 160,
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
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, X-Ghost-License");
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
    });
  }
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "Method not allowed" });

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const licId = String(body.license_id || req.headers["x-ghost-license"] || "").trim().toUpperCase();
  const revoked = new Set(
    String(process.env.GHOST_REVOKED_LICENSE_IDS || "")
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean)
  );
  if (licId && revoked.has(licId)) {
    return res.status(403).json({ ok: false, available: false, error: "license_revoked" });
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

  const rawFrames = Array.isArray(body.frames_b64) ? body.frames_b64 : [];
  const frames = rawFrames
    .filter((f) => typeof f === "string" && f.length > 100 && f.length < 480000)
    .slice(0, 8);
  if (frames.length === 0) {
    return res.status(400).json({ ok: false, error: "No valid JPEG frames provided" });
  }

  const trigger = String(body.trigger || "unknown").slice(0, 48);
  const cam = String(body.camera_name || "Kamera").slice(0, 48);
  const escalateBorderline = Boolean(body.escalate_borderline);
  let extraScene = "";
  if (trigger === "team_handoff") {
    extraScene = " | MULTI-PERSON HANDOFF CHECK: Two shoppers are in frame; check if Person A took a store item from a shelf and passed/dropped it to Person B's hands, clothes, or bag.";
  } else if (trigger === "team_shielding") {
    extraScene = " | TEAM SHIELDING CHECK: Two overlapping shoppers near a shelf; check if one partially shields the camera while the other conceals a store item into a pocket, coat, or bag.";
  } else if (trigger === "shelf_sweep") {
    extraScene = " | BULK SHELF-SWEEP CHECK: Check if the shopper rapidly sweeps multiple unpaid items from a shelf into a bag, backpack, or coat.";
  }
  const contextNote = `trigger=${trigger}, camera=${cam}, frames=${frames.length}${extraScene}`;

  try {
    const out = hasCustom
      ? await callOpenAiCompatible(frames, contextNote)
      : await callGemini(frames, contextNote, escalateBorderline);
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
      action: toAction(out.verdict, out.confidence),
      reason_tr: out.reason_tr,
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
