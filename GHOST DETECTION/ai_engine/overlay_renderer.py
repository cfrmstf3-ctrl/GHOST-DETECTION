"""Supervision-style real-time visual overlay renderer for Ghost Detection.

Draws the exact retail behavioral AI visual language on live CCTV frames:
  1. Pixel-level semi-transparent Instance Segmentation masks (green/blue/teal for
     Normal shoppers, amber for Suspicious/Reaching, vivid RED for Item in pocket).
  2. COCO-17 Human Pose skeleton lines & joint dots, highlighting wrist-to-pocket
     interaction links and pocket target zone when active.
  3. Crisp corner-bracketed bounding boxes + stacked top pill badges:
       - Top badge 1: Activity (`ID:3 | Walking`, `Standing`, `Reaching`)
       - Top badge 2: Behavioral status (`Normal` [green] -> `Item in pocket 96%` [RED])
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# COCO-17 skeleton limb pairs (clean body torso + arms + legs; excludes tiny noisy face triangles that distort on CCTV)
SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (5, 6), (5, 11), (6, 12), (11, 12),      # Torso
    (5, 7), (7, 9),                          # Left arm
    (6, 8), (8, 10),                         # Right arm
    (11, 13), (13, 15),                      # Left leg
    (12, 14), (14, 16),                      # Right leg
)
ARM_EDGES = {(5, 7), (7, 9), (6, 8), (8, 10)}
LEG_EDGES = {(11, 13), (13, 15), (12, 14), (14, 16)}

# Distinct calm normal mask colors per person ID (BGR)
NORMAL_MASK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (115, 220, 85),   # Emerald green
    (230, 175, 60),   # Sky blue
    (180, 215, 70),   # Mint teal
    (215, 140, 85),   # Cool azure
)

COLOR_GREEN = (75, 220, 95)
COLOR_AMBER = (0, 180, 255)
COLOR_RED = (40, 40, 255)
COLOR_BLUE = (240, 175, 55)
COLOR_WHITE = (248, 250, 255)
COLOR_DARK = (18, 22, 32)

# Display style of the live view (one per installation; set by the detector from `DetectorConfig.overlay_style`):
#   "sade"    - thin skeleton, soft glow on the hands while suspicious, plain hand zoom insets; a single
#               message pill only while alerting. Operators read the scene, not the HUD.
#   "detayli" - corner box, status/activity pills, focus circle + focus zoom, reticle hand insets.
OVERLAY_STYLES = ("sade", "detayli")
_STYLE = {"name": "sade"}


def set_overlay_style(name: str) -> None:
    _STYLE["name"] = name if name in OVERLAY_STYLES else "sade"


def overlay_style() -> str:
    return _STYLE["name"]


_GLOW_CACHE: Dict[int, np.ndarray] = {}


def draw_glow(canvas: np.ndarray, x: int, y: int, radius: int, color: Tuple[int, int, int], strength: float = 0.55) -> None:
    """Soft additive radial glow (cached Gaussian sprite, ~0.1 ms) around an interaction point."""
    r = int(max(6, min(80, radius)))
    sprite = _GLOW_CACHE.get(r)
    if sprite is None:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        sprite = np.exp(-(xx * xx + yy * yy) / (2.0 * (0.45 * r) ** 2))[:, :, None]
        _GLOW_CACHE[r] = sprite
    h, w = canvas.shape[:2]
    x0, y0, x1, y1 = x - r, y - r, x + r + 1, y + r + 1
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sp = sprite[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] * float(strength)
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    col = np.asarray(color, dtype=np.float32)[None, None, :]
    canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - sp) + col * sp, 0, 255).astype(np.uint8)


def draw_instance_mask(
    canvas: np.ndarray,
    mask: Optional[np.ndarray],
    color: Tuple[int, int, int],
    alpha: float = 0.34,
) -> None:
    """Blend a pixel-level boolean/uint8 segmentation mask onto `canvas` in-place with contour."""
    if mask is None:
        return
    h, w = canvas.shape[:2]
    m = mask
    if m.shape[0] != h or m.shape[1] != w:
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    binary = m > 0
    if not np.any(binary):
        return

    # Fast ROI-only blending (avoids full-frame memory copies on CPU)
    ys, xs = np.where(binary)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    roi = canvas[y1:y2, x1:x2]
    sub_mask = binary[y1:y2, x1:x2]
    col_arr = np.array(color, dtype=np.float32)
    roi[sub_mask] = (roi[sub_mask].astype(np.float32) * (1.0 - alpha) + col_arr * alpha).astype(np.uint8)

    # Crisp mask silhouette contour
    m_u8 = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    m_u8[sub_mask] = 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(roi, contours, -1, color, 1, cv2.LINE_AA)


def draw_skeleton(
    canvas: np.ndarray,
    kps: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    alert_state: str = "normal",
    pocket_box: Optional[Tuple[int, int, int, int]] = None,
    min_conf: float = 0.38,
    thin: bool = False,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Draw geometrically validated COCO-17 body skeleton (zero crooked/flickering low-conf limbs)."""
    if kps is None or len(kps) < 13:
        return
    cf = confs if confs is not None else np.ones(len(kps), dtype=np.float32)

    # Calm emerald-green skeleton for normal shoppers (eliminates flickering yellow/orange clutter),
    # amber only when suspicious, vivid RED only on confirmed alert.
    base_bone = COLOR_RED if alert_state == "alert" else (COLOR_AMBER if alert_state == "suspicious" else (85, 210, 110))
    arm_highlight = COLOR_RED if alert_state == "alert" else (COLOR_AMBER if alert_state == "suspicious" else (105, 225, 130))

    # Reference body scale & bounding envelope to reject hallucinated / crooked outlier limbs
    fh, fw = canvas.shape[:2]
    if bbox is not None:
        bx1, by1, bx2, by2 = bbox
        bw = float(max(12, bx2 - bx1))
        bh = float(max(20, by2 - by1))
        ref_h = bh
        env_x1, env_x2 = bx1 - 0.25 * bw, bx2 + 0.25 * bw
        env_y1, env_y2 = by1 - 0.15 * bh, by2 + 0.18 * bh
    else:
        valid_ys = [
            float(kps[i][1])
            for i in range(5, min(17, len(kps)))
            if float(cf[i]) >= min_conf and float(kps[i][0]) > 1.0 and float(kps[i][1]) > 1.0
        ]
        ref_h = max(48.0, (max(valid_ys) - min(valid_ys)) * 1.35) if len(valid_ys) >= 2 else float(min(fw, fh)) * 0.45
        env_x1, env_y1, env_x2, env_y2 = 0.0, 0.0, float(fw), float(fh)

    def _valid_pt(idx: int) -> Optional[Tuple[int, int]]:
        if idx >= len(kps) or float(cf[idx]) < min_conf:
            return None
        fx, fy = float(kps[idx][0]), float(kps[idx][1])
        if fx <= 1.0 or fy <= 1.0 or fx < env_x1 or fx > env_x2 or fy < env_y1 or fy > env_y2:
            return None
        return int(round(fx)), int(round(fy))

    # Optional subtle pocket interaction band when hand is near/in pocket (detayli mode only)
    if pocket_box is not None and alert_state == "alert":
        px1, py1, px2, py2 = pocket_box
        cv2.rectangle(canvas, (px1, py1), (px2, py2), COLOR_RED, 1, cv2.LINE_AA)

    drawn_joints: set[int] = set()
    for a, b in SKELETON_EDGES:
        pa = _valid_pt(a)
        pb = _valid_pt(b)
        if pa is None or pb is None:
            continue
        xa, ya = pa
        xb, yb = pb
        seg_len = float(np.hypot(xb - xa, yb - ya))
        max_len = (0.68 if (a, b) in LEG_EDGES else 0.56) * ref_h
        if seg_len > max_len:
            continue
        col = arm_highlight if (a, b) in ARM_EDGES else base_bone
        thick = 2 if thin else (3 if (a, b) in ARM_EDGES else 2)
        cv2.line(canvas, (xa, ya), (xb, yb), col, thick, cv2.LINE_AA)
        drawn_joints.add(a)
        drawn_joints.add(b)

    for idx in range(5, min(17, len(kps))):
        if idx not in drawn_joints:
            continue
        pt = _valid_pt(idx)
        if pt is None:
            continue
        x, y = pt
        is_wrist = idx in (9, 10)
        if thin:
            if is_wrist and alert_state == "alert":
                draw_glow(canvas, x, y, 30, COLOR_RED)
            cv2.circle(canvas, (x, y), 3 if is_wrist else 2, base_bone, -1, cv2.LINE_AA)
            continue
        r = 4 if is_wrist else 2
        jcol = COLOR_RED if (is_wrist and alert_state == "alert") else (arm_highlight if is_wrist else COLOR_WHITE)
        cv2.circle(canvas, (x, y), r, jcol, -1, cv2.LINE_AA)
        if is_wrist and alert_state in ("alert", "suspicious"):
            ring_col = COLOR_RED if alert_state == "alert" else COLOR_AMBER
            cv2.circle(canvas, (x, y), 9, ring_col, 2, cv2.LINE_AA)


def _draw_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y_bottom: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.48,
    thickness: int = 1,
) -> int:
    """Draw a compact solid pill label ending at `y_bottom`; returns top y coordinate."""
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x, pad_y = 7, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2
    x1 = max(2, min(w - box_w - 2, x))
    y2 = max(box_h + 2, min(h - 2, y_bottom))
    y1 = y2 - box_h
    x2 = min(w - 2, x1 + box_w)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x1 + pad_x, y2 - pad_y - baseline + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return y1


# ---------------------------------------------------------------------------
# Roboflow Supervision renderer (MIT). Imported in the background on first use (~4 s); until it is ready, or
# if it is missing, the OpenCV renderer below is used. Labels are drawn with a TrueType font, so Turkish
# characters render correctly (OpenCV's Hershey fonts cannot draw them).
# ---------------------------------------------------------------------------
# Internal ASCII labels -> what the operator sees.
DISPLAY_TEXT: Dict[str, str] = {
    "Urun gizlenmis olabilir. Videoyu izleyin.": "Ürün gizlenmiş olabilir. Videoyu izleyin.",
    "Dusme / Bayilma tespit edildi! Acil kontrol edin.": "Düşme / bayılma tespit edildi! Acil kontrol edin.",
    "Yasak bolgeye giris. Kontrol edin.": "Yasak bölgeye giriş. Kontrol edin.",
    "Bolgede uzun sure bekleme. Kontrol edin.": "Bölgede uzun süre bekleme. Kontrol edin.",
    "DUSME / BAYILMA!": "DÜŞME / BAYILMA!",
    "Kendi esyasi": "Kendi eşyası",
    "Elinde": "Elinde",
    "Staff / Excluded": "Personel / hariç",
    "Masked Zone": "Maskeli bölge",
    "Normal": "Normal",
}
# Pieces of what an alert says (`readable`), longer ones first.
_ALERT_WORDS: Tuple[Tuple[str, str], ...] = tuple((k, v) for k, v in DISPLAY_TEXT.items() if k.endswith((".", "!"))) + (
    ("Raftan urun alan kisi kasaya ugramadan cikisa yoneldi.", "Raftan ürün alan kişi kasaya uğramadan çıkışa yöneldi."),
    ("Magazada bir sey yiyor ya da iciyor. Parasi odendi mi bakin.", "Mağazada bir şey yiyor ya da içiyor. Parası ödendi mi, bakın."),
    ("Yapay zeka 10 saniyelik klibi izledi ve dogruladi.", "Yapay zekâ 10 saniyelik klibi izledi ve doğruladı."),
    ("ACIL: KAP-KAC / KOSARAK KACIS!", "ACİL: kapkaç / koşarak kaçış!"),
    ("ACIK CANTAYA URUN BIRAKMA!", "Açık çantaya ürün bırakma!"),
    ("ARKA DONEREK GIZLEME SUPHESI!", "Arkasını dönerek gizleme şüphesi!"),
    ("BEL / MONT ICINE GIZLEME SUPHESI!", "Bele / mont içine gizleme şüphesi!"),
    ("ALT RAF COMELEREK GIZLEME SUPHESI!", "Çömelerek gizleme şüphesi!"),
    ("MAGAZA ICI TUKETIM SUPHESI!", "Mağazada tüketme şüphesi!"),
    ("PAKET ACMA / ALARM SOKME SUPHESI!", "Paket açma / alarm sökme şüphesi!"),
    ("KRITIK: EKIP PASLASMA SUPHESI", "Elden ele verme şüphesi"),
    ("KRITIK: PERDELEME / GOZCU SUPHESI", "Önünü kapatma / gözcü şüphesi"),
    ("KRITIK: TOPLU RAF SUPURME", "Raftan toplu ürün alma"),
    ("COKLU KANIT!", "Birden çok işaret!"),
    ("CAPRAZ KAMERA TAKIBI:", "Başka kamerada:"),
    ("uyarisindaki kisiye", "uyarısındaki kişiye"),
    ("kamerasinda goruldu", "kamerasında görüldü"),
    ("giysi benzerligi", "giysi benzerliği"),
    ("benzer giyinmis", "benzer giyinmiş"),
    ("KISI ICIN UYARI", "KİŞİ İÇİN UYARI"),
    ("Ardisik Tekrar", "Ardışık Tekrar"),
    ("hizli alim", "hızlı alım"),
    ("AI Dogrulama:", "Yapay zekâ:"),
)
_SV_LOCK = threading.Lock()
_SV_STATE = {"status": "idle", "mod": None, "cache": {}}
_FONT_CANDIDATES = (
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeuib.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arialbd.ttf"),
    # Linux (install_linux.sh): without one of these, Supervision falls back to a font with no Turkish glyphs.
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def display_text(text: str) -> str:
    if text in DISPLAY_TEXT:
        return DISPLAY_TEXT[text]
    if text.startswith("Checking "):
        return "Kontrol " + text[len("Checking "):]
    return text


def readable(reason: str) -> str:
    """The text of an alert with Turkish letters. The rules write it without them: OpenCV cannot draw them."""
    for plain, shown in _ALERT_WORDS:
        reason = reason.replace(plain, shown)
    return reason


def _sv_import() -> None:
    try:
        import supervision as sv  # noqa: WPS433

        _SV_STATE["mod"] = sv
        _SV_STATE["status"] = "ready"
    except Exception:
        _SV_STATE["status"] = "missing"


def supervision_module() -> Any:
    """Supervision when it is loaded; starts the background import on first call; None meanwhile."""
    st = _SV_STATE["status"]
    if st == "ready":
        return _SV_STATE["mod"]
    if st == "idle" and os.environ.get("GHOST_SUPERVISION", "1").strip() != "0":
        with _SV_LOCK:
            if _SV_STATE["status"] == "idle":
                _SV_STATE["status"] = "loading"
                threading.Thread(target=_sv_import, name="sv-import", daemon=True).start()
    return None


_LABEL_CACHE_MAX = 256


def _sv_font() -> Optional[str]:
    for p in _FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _sv_label(sv: Any, text: str, bg: Tuple[int, int, int], fsize: int) -> Tuple[np.ndarray, np.ndarray]:
    """Render one rounded label pill with Supervision's RichLabelAnnotator (TrueType) and cache it.

    Returns (premultiplied BGR float32, alpha float32 HxWx1). The pill is drawn once on black and once on
    white; the difference gives exact per-pixel alpha, so anti-aliased rounded corners blend into any frame.
    """
    cache: Dict[Any, Any] = _SV_STATE["cache"]
    key = (text, bg, fsize)
    hit = cache.get(key)
    if hit is not None:
        return hit
    ann_key = ("rich", bg, fsize)
    rich = cache.get(ann_key)
    if rich is None:
        rich = sv.RichLabelAnnotator(
            color=sv.Color(r=int(bg[2]), g=int(bg[1]), b=int(bg[0])),
            text_color=sv.Color(r=COLOR_WHITE[2], g=COLOR_WHITE[1], b=COLOR_WHITE[0]),
            font_path=_sv_font(), font_size=int(fsize), text_padding=6, border_radius=6,
        )
        cache[ann_key] = rich
    pw = int(len(text) * fsize * 0.72) + 40
    ph = int(fsize * 2.2) + 20
    anchor = sv.Detections(xyxy=np.array([[1.0, ph - 2.0, 2.0, ph - 1.0]], dtype=np.float32), class_id=np.array([0]))
    on_black = np.asarray(rich.annotate(np.zeros((ph, pw, 3), np.uint8), anchor, labels=[text])).astype(np.float32)
    on_white = np.asarray(rich.annotate(np.full((ph, pw, 3), 255, np.uint8), anchor, labels=[text])).astype(np.float32)
    alpha = np.clip(1.0 - (on_white - on_black).mean(axis=2, keepdims=True) / 255.0, 0.0, 1.0)
    ys, xs = np.where(alpha[:, :, 0] > 0.02)
    if len(ys) == 0:
        raise ValueError("empty label")
    y0, y1_, x0, x1_ = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = (np.ascontiguousarray(on_black[y0:y1_, x0:x1_]), np.ascontiguousarray(alpha[y0:y1_, x0:x1_]))
    if sum(1 for k in cache if isinstance(k, tuple) and len(k) == 3 and isinstance(k[0], str)) >= _LABEL_CACHE_MAX:
        for k in [k for k in cache if isinstance(k, tuple) and len(k) == 3 and isinstance(k[0], str)][: _LABEL_CACHE_MAX // 2]:
            cache.pop(k, None)
    cache[key] = out
    return out


def draw_crowd_person(canvas: np.ndarray, bbox: Tuple[int, int, int, int], label: Any = "") -> None:
    """Light marker for a tracked-only person from the crowd scan: subtle thin box + optional tiny tag.

    Plain OpenCV (no anti-aliasing, no TrueType pill): about 20 us each, so 50+ people per frame
    cost nothing next to the 40 ms frame budget, and new IDs never fill the label cache.
    """
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (90, 195, 110), 1)
    txt = str(label) if label else ""
    if not txt:
        return
    (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
    ty2 = max(th + base + 2, y1)
    cv2.rectangle(canvas, (x1, ty2 - th - base - 2), (x1 + tw + 4, ty2), (40, 155, 65), -1)
    cv2.putText(canvas, txt, (x1 + 2, ty2 - base - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_WHITE, 1)


def _paste_label(canvas: np.ndarray, label: Tuple[np.ndarray, np.ndarray], x: int, y_bottom: int) -> int:
    """Alpha-composite a cached label so that it ends at `y_bottom`; returns its top y (like _draw_pill)."""
    pm, a = label
    h, w = canvas.shape[:2]
    lh, lw = pm.shape[:2]
    x1 = max(2, min(w - lw - 2, int(x)))
    y2 = max(lh + 2, min(h - 2, int(y_bottom)))
    y1 = y2 - lh
    cw, ch = min(lw, w - x1), min(lh, h - y1)
    if cw <= 0 or ch <= 0 or y1 < 0:
        return y1
    roi = canvas[y1:y1 + ch, x1:x1 + cw]
    roi[:] = np.clip(pm[:ch, :cw] + roi.astype(np.float32) * (1.0 - a[:ch, :cw]), 0, 255).astype(np.uint8)
    return y1


def draw_person_overlay(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    track_id: int,
    activity_label: str,
    status_label: str,
    alert_state: str = "normal",
    mask: Optional[np.ndarray] = None,
    kps: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    pocket_box: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Render full Supervision-style person overlay: mask + skeleton + corner box + stacked pills."""
    x1, y1, x2, y2 = bbox
    if alert_state == "alert":
        box_color = COLOR_RED
        mask_color = COLOR_RED
        pill_bg = (30, 30, 225)
    elif alert_state == "suspicious":
        box_color = COLOR_AMBER
        mask_color = COLOR_AMBER
        pill_bg = (10, 140, 225)
    elif alert_state == "staff":
        box_color = COLOR_BLUE
        mask_color = COLOR_BLUE
        pill_bg = (190, 120, 30)
    else:
        box_color = COLOR_GREEN
        mask_color = NORMAL_MASK_PALETTE[int(track_id) % len(NORMAL_MASK_PALETTE)]
        pill_bg = (40, 155, 65)

    # 1) Pixel-level segmentation mask
    if mask is not None:
        draw_instance_mask(canvas, mask, mask_color, alpha=0.38 if alert_state == "alert" else 0.28)

    if overlay_style() == "sade":
        if kps is not None:
            draw_skeleton(canvas, kps, confs, alert_state=alert_state, pocket_box=None, thin=True, bbox=bbox)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
        if alert_state == "alert":
            sv = supervision_module()
            if sv is not None:
                try:
                    _paste_label(canvas, _sv_label(sv, display_text(status_label), pill_bg, 14), x1, y1 - 3)
                    return
                except Exception:  # noqa: BLE001 - a label must never break the frame; ASCII pill below
                    pass
            _draw_pill(canvas, status_label, x1, y1 - 3, pill_bg, COLOR_WHITE, font_scale=0.48, thickness=1)
        return

    # 2) Skeleton lines & wrist-pocket highlight
    if kps is not None:
        draw_skeleton(canvas, kps, confs, alert_state=alert_state, pocket_box=pocket_box, bbox=bbox)

    # 3) Bounding box with crisp corner accents
    thick = 3 if alert_state == "alert" else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thick, cv2.LINE_AA)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    clen = max(8, min(22, int(min(bw, bh) * 0.20)))
    ct = thick + 1
    for (cx, cy, dx, dy) in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * clen, cy), COLOR_WHITE, ct, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * clen), COLOR_WHITE, ct, cv2.LINE_AA)

    # 4) Stacked top badges: status pill directly above bbox, activity pill above that.
    # Supervision (TrueType, Turkish characters) when loaded; OpenCV Hershey (ASCII) otherwise.
    # The alert message is the status pill; repeating it in the activity pill only doubles the text.
    same_text = activity_label == status_label
    sv = supervision_module()
    if sv is not None:
        try:
            fsize = 15 if alert_state == "alert" else 13
            top_y = _paste_label(canvas, _sv_label(sv, display_text(status_label), pill_bg, fsize), x1, y1 - 3)
            if activity_label:
                act = f"#{track_id}" if same_text else f"#{track_id} · {display_text(activity_label)}"
                _paste_label(canvas, _sv_label(sv, act, COLOR_DARK, 12), x1, top_y - 3)
            return
        except Exception:
            pass
    top_y = _draw_pill(canvas, status_label, x1, y1 - 3, pill_bg, COLOR_WHITE, font_scale=0.50, thickness=2 if alert_state == "alert" else 1)
    if activity_label:
        act_text = f"ID:{track_id}" if same_text else f"ID:{track_id} | {activity_label}"
        _draw_pill(canvas, act_text, x1, top_y - 3, COLOR_DARK, COLOR_WHITE, font_scale=0.44, thickness=1)
