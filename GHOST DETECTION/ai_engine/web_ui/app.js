/* Ghost Detection Pro v2.3.0 — Modular Accessible Web UI Controller */
'use strict';

const S = {
  alerts: [],
  kept: [],  // confirmed incidents, however old; `alerts` holds the latest hundred of all kinds
  cases: [],
  faReasons: [
    'Müşteri kendi telefonunu/eşyasını koydu',
    'Ürünü rafa geri bıraktı',
    'Alışveriş sepetine/poşetine koydu',
    'Personel / kasiyer hareketi',
    'Diğer',
  ],
  cameras: [],
  activeCam: '',
  selectedAlertId: '',
  session: null,
  drawKind: null,
  drawPts: [],
  mobileUrl: '',
  vlabJobId: '',
  vlabTimer: null,
  lastHandover: '',
  lastLicKey: '',
  cfg: {},
  closed: false,
};

const $ = id => document.getElementById(id);

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
}

function toast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(t._tm);
  t._tm = setTimeout(() => { t.style.display = 'none'; }, 3400);
}

/* A notice over the whole window. `later`: seconds after which it may be put aside; without it the notice stays. */
function showCover({ title, text, note = '', button = '', onClick = null, later = 0 }) {
  $('coverTitle').textContent = title;
  $('coverText').textContent = text;
  $('coverNote').textContent = note;
  $('coverBtn').textContent = button;
  $('coverBtn').style.display = button ? 'inline-flex' : 'none';
  $('coverBtn').onclick = onClick;
  $('coverSkip').style.display = 'none';
  $('coverSkip').onclick = () => { $('cover').style.display = 'none'; };
  $('cover').style.display = 'grid';
  if (button) $('coverBtn').focus();
  if (later) setTimeout(() => { $('coverSkip').style.display = 'inline-flex'; }, later * 1000);
}

async function api(url, opts = {}) {
  let r;
  try { r = await fetch(url, opts); } catch (e) { return { ok: false, status: 0, data: { error: 'Program yanıt vermiyor.' } }; }
  if (r.status === 401 && S.cfg.panel_login && !url.startsWith('/api/auth/')) location.reload();  // the session has ended: log in again
  const ct = r.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    const j = await r.json();
    return { ok: r.ok, status: r.status, data: j };
  }
  return { ok: r.ok, status: r.status, data: null };
}

/* ==================== ACCESSIBILITY & NAVIGATION ==================== */
function setToggle(el, on) {
  el.textContent = on ? 'Açık' : 'Kapalı';
  el.setAttribute('aria-pressed', on ? 'true' : 'false');
  el.classList.toggle('btn-primary', on);
}
function setLargeText(on) {
  document.documentElement.classList.toggle('large-text', on);
  localStorage.setItem('ghost_large_text', on ? '1' : '0');
  setToggle($('btnLargeText'), on);
}
setLargeText(localStorage.getItem('ghost_large_text') === '1');
$('btnLargeText').onclick = () => setLargeText(!document.documentElement.classList.contains('large-text'));

const TITLES = {
  live: 'Canlı izleme',
  incidents: 'Olaylar',
  health: 'Sistem durumu',
  reports: 'Raporlar',
  settings: 'Ayarlar',
};

function switchSection(sec) {
  if (!TITLES[sec]) sec = 'live';
  document.querySelectorAll('.section').forEach(el => el.classList.toggle('active', el.id === 'sec-' + sec));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.sec === sec));
  $('pageTitle').textContent = TITLES[sec] || sec;
  if (sec === 'incidents') loadIncidents();
  if (sec === 'health') { loadHealth(); runDiagnostics(); loadTrials(); }
  if (sec === 'reports') { loadPerformanceReport(); loadCalibrationProposal(); }
  if (sec === 'settings') loadSettings();
}

document.querySelectorAll('.nav-btn').forEach(b => {
  b.onclick = () => switchSection(b.dataset.sec);
});

document.addEventListener('keydown', e => {
  if (e.altKey && e.key >= '1' && e.key <= '5') {
    const order = ['live', 'incidents', 'health', 'reports', 'settings'];
    switchSection(order[Number(e.key) - 1]);
  }
});

/* ==================== LIVE FEED & POLYGON ROI DRAWING ==================== */
function renderCamButtons() {
  // One camera needs no picker at all.
  $('camButtons').style.display = S.cameras.length > 1 ? 'flex' : 'none';
  if (S.cameras.length < 2) return;
  const btn = (name, text, off) => `<button class="btn btn-sm${S.activeCam === name ? ' btn-primary' : ''}" data-cam="${esc(name)}">${esc(text)}${off ? ' (bağlı değil)' : ''}</button>`;
  $('camButtons').innerHTML = btn('', `Tümü (${S.cameras.length})`) + S.cameras.map(c => btn(c.name, c.name, !c.connected)).join('');
  $('camButtons').querySelectorAll('[data-cam]').forEach(b => { b.onclick = () => selectCamera(b.dataset.cam); });
}

function selectCamera(name) {
  if (S.drawKind) stopDraw();
  S.activeCam = name;
  renderCamButtons();
  showLiveView();
}

/* One camera: a single enlarged stream. Several cameras: a grid of tiles; a click enlarges one. */
function showLiveView() {
  const grid = S.cameras.length > 1 && !S.activeCam;
  $('camGrid').style.display = grid ? 'grid' : 'none';
  $('gridTools').style.display = grid ? 'flex' : 'none';
  $('singleView').style.display = grid ? 'none' : 'block';
  resetZoom();
  // Browsers allow ~6 open connections per server: only the enlarged camera holds a stream open.
  if (grid) { $('liveImg').removeAttribute('src'); buildGrid(); } else {
    const cam = S.activeCam || S.cameras[0]?.name || '';
    $('liveImg').src = `/video_feed?${cam ? `camera=${encodeURIComponent(cam)}&` : ''}_t=${Date.now()}`;
  }
  renderLiveSettings();
}

function buildGrid() {
  const n = S.cameras.length;
  const pick = localStorage.getItem('ghost_grid_cols') || 'auto';
  $('gridCols').value = pick;
  $('camGrid').style.setProperty('--cols', pick === 'auto' ? (n <= 4 ? 2 : (n <= 9 ? 3 : 4)) : pick);
  $('camGrid').innerHTML = S.cameras.map((c, i) => `
    <button class="cam-tile${c.connected ? '' : ' offline'}" data-i="${i}" aria-label="${esc(c.name)} kamerasını büyüt">
      <img alt="" draggable="false"><span class="pill cam-name"></span>
    </button>`).join('');
  $('camGrid').querySelectorAll('.cam-tile').forEach(t => { t.onclick = () => selectCamera(S.cameras[Number(t.dataset.i)].name); });
  labelTiles();
}

function labelTiles() {
  $('camGrid').querySelectorAll('.cam-tile').forEach(t => {
    const c = S.cameras[Number(t.dataset.i)];
    if (!c) return;
    t.classList.toggle('offline', !c.connected);
    t.querySelector('.cam-name').textContent = c.connected ? `${c.name} • ${c.person_count || 0} kişi` : `${c.name} • bağlantı yok`;
  });
}

let gridTurn = 0;
async function refreshGrid() {
  const tiles = [...$('camGrid').querySelectorAll('.cam-tile')];
  const visible = !document.hidden && $('camGrid').style.display !== 'none' && $('sec-live').classList.contains('active');
  if (visible && tiles.length) {
    // Up to 4 parallel requests, so alerts and settings never wait behind the pictures.
    const batch = tiles.length <= 4 ? tiles : [0, 1, 2, 3].map(k => tiles[(gridTurn + k) % tiles.length]);
    gridTurn = (gridTurn + batch.length) % tiles.length;
    await Promise.all(batch.map(async t => {
      const c = S.cameras[Number(t.dataset.i)];
      if (!c) return;
      try {
        const r = await fetch(`/camera_tile.jpg?camera=${encodeURIComponent(c.name)}&since=${t.dataset.seq || -1}`);
        if (r.status !== 200) return;
        t.dataset.seq = r.headers.get('X-Frame-Seq') || -1;
        const img = t.querySelector('img'), old = img.src;
        img.src = URL.createObjectURL(await r.blob());
        if (old) URL.revokeObjectURL(old);
      } catch (e) { /* the engine is restarting; the next turn retries */ }
    }));
  }
  setTimeout(refreshGrid, visible ? 120 : 600);
}

/* ---------- Zoom & pan of the enlarged camera ---------- */
const Z = { k: 1, x: 0, y: 0, drag: null };
function applyZoom() {
  const b = $('zoomBox');
  Z.x = Math.min(0, Math.max(b.offsetWidth * (1 - Z.k), Z.x));
  Z.y = Math.min(0, Math.max(b.offsetHeight * (1 - Z.k), Z.y));
  b.style.transform = Z.k === 1 ? '' : `translate(${Z.x}px, ${Z.y}px) scale(${Z.k})`;
  $('zoomLabel').textContent = `%${Math.round(Z.k * 100)}`;
  $('liveStage').classList.toggle('zoomed', Z.k > 1);
}
function resetZoom() { Z.k = 1; Z.x = 0; Z.y = 0; applyZoom(); }
function zoomAt(k, clientX, clientY) {
  const r = $('zoomBox').getBoundingClientRect();
  const px = (clientX - r.left) / r.width, py = (clientY - r.top) / r.height;
  const next = Math.min(6, Math.max(1, k));
  Z.x -= px * $('zoomBox').offsetWidth * (next - Z.k);
  Z.y -= py * $('zoomBox').offsetHeight * (next - Z.k);
  Z.k = next;
  applyZoom();
}
function zoomCenter(f) {
  const r = $('liveStage').getBoundingClientRect();
  zoomAt(Z.k * f, r.left + r.width / 2, r.top + r.height / 2);
}
function fitStage() {
  const i = $('liveImg');
  if (i.naturalWidth && i.naturalHeight) $('liveStage').style.setProperty('--ar', (i.naturalWidth / i.naturalHeight).toFixed(5));
}
$('liveImg').addEventListener('load', fitStage);
$('liveStage').addEventListener('wheel', e => { e.preventDefault(); zoomAt(Z.k * (e.deltaY < 0 ? 1.2 : 1 / 1.2), e.clientX, e.clientY); }, { passive: false });
$('liveStage').addEventListener('pointerdown', e => {
  if (S.drawKind || Z.k <= 1) return;
  Z.drag = [e.clientX - Z.x, e.clientY - Z.y];
  $('liveStage').setPointerCapture(e.pointerId);
  $('liveStage').classList.add('panning');
});
$('liveStage').addEventListener('pointermove', e => { if (Z.drag) { Z.x = e.clientX - Z.drag[0]; Z.y = e.clientY - Z.drag[1]; applyZoom(); } });
['pointerup', 'pointercancel'].forEach(n => $('liveStage').addEventListener(n, () => { Z.drag = null; $('liveStage').classList.remove('panning'); }));
$('btnZoomIn').onclick = () => zoomCenter(1.4);
$('btnZoomOut').onclick = () => zoomCenter(1 / 1.4);
$('btnZoomReset').onclick = resetZoom;
// The page itself goes full screen, not the picture alone: alert messages would stay hidden behind the picture.
$('btnFullscreen').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
document.addEventListener('fullscreenchange', () => {
  document.documentElement.classList.toggle('stage-full', document.fullscreenElement === document.documentElement);
  resetZoom();
});
window.addEventListener('resize', applyZoom);
$('gridCols').onchange = () => { localStorage.setItem('ghost_grid_cols', $('gridCols').value); buildGrid(); };
showLiveView();
refreshGrid();

const ZONE_NAMES = { shelf: 'Raf', cashier: 'Kasa', exit: 'Çıkış', exclude: 'İzlenmeyecek alan', aisle: 'Koridor', restricted: 'Yasak alan', loitering: 'Bekleme alanı', privacy: 'Gizlilik maskesi' };
function postJson(url, body) { return api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); }
function liveCam() { return S.activeCam || (S.cameras.length === 1 ? S.cameras[0].name : ''); }

async function renderLiveSettings() {
  const cam = liveCam();
  $('mirrorRow').style.display = cam ? 'flex' : 'none';
  setToggle($('btnMirror'), Boolean(S.cameras.find(c => c.name === cam)?.mirror));
  if ($('liveSettings').style.display === 'none') return;
  if (!cam) { $('zoneList').innerHTML = '<div class="card-sub">Bölge çizmek veya silmek için önce bir kameraya tıklayın.</div>'; return; }
  const [sh, zn] = await Promise.all([api('/shelf'), api('/zones')]);
  if (cam !== liveCam()) return;
  const zones = zn.data?.cameras?.[cam] || {};
  const kinds = [];
  if ((sh.data?.cameras?.[cam] || []).length) kinds.push('shelf');
  Object.keys(zones).forEach(k => { if ((zones[k] || []).length) kinds.push(k); });
  $('zoneList').innerHTML = kinds.length
    ? kinds.map(k => `<div class="set-row"><span>${esc(ZONE_NAMES[k] || k)} çizimi</span><button class="btn btn-ghost btn-sm" data-del="${esc(k)}">Sil</button></div>`).join('')
      + (kinds.length > 1 ? '<div class="set-row"><span></span><button class="btn btn-ghost btn-sm" data-del="*">Tüm çizimleri sil</button></div>' : '')
    : '<div class="card-sub">Bu kamerada çizim yok; görüntünün tamamı izleniyor.</div>';
  $('zoneList').querySelectorAll('[data-del]').forEach(b => {
    b.onclick = async () => {
      const del = b.dataset.del === '*' ? kinds : [b.dataset.del];
      if (del.includes('privacy') && !confirm('Gizlilik maskesi silinince o alan görüntüde açık görünür. Silinsin mi?')) return;
      let ok = true;
      for (const k of del) ok = (await clearZone(cam, k)) && ok;
      toast(ok ? 'Çizim silindi.' : 'Çizim silinemedi. Sayfayı yenileyip tekrar deneyin.');
      renderLiveSettings();
    };
  });
}

async function clearZone(cam, kind) {
  const r = kind === 'shelf' ? await postJson('/shelf/clear', { camera_name: cam }) : await postJson('/zones', { camera_name: cam, kind, polygons: [] });
  return Boolean(r.ok && r.data?.ok);
}

$('btnLiveSettings').onclick = () => {
  const open = $('liveSettings').style.display === 'none';
  $('liveSettings').style.display = open ? 'block' : 'none';
  $('btnLiveSettings').setAttribute('aria-expanded', open ? 'true' : 'false');
  renderLiveSettings();
  if (open) $('liveSettings').scrollIntoView({ block: 'nearest' });
};

async function toggleLiveMirror() {
  const cam = S.cameras.find(c => c.name === liveCam());
  if (!cam) return;
  const r = await postJson('/cameras/mirror', { camera_name: cam.name, mirror: !cam.mirror });
  if (!r.ok || !r.data?.ok) { toast('Ayna ayarı kaydedilemedi.'); return; }
  cam.mirror = r.data.mirror;
  toast(cam.mirror ? 'Görüntü yatay çevrildi (kaydedildi).' : 'Görüntü normal yöne alındı (kaydedildi).');
  renderLiveSettings();
}
$('btnMirror').onclick = toggleLiveMirror;
if ($('btnStageMirror')) $('btnStageMirror').onclick = toggleLiveMirror;

const DRAW_HINT = { shelf: ' Rafların tamamını kaplayın.', privacy: ' Bu alan her yerde siyah görünür: canlı görüntüde, kayıtlarda, gönderilen resimlerde. Orada kimse izlenmez.' };
function startDraw(kind) {
  if (!liveCam()) { toast('Önce bölge çizeceğiniz kameraya tıklayın.'); return; }
  fitStage();
  resetZoom();
  S.drawKind = kind;
  S.drawPts = [];
  const cv = $('roiCanvas');
  cv.style.display = 'block';
  cv.width = $('zoomBox').offsetWidth;
  cv.height = $('zoomBox').offsetHeight;
  $('drawBar').style.display = 'flex';
  $('liveStage').scrollIntoView({ block: 'nearest' });
  $('roiHint').textContent = `${ZONE_NAMES[kind]}: köşelere tıklayın (en az 3 nokta).${DRAW_HINT[kind] || ''}`;
  redrawRoi();
}

function stopDraw() {
  S.drawKind = null;
  S.drawPts = [];
  $('roiCanvas').style.display = 'none';
  $('drawBar').style.display = 'none';
}

function redrawRoi() {
  const cv = $('roiCanvas');
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.drawPts.length) return;
  const color = S.drawKind === 'shelf' ? '#38bdf8' : (S.drawKind === 'cashier' ? '#22c55e' : '#ef4444');
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.fillStyle = color + '33';
  ctx.beginPath();
  S.drawPts.forEach(([nx, ny], i) => {
    const x = nx * cv.width, y = ny * cv.height;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  if (S.drawPts.length >= 3) { ctx.closePath(); ctx.fill(); }
  ctx.stroke();
  S.drawPts.forEach(([nx, ny]) => {
    ctx.beginPath(); ctx.arc(nx * cv.width, ny * cv.height, 5, 0, Math.PI * 2);
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.stroke();
  });
}

$('roiCanvas').onclick = e => {
  const cv = $('roiCanvas');
  const r = cv.getBoundingClientRect();
  S.drawPts.push([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
  redrawRoi();
};
$('btnStartDraw').onclick = () => startDraw($('drawKindSel').value);
$('btnUndoRoi').onclick = () => { S.drawPts.pop(); redrawRoi(); };
$('btnCancelRoi').onclick = stopDraw;

$('btnSaveRoi').onclick = async () => {
  if (S.drawPts.length < 3) { toast('En az 3 köşe noktası işaretleyin.'); return; }
  const cam = liveCam();
  const r = S.drawKind === 'shelf'
    ? await postJson('/shelf', { camera_name: cam, points: S.drawPts, append: true })
    : await postJson('/zones', { camera_name: cam, kind: S.drawKind, polygons: [S.drawPts], append: true });
  if (!r.ok || !r.data?.ok) { toast('Bölge kaydedilemedi.'); return; }
  toast(`${ZONE_NAMES[S.drawKind]} bölgesi kaydedildi.`);
  stopDraw();
  renderLiveSettings();
};

$('btnQuickTest').onclick = async () => {
  const r = await api('/test-alert', { method: 'POST' });
  toast(r.ok ? 'Örnek uyarı oluşturuldu; Telegram bağlıysa oraya da gider.' : 'Örnek uyarı oluşturulamadı.');
};

/* ==================== ALERTS & INCIDENT INSPECTOR ==================== */
function renderLiveAlerts() {
  const box = $('liveAlertsList');
  const pend = S.alerts.filter(a => a.status === 'pending' && a.level !== 'suspect').length;
  $('nbPending').style.display = pend > 0 ? 'inline-block' : 'none';
  document.body.classList.toggle('has-alert', pend > 0);
  $('nbPending').textContent = pend;

  if (!S.alerts.length) {
    const watching = { true: 'İzleme sürüyor.', false: 'Kameralar şu an izlenmiyor.' }[S.running] || '';  // not known for a moment
    box.innerHTML = `<div class="card-sub">Uyarı yok. ${watching}</div>`;
    return;
  }
  box.innerHTML = S.alerts.slice(0, 6).map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}${a.level === 'suspect' ? ' suspect' : ''}" onclick="openIncident('${esc(a.id)}')">
      <div class="alert-line"><b>${esc(alertTitle(a))}</b><span>${esc(String(a.timestamp || '').split(' ').pop().slice(0, 5))}</span></div>
      <div class="card-sub">${esc(a.camera_name || 'Kamera')}${clipChecked(a) ? CLIP_AGREES : ''}${a.status && a.status !== 'pending' ? ` • ${statusText(a)}` : ''}</div>
      ${!a.status || a.status === 'pending' ? `
      <div class="alert-actions">
        <button class="btn btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','confirmed')">Doğru</button>
        <button class="btn btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','false_alarm','')">Yanlış</button>
        <button class="btn btn-sm" title="Üniformasının rengini personel olarak kaydet" onclick="event.stopPropagation();enrollStaffFromAlert('${esc(a.id)}')">👔 Personel</button>
      </div>` : ''}
    </div>
  `).join('');
}

const statusText = a => (a.keep_evidence || a.status === 'keep_evidence' ? 'Saklanıyor' : { caught: 'Doğrulandı', confirmed: 'Doğrulandı', false_alarm: 'Yanlış alarm' }[a.status] || 'Bekliyor');

// What the program has seen, never what somebody has done: that is for people to decide.
function alertTitle(a) {
  const type = a.event_type || 'theft';
  if (type === 'fall' || /bay[ıi]lma/i.test(a.reason || '')) return 'Düşme / bayılma';
  if (type === 'camera_tamper' || /^KAMERA SABOTAJ/.test(a.reason || '')) return 'Kamera sabotajı';
  if (type !== 'theft') return a.reason || 'Uyarı';
  return a.level === 'suspect' ? 'Şüpheli hareket' : 'Ürün gizleme şüphesi';
}

// `CONFIRMED_NOTE` in detector.py: the AI on this computer has watched the clip and agrees.
const clipChecked = a => /klibi izledi ve do[gğ]rulad[iı]/.test(a.reason || '');
const CLIP_AGREES = ' • Klibi izleyen yapay zekâ da aynı görüşte';

function levelPill(a) {
  return `<span class="pill ${a.level === 'suspect' ? 'pill-amber' : 'pill-red'}">${esc(alertTitle(a))}</span>`;
}

function openIncident(alertId) {
  S.selectedAlertId = alertId;
  switchSection('incidents');
  renderInspector(alertId);
}

async function loadIncidents() {
  const [alRes, csRes, keptRes] = await Promise.all([
    api('/alerts'), api('/api/cases'), $('incStatusFilter').value === 'caught' ? api('/alerts?kept=1') : {},
  ]);
  if (alRes.ok) S.alerts = alRes.data.alerts || [];
  if (keptRes.ok) S.kept = keptRes.data.alerts || [];
  if (csRes.ok) {
    S.cases = csRes.data.cases || [];
    if (csRes.data.false_alarm_reasons) S.faReasons = csRes.data.false_alarm_reasons;
  }
  renderIncidentsFiltered();
}

function renderIncidentsFiltered() {
  const box = $('incidentsList');
  const q = ($('incSearch')?.value || '').trim().toLowerCase();
  const st = $('incStatusFilter')?.value || 'all';
  const all = st === 'caught' ? S.kept : S.alerts;
  const filtered = all.filter(a => {
    if (st !== 'all' && st !== 'caught' && (a.status || 'pending') !== st) return false;
    if (q) {
      const hay = `${a.camera_name || ''} ${a.reason || ''} ${a.id || ''} ${a.timestamp || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  if (!filtered.length) {
    box.innerHTML = `<div style="color:var(--muted);padding:12px">${all.length ? 'Filtreye uygun olay yok.' : 'Kayıtlı olay yok.'}</div>`;
    return;
  }
  box.innerHTML = filtered.map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}${a.level === 'suspect' ? ' suspect' : ''}${S.selectedAlertId === a.id ? ' selected' : ''}" data-id="${esc(a.id)}" onclick="renderInspector('${esc(a.id)}')">
      <div class="alert-line"><b>${esc(alertTitle(a))}</b><span>${esc(a.timestamp)}</span></div>
      <div class="card-sub">${esc(a.camera_name)} • ${statusText(a)}${a.claimed_by ? ` • ${esc(a.claimed_by)} ilgileniyor` : ''}</div>
    </div>
  `).join('');
  if (S.selectedAlertId && filtered.some(x => x.id === S.selectedAlertId)) renderInspector(S.selectedAlertId);
  else if (filtered[0]) renderInspector(filtered[0].id);
}

function renderInspector(alertId) {
  S.selectedAlertId = alertId;
  document.querySelectorAll('#incidentsList .alert-item').forEach(el => el.classList.toggle('selected', el.dataset.id === alertId));
  const a = S.alerts.find(x => x.id === alertId) || S.kept.find(x => x.id === alertId);
  if (!a) return;
  // The player is rebuilt only for another clip: a refresh of the list must not stop a playing video.
  const key = `${a.id}|${a.video_status === 'recording' ? 'recording' : 'done'}`;
  if (S.inspectorKey !== key || !$('insVideo')) {
    S.inspectorKey = key;
    $('inspectorBody').innerHTML = '<div class="video-stage" id="insVideo"></div><div id="insMeta"></div>';
    renderEventVideo(a);
  }
  const tl = Array.isArray(a.signal_timeline) && a.signal_timeline.length ? a.signal_timeline : [
    { signal: 'Uyarı kararı', score: a.confidence || 0, detail: a.reason || '' }
  ];
  const id = esc(a.id), url = encodeURIComponent(a.id);
  const zip = a.case_id ? `/api/cases/${encodeURIComponent(a.case_id)}/export.zip` : `/alerts/${url}/export.zip`;
  $('insMeta').innerHTML = `
    <div class="ins-head">
      <div>
        <h2 class="card-title">${esc(alertTitle(a))}</h2>
        <div class="card-sub">${esc(a.camera_name)} • ${esc(a.timestamp)} • Programın puanı %${esc(a.confidence)} • ${statusText(a)}${clipChecked(a) ? CLIP_AGREES : ''}</div>
      </div>
      <div class="alert-actions">
        <button class="btn btn-success btn-sm" onclick="sendFeedback('${id}','confirmed')">Doğru</button>
        <button class="btn btn-danger btn-sm" onclick="sendFeedback('${id}','false_alarm',document.getElementById('insFaReason').value)">Yanlış</button>
        <button class="btn btn-sm" title="Üniformasının rengini personel olarak kaydet; yüz tanıma kullanılmaz" onclick="enrollStaffFromAlert('${id}')">👔 Bu Kişi Personel</button>
      </div>
    </div>
    <details class="ins-more">
      <summary>Ayrıntılar ve tutanak</summary>
      ${tl.map(s => `
        <div class="timeline-step">
          <div style="flex:1">
            <div class="alert-line"><b>${esc(s.signal)}</b><span>%${esc(s.score)}</span></div>
            <div class="card-sub">${esc(s.detail)}</div>
            <div class="timeline-bar"><div style="width:${Math.min(100, Math.max(4, Number(s.score) || 0))}%"></div></div>
          </div>
        </div>`).join('')}
      <div class="field" style="margin-top:12px">
        <label for="insFaReason">Yanlış alarm nedeni</label>
        <select id="insFaReason">${S.faReasons.map(r => `<option value="${esc(r)}">${esc(r)}</option>`).join('')}</select>
      </div>
      <div class="alert-actions">
        <button class="btn btn-sm" onclick="claimAlert('${id}')">Ben ilgileniyorum</button>
        <button class="btn btn-sm" onclick="sendFeedback('${id}','keep_evidence')">Kanıtı sakla</button>
        <a class="btn btn-sm" href="${zip}">Olay dosyası (ZIP)</a>
        ${a.case_id ? `<a class="btn btn-sm" target="_blank" rel="noopener" href="/api/cases/${encodeURIComponent(a.case_id)}/report">Tutanak (PDF)</a>` : ''}
        ${!S.session || S.session.role === 'admin' ? `<button class="btn btn-danger btn-sm" onclick="deleteAlert('${id}')">Kaydı sil</button>` : ''}
      </div>
    </details>
  `;
}

const NO_VIDEO = {
  expired: 'Saklama süresi doldu. Bu olayın resimleri ve videosu silindi.',
  failed: 'Bu olayın videosu kaydedilemedi.',
};

function renderEventVideo(a) {
  const box = $('insVideo'), url = encodeURIComponent(a.id);
  if (a.video_status === 'expired') { box.innerHTML = `<div class="video-note">${NO_VIDEO.expired}</div>`; return; }
  if (a.video_status === 'recording') {
    box.innerHTML = `<img src="/media/alert/${url}/body.jpg" alt="Olay anı"><div class="video-note">Video hazırlanıyor…</div>`;
    clearTimeout(S.videoTimer);
    S.videoTimer = setTimeout(() => { if (S.selectedAlertId === a.id && $('sec-incidents').classList.contains('active')) loadIncidents(); }, 3000);
    return;
  }
  if (a.video_status === 'failed') { box.innerHTML = `<img src="/media/alert/${url}/body.jpg" alt="Olay anı"><div class="video-note">${NO_VIDEO.failed}</div>`; return; }
  box.innerHTML = `<video controls playsinline preload="metadata" src="/clips/${url}.mp4" poster="/media/alert/${url}/body.jpg"></video>`;
  box.querySelector('video').onerror = () => {
    box.innerHTML = `<img src="/media/alert/${url}/body.jpg" alt="Olay anı"><div class="video-note">Bu olayın videosu yok veya silinmiş.</div>`;
  };
}

async function claimAlert(id) {
  const r = await api(`/alerts/${encodeURIComponent(id)}/claim`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  if (r.ok) { toast('Vaka üstlenildi — tüm cihazlara senkronize edildi.'); loadIncidents(); }
}

async function sendFeedback(id, verdict, reason = '') {
  const r = await api(`/alerts/${encodeURIComponent(id)}/feedback`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ verdict, reason }),
  });
  if (r.ok) {
    toast(r.data?.learned?.text || 'Karar kaydedildi.');
    loadIncidents();
  }
}

/* For good: pictures, video, copies and the row, here and at the server. */
async function deleteAlert(id) {
  if (!confirm("Bu olayın kaydı, resimleri ve videosu silinsin mi? Geri getirilemez. Telegram'a gitmiş mesajı ayrıca Telegram'dan silmeniz gerekir.")) return;
  const film = $('insVideo')?.querySelector('video');
  if (film) { film.removeAttribute('src'); film.load(); }  // a video that is open cannot be deleted
  S.inspectorKey = '';
  const r = await api(`/alerts/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (!r.ok) { toast(r.data?.error || 'Kayıt silinemedi.'); renderInspector(id); return; }
  forgetAlert(id);
  toast({
    deleted: 'Kayıt silindi, sunucudaki kopyası da silindi.',
    unreachable: 'Kayıt silindi. Sunucuya ulaşılamadı; orada kopyası varsa en geç 30 gün içinde kendiliğinden silinir.',
  }[r.data.server_copy] || 'Kayıt silindi.');
}

function forgetAlert(id) {
  S.alerts = S.alerts.filter(a => a.id !== id);
  S.kept = S.kept.filter(a => a.id !== id);
  if (S.selectedAlertId === id) {
    S.selectedAlertId = S.inspectorKey = '';
    $('inspectorBody').textContent = 'Listeden bir olay seçin.';
  }
  renderLiveAlerts();
  renderIncidentsFiltered();
}

async function enrollStaffFromAlert(id) {
  const r = await api(`/api/pilot/staff-uniforms/enroll-alert/${encodeURIComponent(id)}`, { method: 'POST' });
  if (r.ok && r.data?.ok) {
    toast('Üniformanın rengi kaydedildi; bu renkte giyinen personel için artık uyarı gelmez.');
    loadIncidents();
  } else {
    toast(r.data?.error || 'Personel kaydı yapılamadı (olay görseli bulunamadı).');
  }
}

$('btnRefreshIncidents').onclick = $('incStatusFilter').onchange = loadIncidents;

/* ==================== HEALTH & STEP-BY-STEP DIAGNOSTICS ==================== */
async function loadHealth() {
  const r = await api('/api/health/detailed');
  if (!r.ok) return;
  const h = r.data;
  const warnCount = (h.warnings || []).length;
  $('nbHealth').style.display = warnCount > 0 ? 'inline-block' : 'none';
  $('nbHealth').textContent = warnCount;

  $('healthKpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">Genel Durum</div><div class="kpi-val" style="color:${h.overall_status === 'ok' ? 'var(--green)' : (h.overall_status === 'warn' ? 'var(--amber)' : 'var(--red)')}">${h.overall_status === 'ok' ? 'Sağlıklı' : (h.overall_status === 'warn' ? 'Uyarı Var' : 'Sorun Var')}</div><div class="kpi-hint">Sürüm v${esc(h.version)} • Çalışma: ${Math.floor((h.uptime_sec || 0) / 60)} dk</div></div>
    <div class="kpi"><div class="kpi-label">Kameralar</div><div class="kpi-val">${h.cameras_online}/${h.cameras_total}</div><div class="kpi-hint">Canlı akış bağlı</div></div>
    <div class="kpi"><div class="kpi-label">Yapay Zeka Hızı</div><div class="kpi-val">${h.model.preview_fps} FPS</div><div class="kpi-hint">Saniyede ${h.model.analyze_fps} bakış • ${h.model.latency_ms} ms • ${h.model.graphics_chip ? 'ekran kartında' : 'işlemcide'}</div></div>
    <div class="kpi"><div class="kpi-label">Boş Disk Alanı</div><div class="kpi-val" style="color:${h.disk.ok ? 'var(--green)' : 'var(--red)'}">${h.disk.free_gb} GB</div><div class="kpi-hint">Kullanım %${h.disk.used_pct} / ${h.disk.total_gb} GB</div></div>
  `;

  $('healthWarnings').innerHTML = (h.warnings || []).map(w => `
    <div class="banner ${w.severity === 'error' ? 'banner-error' : 'banner-warn'}">
      <div>
        <div><b>${esc(w.title)}</b> — ${esc(w.cause)}</div>
        <div style="font-size:0.84rem;opacity:0.9;margin-top:3px">Çözüm: ${esc(w.remedy)}</div>
      </div>
    </div>
  `).join('');

  $('healthCamRows').innerHTML = (h.cameras || []).map(c => `
    <tr>
      <td><b>${esc(c.name)}</b><div style="font-size:0.78rem;color:var(--muted)">${esc(c.source)}</div></td>
      <td><span class="pill ${c.connected ? 'pill-green' : 'pill-red'}">${c.connected ? 'Bağlı' : 'Gelmiyor'}</span></td>
      <td>${c.last_frame_age_sec != null ? `${c.last_frame_age_sec} sn önce` : '—'}</td>
      <td>${c.measured_fps || 0} FPS</td>
      <td>${c.reconnect_count || 0}</td>
      <td>${c.downtime_sec || 0} sn</td>
      <td><button class="btn btn-sm" onclick="retryCam('${esc(c.name)}')">Tekrar Bağlan</button></td>
    </tr>
  `).join('') || '<tr><td colspan="7" style="color:var(--muted)">Kamera bulunamadı.</td></tr>';
}

async function retryCam(name) {
  await api('/cameras/retry', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: name }) });
  toast(`${name} yeniden bağlanıyor…`);
  setTimeout(loadHealth, 1200);
}

async function runDiagnostics() {
  const r = await api('/api/diagnostics');
  if (!r.ok) return;
  $('diagSteps').innerHTML = (r.data.steps || []).map(s => `
    <div class="timeline-step">
      <span class="pill ${s.status === 'pass' ? 'pill-green' : (s.status === 'warn' ? 'pill-amber' : 'pill-red')}">${s.step}. ${s.status === 'pass' ? 'TAMAM' : (s.status === 'warn' ? 'UYARI' : 'SORUN')}</span>
      <div style="flex:1">
        <b>${esc(s.title)}</b>
        <div style="font-size:0.86rem;color:var(--text-soft)">${esc(s.detail)}</div>
        <div style="font-size:0.82rem;color:var(--cyan);margin-top:2px">Öneri: ${esc(s.fix)}</div>
      </div>
    </div>
  `).join('');
}

$('btnRefreshHealth').onclick = loadHealth;
$('btnRunDiag').onclick = runDiagnostics;

/* ==================== CAMERA TRIAL ==================== */
/* Somebody hides ten products in front of a camera; after each one the program is asked whether it has told the staff. */
const TRIAL_GAP_SEC = 10; // an alert so soon after the last one is still about the same product
const trial = { camera: '', tries: 0, wait: 0, starts: [], noticed: [], looking: false };

async function loadTrials() {
  const r = await api('/api/camera-trial');
  if (!r.ok) return;
  const cams = S.cameras;
  $('trialRows').innerHTML = cams.map((c, i) => {
    const last = r.data.results[c.name];
    const said = last ? `${last.day}: ${r.data.tries} denemenin ${last.caught} tanesi görüldü${last.enough ? '.' : ', yetersiz.'}` : 'Henüz denenmedi.';
    return `
      <div class="set-row">
        <span><b>${esc(c.name)}</b> <span class="card-sub">${esc(said)}</span></span>
        <button class="btn btn-sm" data-trial="${i}"${c.connected ? '' : ' disabled'}>${last ? 'Yeniden dene' : 'Denemeyi başlat'}</button>
      </div>`;
  }).join('') || '<div class="card-sub">Önce bir kamera ekleyin.</div>';
  $('trialRows').querySelectorAll('[data-trial]').forEach(b => { b.onclick = () => startTrial(cams[Number(b.dataset.trial)].name); });
}

async function startTrial(camera) {
  const r = await api('/api/camera-trial');
  if (!r.ok) { toast('Program yanıt vermiyor.'); return; }
  Object.assign(trial, { camera, tries: r.data.tries, wait: r.data.wait, starts: [r.data.now], noticed: [], looking: false });
  $('trialImg').src = `/video_feed?camera=${encodeURIComponent(camera)}&_t=${Date.now()}`;
  $('trialResult').style.display = 'none';
  $('trialRows').style.display = 'none';
  $('trialRun').style.display = 'block';
  showTrial();
}

/* The level of the alert about each product. One that comes late still counts for the product it is about. */
function trialLevels() {
  return trial.starts.map((start, i) => {
    const end = trial.starts[i + 1] ?? Infinity;
    const levels = trial.noticed.filter(([at]) => at >= start && at < end).map(([, level]) => level);
    return levels.includes('alarm') ? 'alarm' : levels[0] || '';
  });
}

function showTrial() {
  const now = trial.starts.length;
  const levels = trialLevels();
  const pill = { alarm: ['pill-green', 'alarm'], suspect: ['pill-amber', 'not'], '': ['pill-red', 'kaçtı'] };
  $('trialDots').innerHTML = Array.from({ length: trial.tries }, (_, i) => (i < now - 1
    ? `<span class="pill ${pill[levels[i]][0]}">${i + 1} ${pill[levels[i]][1]}</span>`
    : `<span class="pill">${i + 1}</span>`)).join('');
  $('trialText').textContent = trial.looking
    ? `${now}. deneme: program bakıyor, en çok ${trial.wait} saniye sürer.`
    : `${now}. deneme: ${now > 1 ? 'cebinizi kameranın görmediği bir yerde boşaltın. Sonra ' : ''}raftan bir ürün alıp cebinize ya da çantanıza koyun, görüntüden çıkın ve düğmeye basın.`;
  $('btnTrialHidden').disabled = trial.looking;
}

async function askTrial(camera, starts) {
  const r = await api(`/api/camera-trial/noticed?camera=${encodeURIComponent(camera)}&since=${starts[0]}`);
  if (r.ok) trial.noticed = r.data.noticed;
  return r.ok ? r.data.now : 0;
}

async function checkTrial() {
  const { camera, starts } = trial;
  const ended = () => !trial.camera || trial.starts !== starts;
  trial.looking = true;
  showTrial();
  let now = 0;
  for (const end = Date.now() + trial.wait * 1000; Date.now() < end;) {
    now = await askTrial(camera, starts) || now;
    if (ended()) return;
    if (trialLevels().at(-1)) break;
    await new Promise(done => { setTimeout(done, 1000); });
    if (ended()) return;
  }
  trial.looking = false;
  if (!now) toast('Program yanıt vermiyor, bu deneme sayılmadı.');
  else if (starts.length === trial.tries) { finishTrial(); return; }
  else starts.push(now + (trialLevels().at(-1) ? TRIAL_GAP_SEC : 0));
  showTrial();
}

function closeTrial() {
  trial.camera = '';
  $('trialImg').removeAttribute('src');
  $('trialRun').style.display = 'none';
  $('trialRows').style.display = 'block';
}

async function finishTrial() {
  const { camera, tries } = trial;
  const caught = trialLevels().filter(Boolean).length;
  closeTrial();
  const r = await postJson('/api/camera-trial', { camera_name: camera, caught });
  $('trialResult').className = `banner ${r.data?.enough ? 'banner-ok' : 'banner-warn'}`;
  $('trialResult').style.display = 'block';
  $('trialResult').textContent = !r.ok ? 'Sonuç kaydedilemedi.' : `${camera}: ${tries} denemenin ${caught} tanesi görüldü. ` + (r.data.enough
    ? 'Bu kamera iyi görüyor.'
    : 'Bu kamera az görüyor. Elleri, cepleri ve rafın önünü daha yakından gören bir yere alın, ışığı kontrol edin ve yeniden deneyin.');
  loadTrials();
}

$('btnTrialHidden').onclick = checkTrial;
$('btnTrialEnd').onclick = closeTrial;

/* ==================== REPORTS & REVIEWABLE CALIBRATION ==================== */
async function loadPerformanceReport() {
  const r = await api('/api/reports/performance');
  if (!r.ok) return;
  const st = r.data.store || {};
  $('perfStoreKpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">Toplam uyarı</div><div class="kpi-val">${st.total_alerts || 0}</div><div class="kpi-hint">Tüm kameralar</div></div>
    <div class="kpi"><div class="kpi-label">Onaylanan olay</div><div class="kpi-val">${st.confirmed || 0}</div><div class="kpi-hint">Personel doğruladı</div></div>
    <div class="kpi"><div class="kpi-label">Bildirilen kaçırılan olay</div><div class="kpi-val">${st.missed_events || 0}</div><div class="kpi-hint">Personel bildirimi</div></div>
    <div class="kpi"><div class="kpi-label">Ort. tespit gecikmesi</div><div class="kpi-val">${st.avg_alert_latency_ms || 0} ms</div><div class="kpi-hint">Toplam kesinti: ${st.total_downtime_sec || 0} sn</div></div>
  `;
  $('perfCamRows').innerHTML = (r.data.cameras || []).map(c => `
    <tr>
      <td><b>${esc(c.camera_name)}</b></td>
      <td>${c.total_alerts}</td>
      <td style="color:var(--green)">${c.confirmed}</td>
      <td style="color:var(--red)">${c.missed_events}</td>
      <td>${c.downtime_sec} sn (${c.reconnect_count} kopma)</td>
      <td>${c.avg_alert_latency_ms} ms</td>
    </tr>
  `).join('') || '<tr><td colspan="6" style="color:var(--muted)">Henüz rapor verisi yok.</td></tr>';
}

$('btnLogMissed').onclick = async () => {
  const cam = $('missCam').value.trim() || (S.cameras[0]?.name || 'Kamera 1');
  const note = $('missNote').value.trim();
  const r = await api('/api/missed-events', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ camera_name: cam, note }),
  });
  if (r.ok) { $('missNote').value = ''; toast('Kaçırılan olay rapora eklendi.'); loadPerformanceReport(); }
};
$('btnRefreshReports').onclick = () => { loadPerformanceReport(); loadCalibrationProposal(); };

async function loadCalibrationProposal() {
  const r = await api('/api/calibration/proposal');
  if (!r.ok) return;
  const p = r.data;
  $('calibProposalBox').innerHTML = `
    <div class="banner ${p.has_change ? 'banner-warn' : 'banner-ok'}">
      <div>
        <b>${esc(p.explanation || '')}</b>
        <div style="font-size:0.84rem;margin-top:4px">
          Örnek Sayısı: ${p.sample_count || 0} (Onaylı: ${p.confirmed_count || 0}, Yanlış: ${p.false_alarm_count || 0}) •
          Mevcut Genel Eşik Farkı: <code>${p.current_global_offset}</code> Önerilen: <code>${p.proposed_global_offset}</code>
        </div>
      </div>
    </div>
  `;
  $('calibHistoryRows').innerHTML = (p.history || []).map(h => `
    <tr>
      <td><code>${esc(h.revision_id)}</code></td>
      <td>${esc(h.utc)}</td>
      <td>${esc(h.actor)}</td>
      <td><span class="pill ${h.action === 'apply' ? 'pill-cyan' : 'pill-amber'}">${esc(h.action)}</span></td>
      <td>${esc(h.reason)}</td>
      <td><button class="btn btn-ghost btn-sm" onclick="rollbackCalib('${esc(h.revision_id)}')">Geri Al</button></td>
    </tr>
  `).join('') || '<tr><td colspan="6" style="color:var(--muted)">Henüz kalibrasyon revizyonu uygulanmadı.</td></tr>';
}

$('btnApplyCalib').onclick = async () => {
  const r = await api('/api/calibration/apply', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ reason: 'Panelden incelenip uygulandı' }) });
  if (r.ok) { toast('Kalibrasyon önerisi uygulandı (istendiğinde geri alınabilir).'); loadCalibrationProposal(); }
};

async function rollbackCalib(revId) {
  const r = await api('/api/calibration/rollback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision_id: revId || null }) });
  if (r.ok) { toast('Kalibrasyon önceki değerine geri alındı.'); loadCalibrationProposal(); }
  else toast(r.data?.error || 'Geri alma başarısız.');
}
$('btnRollbackCalib').onclick = () => rollbackCalib(null);

/* ==================== SETTINGS ==================== */
/* Every control with data-cfg="<setting>" shows that setting and saves it the moment it changes. */
function showConfig(cfg) {
  S.cfg = cfg;
  document.querySelectorAll('[data-cfg]').forEach(el => {
    const value = cfg[el.dataset.cfg];
    if (el.tagName === 'BUTTON') setToggle(el, Boolean(value));
    else el.value = value ?? '';
  });
  $('rowHours').style.display = cfg.after_hours_alert_enabled ? 'flex' : 'none';
  $('storeNamePill').textContent = cfg.store_name || 'Mağaza 1';
  if (!$('tgPanelChatId').value) $('tgPanelChatId').value = cfg.telegram_chat_id || '';
  // Shops that had the second check before the question existed: it goes on as it was until the owner has answered.
  $('privacyBanner').style.display = cfg.setup_completed && !cfg.vlm_consent ? 'block' : 'none';
}

async function saveSetting(key, value) {
  const r = await postJson('/config', { [key]: value });
  const saved = Boolean(r.ok && r.data?.config);
  showConfig(saved ? r.data.config : S.cfg);
  toast(saved ? 'Kaydedildi.' : (r.data?.error || 'Kaydedilemedi.'));
  return saved;
}

/* Settings that have to be asked about first, or that need more than being saved. */
const BEFORE_CHANGE = {
  kvkk_blur_faces: async on => {
    if (on || confirm("Yeni kayıtlarda ve Telegram'a giden videolarda herkesin yüzü görünür. KVKK açısından önerilmez. Yine de kapatılsın mı?")) await saveSetting('kvkk_blur_faces', on);
  },
  active_learning_enabled: async on => {
    if (on) {
      if (!confirm('İşaretlediğiniz olayların kopyaları, saklama süresi dolduktan sonra da 90 gün saklanır. Bunu aydınlatma metninizde yazmanız gerekir. Açılsın mı?')) return;
      await saveSetting('active_learning_enabled', true);
    } else {
      await saveSetting('active_learning_enabled', false);
      if (S.trainingClips) await deleteTrainingCopies();
    }
    loadPrivacy();
  },
  panel_login: async on => {
    if (on && !confirm('Panel bundan sonra bu bilgisayarda da şifreyle açılır. Kasa ekranı da personel şifresini ister. Açılsın mı?')) return;
    if (await saveSetting('panel_login', on)) location.reload();
  },
};

document.querySelectorAll('[data-cfg]').forEach(el => {
  const key = el.dataset.cfg;
  if (el.tagName === 'BUTTON') el.onclick = () => (BEFORE_CHANGE[key] ? BEFORE_CHANGE[key](!S.cfg[key]) : saveSetting(key, !S.cfg[key]));
  else el.onchange = () => saveSetting(key, el.value.trim());
});

async function loadSettings() {
  loadTelegram();
  loadDefenderOffer();
  renderCameraRows();
  loadPrivacy();
  const r = await api('/config');
  if (r.ok) showConfig(r.data);
}

/* ---------- Privacy (KVKK) ---------- */
async function loadPrivacy() {
  const r = await api('/api/privacy');
  if (!r.ok) return;
  const { training, held } = r.data;
  S.trainingClips = training.clips;
  $('trainingNow').textContent = training.clips
    ? ` Şu an ${training.clips} klibin kopyası var (${training.mb} MB)${training.deleted_on ? `; ${training.deleted_on} tarihinde kendiliğinden silinir` : ''}.` : '';
  $('btnTrainingDelete').style.display = training.clips ? 'inline-flex' : 'none';
  $('heldNow').textContent = held.count
    ? ` Süresiz saklanan ${held.count} olay var; en eskisi ${held.oldest_days} günlük. Gerekmeyeni Olaylar sayfasından silin.` : '';
}

async function deleteTrainingCopies() {
  if (!confirm('Eğitim için saklanan kopyalar silinsin mi? Geri getirilemez.')) return;
  const r = await postJson('/api/privacy/training-copies/delete', {});
  toast(r.ok ? 'Kopyalar silindi.' : (r.data?.error || 'Silinemedi.'));
  loadPrivacy();
}
$('btnTrainingDelete').onclick = deleteTrainingCopies;
$('btnCloudYes').onclick = () => saveSetting('vlm_consent', 'yes');
$('btnCloudNo').onclick = () => saveSetting('vlm_consent', 'no');

/* ---------- Cameras ---------- */
function renderCameraRows() {
  const html = S.cameras.map(c => `
    <div class="set-row">
      <span>${esc(c.name)} <span class="card-sub">${c.connected ? 'Bağlı.' : 'Görüntü gelmiyor.'}</span></span>
      <span class="set-ctl">
        ${c.connected ? '' : `<button class="btn btn-sm" data-retry="${esc(c.name)}">Yeniden bağlan</button>`}
        ${S.cameras.length > 1 ? `<button class="btn btn-ghost btn-sm" data-remove="${esc(c.name)}">Kaldır</button>` : ''}
      </span>
    </div>`).join('') || '<div class="card-sub">Henüz kamera yok.</div>';
  if (html === S.camRows) return;  // called with every status message
  S.camRows = html;
  $('setCams').innerHTML = html;
}

$('setCams').onclick = async e => {
  const { retry, remove } = e.target.dataset;
  if (retry) { await postJson('/cameras/retry', { camera_name: retry }); toast('Kameraya yeniden bağlanılıyor…'); }
  if (!remove || !confirm(`${remove} kaldırılsın mı? Bu kamera artık izlenmez.`)) return;
  const r = await postJson('/cameras/remove', { camera_name: remove });
  toast(r.data?.ok ? 'Kamera kaldırıldı.' : (r.data?.error || 'Kaldırılamadı.'));
};

$('btnFindCams').onclick = async () => {
  const btn = $('btnFindCams');
  btn.disabled = true;
  btn.textContent = 'Aranıyor…';
  const r = await postJson('/cameras/scan', { connect: true });
  btn.disabled = false;
  btn.textContent = 'Kamera ara';
  const locked = (r.data?.unreachable || []).length;
  if (!r.ok) toast(r.data?.error || 'Arama yapılamadı.');
  else if (r.data.added) toast(`${r.data.added} kamera eklendi.`);
  else if (locked) toast(`${locked} ağ kamerası bulundu ama şifre istiyor. Şifresini kurulum sihirbazında girin.`);
  else toast('Yeni kamera bulunamadı.');
};

$('btnCfgAddCam').onclick = async () => {
  const src = $('cfgNewCamSrc').value.trim();
  if (!src) { toast('Kameranın adresini yazın.'); return; }
  toast('Kamera deneniyor…');
  const r = await postJson('/cameras/probe', { source: src, camera_name: $('cfgNewCamName').value.trim(), save_if_ok: true });
  if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Görüntü gelmedi.'); return; }
  $('cfgNewCamSrc').value = $('cfgNewCamName').value = '';
  toast('Kamera eklendi.');
};

/* ---------- Telegram ---------- */
let currentStaffInviteUrl = '', currentStaffGroupTitle = '';
function renderStaffJoinQr(link, title, hint) {
  const box = $('tgStaffJoinQrBox');
  if (!box) return;
  currentStaffInviteUrl = (link || '').trim();
  currentStaffGroupTitle = (title || 'Mağaza Güvenlik Grubu').trim();
  box.style.display = 'block';
  if ($('tgStaffJoinTitle')) $('tgStaffJoinTitle').textContent = `👥 Personel Katılım QR — ${currentStaffGroupTitle}`;
  if ($('tgStaffJoinLink')) {
    $('tgStaffJoinLink').innerHTML = currentStaffInviteUrl
      ? `<a href="${esc(currentStaffInviteUrl)}" target="_blank" rel="noopener" style="color:var(--cyan)">${esc(currentStaffInviteUrl)}</a>`
      : '<span style="color:var(--amber)">Henüz grup davet linki alınmadı. Botu grupta yönetici yapıp "Davet QR Yenile"ye basın veya linki yapıştırın.</span>';
  }
  if ($('tgStaffJoinHint')) $('tgStaffJoinHint').textContent = hint || '';
  const cEl = $('tgStaffJoinQrCanvas');
  if (cEl) {
    if (currentStaffInviteUrl && typeof window.drawQrCode === 'function') {
      cEl.style.display = 'inline-block';
      window.drawQrCode(cEl, currentStaffInviteUrl, 176);
    } else {
      cEl.innerHTML = '';
      cEl.style.display = 'none';
    }
  }
}

async function refreshGroupInviteLink(manualUrl = '') {
  const r = await postJson('/api/telegram/group-invite', {
    telegram_bot_token: $('tgPanelToken') ? $('tgPanelToken').value.trim() : '',
    telegram_chat_id: $('tgPanelChatId') ? $('tgPanelChatId').value.trim() : '',
    manual_invite_url: manualUrl,
  });
  const d = r.data || {};
  if (d.ok && d.invite_link) {
    renderStaffJoinQr(d.invite_link, d.chat_title || currentStaffGroupTitle, '✅ Tüm personel bu QR kodu okutarak aynı mağaza grubuna katılabilir.');
    if ($('tgManualInviteInput')) $('tgManualInviteInput').value = '';
    toast('Personel grup katılım QR kodu hazır!');
  } else {
    renderStaffJoinQr(d.invite_link || '', d.chat_title || currentStaffGroupTitle, d.error || 'Davet linki alınamadı.');
    if (d.error) tgMessage(d.error, 'amber');
  }
}

async function loadTelegram() {
  const r = await api('/api/telegram/status');
  const st = r.ok ? (r.data || {}) : {};
  const left = Math.max(1, Math.ceil((st.mute_remaining_sec || 0) / 60));
  const fine = Boolean(st.configured && !st.muted);
  $('tgPanelPill').className = `pill ${fine ? 'pill-green' : 'pill-amber'}`;
  $('tgPanelPill').textContent = fine ? (st.is_group ? 'Mağaza Grubu Bağlı' : 'Bağlı') : (st.configured ? `Sessizde, ${left} dk kaldı` : 'Bağlı değil');
  $('btnTgMute30').style.display = fine ? 'inline-flex' : 'none';
  $('btnTgUnmute').style.display = st.configured && st.muted ? 'inline-flex' : 'none';
  $('tgStatusPill').style.display = fine ? 'none' : 'inline-flex';  // only a problem is worth a place in the header
  $('tgStatusPill').textContent = st.configured ? `Telegram: sessizde (${left} dk)` : 'Telegram bağlı değil';
  if (st.invite_link) {
    renderStaffJoinQr(st.invite_link, st.chat_title || 'Mağaza Grubu', '✅ Tüm personel bu QR kodu okutarak aynı gruba katılabilir.');
  } else if (st.is_group && st.configured) {
    renderStaffJoinQr('', st.chat_title || 'Mağaza Grubu', 'Personel QR oluşturmak için "🔄 Davet QR Yenile"ye basın.');
  }
}

function tgMessage(text, color) {
  $('tgPanelMsg').textContent = text;
  $('tgPanelMsg').style.color = `var(--${color})`;
}

let panelQrData = null, panelQrMode = 'group', panelQrTimer = null;
function renderPanelTgQr() {
  if (!panelQrData) return;
  const url = panelQrMode === 'group' ? (panelQrData.group_admin_url || panelQrData.group_url || panelQrData.private_url) : panelQrData.private_url;
  if ($('btnPanelQrGrp')) $('btnPanelQrGrp').className = 'btn btn-sm ' + (panelQrMode === 'group' ? 'btn-primary' : 'btn-ghost');
  if ($('btnPanelQrPriv')) $('btnPanelQrPriv').className = 'btn btn-sm ' + (panelQrMode === 'private' ? 'btn-primary' : 'btn-ghost');
  if ($('tgPanelQrLink')) $('tgPanelQrLink').innerHTML = url ? `<a href="${esc(url)}" target="_blank" rel="noopener" style="color:var(--cyan)">${esc(url)}</a>` : '';
  if (url && typeof window.drawQrCode === 'function') window.drawQrCode($('tgPanelQrCanvas'), url, 168);
}
if ($('btnPanelQrGrp')) $('btnPanelQrGrp').onclick = () => { panelQrMode = 'group'; renderPanelTgQr(); };
if ($('btnPanelQrPriv')) $('btnPanelQrPriv').onclick = () => { panelQrMode = 'private'; renderPanelTgQr(); };
if ($('btnShowStaffQr')) $('btnShowStaffQr').onclick = () => refreshGroupInviteLink('');
if ($('btnRefreshGroupInvite')) $('btnRefreshGroupInvite').onclick = () => refreshGroupInviteLink('');
if ($('btnSaveManualInvite')) {
  $('btnSaveManualInvite').onclick = () => {
    const v = ($('tgManualInviteInput')?.value || '').trim();
    if (!v) { toast('Önce https://t.me/+... davet linkini yapıştırın.'); return; }
    refreshGroupInviteLink(v);
  };
}
if ($('btnCopyStaffInvite')) {
  $('btnCopyStaffInvite').onclick = async () => {
    if (!currentStaffInviteUrl) { toast('Henüz davet linki yok.'); return; }
    try { await navigator.clipboard.writeText(currentStaffInviteUrl); toast('Personel grup davet linki kopyalandı!'); }
    catch { prompt('Grup davet linkini kopyalayın:', currentStaffInviteUrl); }
  };
}
if ($('btnPrintStaffQr')) {
  $('btnPrintStaffQr').onclick = () => {
    if (!currentStaffInviteUrl) { toast('Önce personel davet QR kodunu oluşturun.'); return; }
    const svg = $('tgStaffJoinQrCanvas')?.innerHTML || '';
    const w = window.open('', '_blank', 'width=520,height=660');
    if (!w) return;
    w.document.write(`<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Personel Telegram Katılım QR</title><style>body{font-family:system-ui,sans-serif;text-align:center;padding:32px;color:#0f172a}.card{border:2px solid #0ea5e9;border-radius:16px;padding:28px;max-width:420px;margin:0 auto}.qr{margin:18px auto;display:inline-block}code{display:block;word-break:break-all;background:#f1f5f9;padding:8px;border-radius:8px;font-size:12px;margin-top:12px}</style></head><body><div class="card"><h2>🛡️ Ghost Detection Pro</h2><h3>${esc(currentStaffGroupTitle)}</h3><p>Mağaza güvenlik bildirim grubuna katılmak için telefon kameranızla bu QR kodu okutun:</p><div class="qr">${svg}</div><code>${esc(currentStaffInviteUrl)}</code><p style="font-size:13px;color:#475569;margin-top:14px">Tüm alarmlar, 15 sn videolar ve "Ben İlgileniyorum" butonları bu tek grupta paylaşılır.</p></div><script>window.onload=()=>window.print();<\/script></body></html>`);
    w.document.close();
  };
}
if ($('btnPanelTgQr')) {
  $('btnPanelTgQr').onclick = async () => {
    tgMessage('Lisansa özel mağaza grubu QR kodu hazırlanıyor…', 'text-soft');
    const r = await postJson('/api/telegram/qr-pair/start', { telegram_bot_token: $('tgPanelToken').value.trim() });
    const d = r.data || {};
    if (!d.ok) { tgMessage(d.error || 'QR hazırlanamadı.', 'red'); return; }
    panelQrData = d;
    $('tgPanelQrBox').style.display = 'block';
    $('tgPanelQrTitle').textContent = `1. Adım — Mağaza Grubunu Bağla (@${d.bot_username})`;
    renderPanelTgQr();
    if (d.invite_link) renderStaffJoinQr(d.invite_link, d.chat_title || 'Mağaza Grubu', '✅ Personel bu QR ile aynı gruba katılabilir.');
    tgMessage('QR hazır! Yönetici telefonundan okutup mağaza grubunu seçin; ardından personel katılım QR otomatik açılacak.', 'green');
    clearInterval(panelQrTimer);
    panelQrTimer = setInterval(async () => {
      const pr = await postJson('/api/telegram/qr-pair/poll', { telegram_bot_token: $('tgPanelToken').value.trim() });
      const pd = pr.data || {};
      if (pd.paired && pd.chat_id) {
        clearInterval(panelQrTimer);
        $('tgPanelChatId').value = pd.chat_id;
        $('tgPanelQrStatus').innerHTML = `<b style="color:var(--green)">✅ Bağlandı: ${esc(pd.chat_title || pd.chat_id)}</b>`;
        tgMessage(`Mağaza grubu bağlandı: ${pd.chat_title || pd.chat_id}`, 'green');
        toast('Telegram mağaza grubu bağlantısı tamamlandı!');
        if (pd.invite_link) {
          renderStaffJoinQr(pd.invite_link, pd.chat_title || 'Mağaza Grubu', '✅ Hazır! Tüm personel bu QR kodu okutup aynı gruba katılabilir.');
        } else if (pd.is_group) {
          renderStaffJoinQr('', pd.chat_title || 'Mağaza Grubu', pd.invite_hint || 'Botu grupta yönetici yapıp "Davet QR Yenile"ye basın.');
        }
        loadTelegram();
      }
    }, 3000);
  };
}

$('btnPanelDiscoverChat').onclick = async () => {
  tgMessage('Sohbetler aranıyor…', 'text-soft');
  const r = await postJson('/api/telegram/discover-chat', { telegram_bot_token: $('tgPanelToken').value.trim() });
  const d = r.data || {};
  if (!d.ok) { tgMessage(d.error || 'Sohbet bulunamadı.', 'red'); return; }
  $('tgPanelChatId').value = d.chat_id || '';
  const box = $('tgPanelChatChoices'), many = (d.chats || []).length > 1;
  box.style.display = many ? 'flex' : 'none';
  box.innerHTML = many ? d.chats.map(c => `<button type="button" class="btn btn-sm btn-ghost" data-pick-cid="${esc(c.chat_id)}">${esc(c.title)}</button>`).join('') : '';
  box.querySelectorAll('[data-pick-cid]').forEach(b => { b.onclick = () => { $('tgPanelChatId').value = b.dataset.pickCid; }; });
  tgMessage(`Bulundu: @${d.bot_username || 'bot'}. Şimdi "Kaydet ve dene"ye basın.`, 'green');
};

$('btnPanelSaveTestTg').onclick = async () => {
  const chat = $('tgPanelChatId').value.trim();
  if (!chat) { tgMessage('Önce sohbet numarasını girin veya "Otomatik bul"a basın.', 'red'); return; }
  const sv = await postJson('/api/telegram/save', { telegram_bot_token: $('tgPanelToken').value.trim(), telegram_chat_id: chat });
  if (!sv.ok || !sv.data?.ok) { tgMessage(sv.data?.error || 'Kaydedilemedi.', 'red'); return; }
  $('tgPanelToken').value = '';
  const ts = await postJson('/api/telegram/test', {});
  if (ts.ok && ts.data?.ok) tgMessage('Kaydedildi, deneme mesajı gönderildi.', 'green');
  else tgMessage(ts.data?.error || 'Kaydedildi ama deneme mesajı gönderilemedi.', 'red');
  loadTelegram();
};

async function muteTelegram(minutes) {
  const r = await postJson('/api/telegram/mute', { minutes });
  if (r.ok) toast(minutes ? `Telegram bildirimleri ${minutes} dakika susturuldu.` : 'Telegram bildirimleri yeniden açıldı.');
  loadTelegram();
}
$('btnTgMute30').onclick = () => muteTelegram(30);
$('btnTgUnmute').onclick = () => muteTelegram(0);

/* ---------- Account and program ---------- */
async function loadDefenderOffer() {
  const r = await api('/api/billing/defender-offer');
  const offer = (r.ok && r.data) || {};
  const link = String(offer.checkout_url || offer.website_url || offer.repo_url || '');
  const show = Boolean(offer.eligible && offer.coupon_code);
  $('rowDefender').style.display = show ? 'flex' : 'none';
  if (!show) return;
  $('defCode').textContent = offer.coupon_code;
  $('defLink').style.display = link.startsWith('http') ? 'inline-flex' : 'none';
  $('defLink').href = link;
}
$('btnCopyDefCoupon').onclick = async () => {
  try { await navigator.clipboard.writeText($('defCode').textContent); toast('Kupon kopyalandı.'); } catch (e) { toast('Kopyalanamadı; kuponu elle seçin.'); }
};

$('btnCloseApp').onclick = async () => {
  if (!confirm('Program kapatılsın mı? Kapalıyken kameralar izlenmez ve uyarı gelmez.')) return;
  const r = await postJson('/api/app/close', {});
  if (!r.ok || !r.data?.ok) { toast(r.data?.error || 'Program kapatılamadı.'); return; }
  S.closed = true;
  $('liveImg').removeAttribute('src');  // lets go of the open picture stream
  showCover({
    title: 'Program kapatıldı',
    text: 'Kameralar artık izlenmiyor ve uyarı gelmez.',
    note: 'Yeniden açmak için masaüstündeki veya Başlat menüsündeki Ghost Detection simgesine tıklayın. Bilgisayar yeniden açılınca program kendiliğinden çalışır.',
  });
};

/* ==================== SESSION BADGE (local admin panel removed — managed via Central Hub web panel) ==================== */
async function refreshAdminSession() {
  const r = await api('/api/auth/me');
  S.session = r.ok && r.data.authenticated ? r.data.session : null;
  if ($('authBadge')) {
    if (S.session) {
      $('authBadge').className = 'pill pill-green';
      $('authBadge').innerHTML = `<span class="dot"></span>${esc(S.session.display_name)} (${esc(S.session.role)})`;
    } else {
      $('authBadge').className = 'pill';
      $('authBadge').innerHTML = '<span class="dot"></span>Yerel Konsol';
    }
  }
  if ($('rowSession')) $('rowSession').style.display = S.session ? 'flex' : 'none';
  if ($('sessionName')) $('sessionName').textContent = S.session ? `${S.session.display_name} olarak açık.` : '';
}

if ($('btnSessionLogout')) {
  $('btnSessionLogout').onclick = async () => {
    await api('/api/auth/logout', { method: 'POST' });
    if (S.cfg.panel_login) { location.reload(); return; }
    toast('Oturum kapatıldı.');
    refreshAdminSession();
  };
}

/* ==================== LIVE WEBSOCKET & BOOT ==================== */
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/alerts`);
  ws.onopen = () => {
    if (S.closed) { location.reload(); return; }  // the program was closed from this page and runs again
    $('enginePill').className = 'pill pill-green';
    $('enginePill').innerHTML = '<span class="dot"></span>Motor çalışıyor';
    $('globalBanner').style.display = 'none';
  };
  ws.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'init') {
      S.alerts = msg.alerts || [];
      updateStats(msg.stats || {});
      renderLiveAlerts();
    } else if (msg.type === 'stats') {
      updateStats(msg.data || {});
    } else if (msg.type === 'alert') {
      S.alerts.unshift(msg.data);
      renderLiveAlerts();
      if (msg.data.level !== 'suspect') toast(`${msg.data.camera_name}: ${msg.data.reason}`);
    } else if (msg.type === 'devices') {
      loadTelegram();
    } else if (msg.type === 'alert_deleted') {
      forgetAlert(msg.id);
    } else if (msg.type === 'claim' || msg.type === 'feedback' || msg.type === 'video_ready') {
      loadIncidents().then(renderLiveAlerts);
    }
  };
  ws.onclose = () => {
    $('enginePill').className = 'pill pill-red';
    $('enginePill').innerHTML = '<span class="dot"></span>Motor bağlantısı yok';
    $('globalBanner').style.display = S.closed ? 'none' : 'block';
    $('globalBanner').innerHTML = '<div class="banner banner-error"><span>Yapay zeka motoru bağlantısı kesildi; otomatik yeniden bağlanılıyor…</span><button class="btn btn-sm" onclick="connectWS()">Yeniden Dene</button></div>';
    setTimeout(connectWS, 2500);
  };
}

/* What the AI that watches the clips is doing (`ClipChecks.state`) */
const CLIP_AI_TEXT = {
  watching: 'Şu an bir klibi izliyor.',
  resting: 'Şu an çalışamıyor; uyarılar beklemeden gidiyor.',
  short: 'Şu an yeterli boş bellek yok; uyarılar kontrol edilmeden gidiyor.',
  missing: 'Bu bilgisayarda kurulu değil; uyarılar beklemeden gidiyor.',
};

function updateStats(st) {
  $('clipAiPill').style.display = st.clip_ai === 'watching' ? 'inline-flex' : 'none';
  $('clipAiNow').textContent = CLIP_AI_TEXT[st.clip_ai] || '';
  if (st.version) $('sbVersion').textContent = `Sürüm ${st.version}`;
  if (S.running !== st.running) {
    if (S.running !== undefined) loadLicenseBanner();  // the reason is mostly the licence
    S.running = st.running;
    renderLiveAlerts();
  }
  const slow = st.running && st.too_slow;  // once stopped, the numbers of the last second stay as they were
  $('fpsPill').textContent = st.running === false
    ? 'Kameralar şu an izlenmiyor.'
    : slow
      ? 'Bilgisayar yetişemiyor, hırsızlık kaçabilir. Açık oyunu ya da ağır programı kapatın.'
      : `Görüntü ${Math.round(st.fps ?? 0)} kare/sn, yapay zekâ saniyede ${Math.round(st.analyze_fps ?? 0)} kez bakıyor`;
  $('fpsPill').style.color = slow ? 'var(--amber)' : '';
  if ($('lowLightPill')) {
    $('lowLightPill').style.display = st.low_light_active ? 'inline-flex' : 'none';
  }
  if (Array.isArray(st.camera_statuses)) {
    const prevKey = S.cameras.map(c => c.name + c.connected).join('|');
    const nextKey = st.camera_statuses.map(c => c.name + c.connected).join('|');
    S.cameras = st.camera_statuses;
    if (prevKey !== nextKey) { renderCamButtons(); if ($('sec-health').classList.contains('active')) loadTrials(); }
    const names = S.cameras.map(c => c.name).join('|');
    if (names !== S.camNames) {
      S.camNames = names;
      if (S.activeCam && !S.cameras.some(c => c.name === S.activeCam)) S.activeCam = '';
      renderCamButtons();
      showLiveView();
    } else labelTiles();
    if ($('sec-settings').classList.contains('active')) renderCameraRows();
    fitStage();
  }
}

async function loadLicenseBanner() {
  const r = await api('/api/license/status');
  const box = $('licenseBanner');
  if (!r.ok || !box) return;
  const d = r.data;
  const until = d.expires_ymd === '20991231' ? 'süresiz' : `${fmtYmd(d.expires_ymd)} tarihine kadar`;
  $('licState').textContent = d.active && d.expires_ymd ? `${d.edition || 'Etkin'}, ${until}${d.max_cameras ? `, en fazla ${d.max_cameras} kamera` : ''}.` : (d.active ? 'Etkin.' : 'Etkin lisans yok.');
  let html = '';
  const again = '<button class="btn btn-sm" onclick="askLicence(this)">Yeniden kontrol et</button>';
  if (d.revoked === 'closed') {
    html = `<div class="banner banner-error"><span>Satıcınız bu lisansı iptal etti. Analiz durduruldu. Bir yanlışlık varsa satıcınızla görüşün, düzeltilince yeniden kontrol edin.</span><span class="set-ctl">${again}<a class="btn btn-sm" href="/setup">Lisans gir</a></span></div>`;
  } else if (d.active && d.revoked === 'soon') {
    html = `<div class="banner banner-warn"><span>Satıcınız bu lisansı iptal etti. Analiz bir gün içinde duracak. Bir yanlışlık varsa hemen satıcınızla görüşün.</span>${again}</div>`;
  } else if (!d.active && d.reason === 'expired') {
    html = `<div class="banner banner-error"><span>Lisans süresi ${fmtYmd(d.expires_ymd)} tarihinde doldu. Analiz durduruldu. Yeni lisans anahtarını kurulum sihirbazından girin.</span><a class="btn btn-sm" href="/setup">Lisans gir</a></div>`;
  } else if (!d.active) {
    html = '<div class="banner banner-error"><span>Etkin lisans yok. Analiz çalışmıyor.</span><a class="btn btn-sm" href="/setup">Lisans gir</a></div>';
  } else if (d.days_left !== null && d.days_left !== undefined && d.days_left <= 14) {
    html = `<div class="banner banner-warn"><span>Lisansın bitmesine ${d.days_left} gün kaldı (${fmtYmd(d.expires_ymd)}).</span><a class="btn btn-sm" href="/setup">Lisansı yenile</a></div>`;
  }
  box.innerHTML = html;
  box.style.display = html ? 'block' : 'none';
}
async function askLicence(btn) {
  btn.disabled = true;
  const r = await api('/api/billing/sync', { method: 'POST' });
  toast(!r.data?.ok ? r.data?.error || 'Satıcıya sorulamadı.' : r.data.revoked ? 'Satıcınızda lisans hâlâ iptal edilmiş görünüyor.' : 'Lisansınız geçerli.');
  btn.disabled = false;
  loadLicenseBanner();
}
function fmtYmd(v) { v = String(v || ''); return v.length === 8 ? `${v.slice(6, 8)}.${v.slice(4, 6)}.${v.slice(0, 4)}` : v; }

loadLicenseBanner();
setInterval(loadLicenseBanner, 10 * 60 * 1000);
loadSettings();
refreshAdminSession();
connectWS();
