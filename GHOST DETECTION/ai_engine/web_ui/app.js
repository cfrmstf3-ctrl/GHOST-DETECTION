/* Ghost Detection Pro v2.3.0 — Modular Accessible Web UI Controller */
'use strict';

const S = {
  alerts: [],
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
  admin: 'Yönetim',
};

function switchSection(sec) {
  document.querySelectorAll('.section').forEach(el => el.classList.toggle('active', el.id === 'sec-' + sec));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.sec === sec));
  $('pageTitle').textContent = TITLES[sec] || sec;
  if (sec === 'incidents') loadIncidents();
  if (sec === 'health') { loadHealth(); runDiagnostics(); }
  if (sec === 'reports') { loadPerformanceReport(); loadCalibrationProposal(); }
  if (sec === 'settings') loadSettings();
  if (sec === 'admin') refreshAdminSession();
}

document.querySelectorAll('.nav-btn').forEach(b => {
  b.onclick = () => switchSection(b.dataset.sec);
});

document.addEventListener('keydown', e => {
  if (e.altKey && e.key >= '1' && e.key <= '6') {
    const order = ['live', 'incidents', 'health', 'reports', 'settings', 'admin'];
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

$('btnMirror').onclick = async () => {
  const cam = S.cameras.find(c => c.name === liveCam());
  if (!cam) return;
  const r = await postJson('/cameras/mirror', { camera_name: cam.name, mirror: !cam.mirror });
  if (!r.ok || !r.data?.ok) { toast('Ayna ayarı kaydedilemedi.'); return; }
  cam.mirror = r.data.mirror;
  renderLiveSettings();
};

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
  $('roiHint').textContent = `${ZONE_NAMES[kind]}: köşelere tıklayın (en az 3 nokta).${kind === 'shelf' ? ' Rafların tamamını kaplayın.' : ''}`;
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
    box.innerHTML = '<div class="card-sub">Uyarı yok. İzleme sürüyor.</div>';
    return;
  }
  box.innerHTML = S.alerts.slice(0, 6).map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}${a.level === 'suspect' ? ' suspect' : ''}" onclick="openIncident('${esc(a.id)}')">
      <div class="alert-line"><b>${esc(alertTitle(a))}</b><span>${esc(String(a.timestamp || '').split(' ').pop().slice(0, 5))}</span></div>
      <div class="card-sub">${esc(a.camera_name || 'Kamera')}${clipChecked(a) ? ' • Yapay zekâ klibi izledi, doğruladı' : ''}${a.status && a.status !== 'pending' ? ` • ${statusText(a.status)}` : ''}</div>
      ${!a.status || a.status === 'pending' ? `
      <div class="alert-actions">
        <button class="btn btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','confirmed')">Doğru</button>
        <button class="btn btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','false_alarm','')">Yanlış</button>
        <button class="btn btn-sm" title="KVKK uyumlu üniforma renginden personel kaydet" onclick="event.stopPropagation();enrollStaffFromAlert('${esc(a.id)}')">👔 Personel</button>
      </div>` : ''}
    </div>
  `).join('');
}

const statusText = s => ({ caught: 'Doğrulandı', confirmed: 'Doğrulandı', false_alarm: 'Yanlış alarm', keep_evidence: 'Saklandı' }[s] || 'Bekliyor');

// 'alarm' goes to the phone, 'suspect' stays on the panel.
function alertTitle(a) {
  const type = a.event_type || 'theft';
  if (type === 'fall' || /bay[ıi]lma/i.test(a.reason || '')) return 'Düşme / bayılma';
  if (type === 'camera_tamper' || /^KAMERA SABOTAJ/.test(a.reason || '')) return 'Kamera sabotajı';
  if (type !== 'theft') return a.reason || 'Uyarı';
  return a.level === 'suspect' ? 'Şüpheli hareket' : 'Ürün gizlendi';
}

// `CONFIRMED_NOTE` in detector.py: the AI on this computer has watched the clip and agrees.
const clipChecked = a => /klibi izledi ve dogruladi/.test(a.reason || '');

function levelPill(a) {
  return `<span class="pill ${a.level === 'suspect' ? 'pill-amber' : 'pill-red'}">${esc(alertTitle(a))}</span>`;
}

function openIncident(alertId) {
  S.selectedAlertId = alertId;
  switchSection('incidents');
  renderInspector(alertId);
}

async function loadIncidents() {
  const [alRes, csRes] = await Promise.all([api('/alerts'), api('/api/cases')]);
  if (alRes.ok) S.alerts = alRes.data.alerts || [];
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
  const filtered = (S.alerts || []).filter(a => {
    if (st !== 'all') {
      const aSt = a.status || 'pending';
      if (st === 'caught' && aSt !== 'caught' && aSt !== 'confirmed') return false;
      if (st !== 'caught' && aSt !== st) return false;
    }
    if (q) {
      const hay = `${a.camera_name || ''} ${a.reason || ''} ${a.id || ''} ${a.timestamp || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  if (!filtered.length) {
    box.innerHTML = `<div style="color:var(--muted);padding:12px">${S.alerts.length ? 'Filtreye uygun olay yok.' : 'Kayıtlı olay yok.'}</div>`;
    return;
  }
  box.innerHTML = filtered.map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}${a.level === 'suspect' ? ' suspect' : ''}${S.selectedAlertId === a.id ? ' selected' : ''}" data-id="${esc(a.id)}" onclick="renderInspector('${esc(a.id)}')">
      <div class="alert-line"><b>${esc(alertTitle(a))}</b><span>${esc(a.timestamp)}</span></div>
      <div class="card-sub">${esc(a.camera_name)} • ${statusText(a.status)}${a.claimed_by ? ` • ${esc(a.claimed_by)} ilgileniyor` : ''}</div>
    </div>
  `).join('');
  if (S.selectedAlertId && filtered.some(x => x.id === S.selectedAlertId)) renderInspector(S.selectedAlertId);
  else if (filtered[0]) renderInspector(filtered[0].id);
}

function renderInspector(alertId) {
  S.selectedAlertId = alertId;
  document.querySelectorAll('#incidentsList .alert-item').forEach(el => el.classList.toggle('selected', el.dataset.id === alertId));
  const a = S.alerts.find(x => x.id === alertId);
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
        <div class="card-sub">${esc(a.camera_name)} • ${esc(a.timestamp)} • Güven %${esc(a.confidence)} • ${statusText(a.status)}${clipChecked(a) ? ' • Yapay zekâ klibi izledi, doğruladı' : ''}</div>
      </div>
      <div class="alert-actions">
        <button class="btn btn-success btn-sm" onclick="sendFeedback('${id}','confirmed')">Doğru</button>
        <button class="btn btn-danger btn-sm" onclick="sendFeedback('${id}','false_alarm',document.getElementById('insFaReason').value)">Yanlış</button>
        <button class="btn btn-sm" title="Yüz tanıma olmadan üniforma renginden personel muafiyeti ekle" onclick="enrollStaffFromAlert('${id}')">👔 Bu Kişi Personel</button>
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
        <a class="btn btn-sm" href="/api/alerts/${url}/evidence-pack.zip">📦 SHA-256 KVKK Delil (ZIP)</a>
        <a class="btn btn-sm" href="${zip}">Kanıt ve tutanak (ZIP)</a>
        ${a.case_id ? `<a class="btn btn-sm" target="_blank" rel="noopener" href="/api/cases/${encodeURIComponent(a.case_id)}/report">Tutanak (PDF)</a>` : ''}
      </div>
    </details>
  `;
}

function renderEventVideo(a) {
  const box = $('insVideo'), url = encodeURIComponent(a.id);
  if (a.video_status === 'recording') {
    box.innerHTML = `<img src="/media/alert/${url}/body.jpg" alt="Olay anı"><div class="video-note">Video hazırlanıyor…</div>`;
    clearTimeout(S.videoTimer);
    S.videoTimer = setTimeout(() => { if (S.selectedAlertId === a.id && $('sec-incidents').classList.contains('active')) loadIncidents(); }, 3000);
    return;
  }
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

async function enrollStaffFromAlert(id) {
  const r = await api(`/api/pilot/staff-uniforms/enroll-alert/${encodeURIComponent(id)}`, { method: 'POST' });
  if (r.ok && r.data?.ok) {
    toast('👔 Personel üniforma rengi kaydedildi (KVKK uyumlu) — bu çalışan artık muaf.');
    loadIncidents();
  } else {
    toast(r.data?.error || 'Personel kaydı yapılamadı (olay görseli bulunamadı).');
  }
}

$('btnRefreshIncidents').onclick = loadIncidents;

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
}

async function saveSetting(key, value) {
  const r = await postJson('/config', { [key]: value });
  const saved = Boolean(r.ok && r.data?.config);
  showConfig(saved ? r.data.config : S.cfg);
  toast(saved ? 'Kaydedildi.' : (r.data?.error || 'Kaydedilemedi.'));
}

document.querySelectorAll('[data-cfg]').forEach(el => {
  const key = el.dataset.cfg;
  if (el.tagName === 'BUTTON') el.onclick = () => saveSetting(key, !S.cfg[key]);
  else el.onchange = () => saveSetting(key, el.value.trim());
});

async function loadSettings() {
  loadTelegram();
  loadDefenderOffer();
  renderCameraRows();
  const r = await api('/config');
  if (r.ok) showConfig(r.data);
}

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
async function loadTelegram() {
  const r = await api('/api/telegram/status');
  const st = r.ok ? (r.data || {}) : {};
  const left = Math.max(1, Math.ceil((st.mute_remaining_sec || 0) / 60));
  const fine = Boolean(st.configured && !st.muted);
  $('tgPanelPill').className = `pill ${fine ? 'pill-green' : 'pill-amber'}`;
  $('tgPanelPill').textContent = fine ? 'Bağlı' : (st.configured ? `Sessizde, ${left} dk kaldı` : 'Bağlı değil');
  $('btnTgMute30').style.display = fine ? 'inline-flex' : 'none';
  $('btnTgUnmute').style.display = st.configured && st.muted ? 'inline-flex' : 'none';
  $('tgStatusPill').style.display = fine ? 'none' : 'inline-flex';  // only a problem is worth a place in the header
  $('tgStatusPill').textContent = st.configured ? `Telegram: sessizde (${left} dk)` : 'Telegram bağlı değil';
}

function tgMessage(text, color) {
  $('tgPanelMsg').textContent = text;
  $('tgPanelMsg').style.color = `var(--${color})`;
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

/* ==================== ADMIN PANEL AUTH & SUB-TABS ==================== */
async function refreshAdminSession() {
  const r = await api('/api/auth/me');
  S.session = r.ok && r.data.authenticated ? r.data.session : null;
  const mustChange = !!(S.session && S.session.must_change_password);
  const isAdmin = S.session && S.session.role === 'admin' && !mustChange;
  $('pwChangeCard').style.display = mustChange ? 'block' : 'none';
  $('adminLoginCard').style.display = (isAdmin || mustChange) ? 'none' : 'block';
  $('adminWorkspace').style.display = isAdmin ? 'block' : 'none';
  if (!S.session) loadLoginInitHint();
  if (S.session) {
    $('authBadge').className = 'pill pill-green';
    $('authBadge').innerHTML = `<span class="dot"></span>${esc(S.session.display_name)} (${esc(S.session.role)})`;
  } else {
    $('authBadge').className = 'pill';
    $('authBadge').innerHTML = '<span class="dot"></span>Yerel Konsol';
  }
  $('rowSession').style.display = S.session ? 'flex' : 'none';
  $('sessionName').textContent = S.session ? `${S.session.display_name} olarak açık.` : '';
  if (isAdmin) {
    $('adminWelcome').textContent = `Hoş geldiniz, ${S.session.display_name} (${S.session.username})`;
    loadVideoLabSamples();
    loadLicenses();
    loadSigningStatus();
    loadBackups();
    loadUpdates();
    loadFleet();
    loadUsersAndAudit();
  }
}

$('btnAdminLogin').onclick = async () => {
  $('loginErr').textContent = '';
  const r = await api('/api/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: $('loginUser').value.trim() || 'admin', password: $('loginPass').value }),
  });
  if (!r.ok || !r.data.ok) {
    $('loginErr').textContent = r.data?.error || 'Giriş başarısız.';
    return;
  }
  $('loginPass').value = '';
  if (r.data.session.must_change_password) {
    toast('İlk giriş: lütfen yeni bir şifre belirleyin.');
  } else if (r.data.session.role !== 'admin') {
    toast('Personel oturumu açıldı. Yönetici araçları için admin hesabı gerekir.');
  } else {
    toast('Oturum açıldı.');
  }
  refreshAdminSession();
};
$('loginPass').addEventListener('keydown', e => { if (e.key === 'Enter') $('btnAdminLogin').click(); });

async function loadLoginInitHint() {
  const r = await api('/api/setup/initial-credentials');
  const c = (r.ok && r.data.credentials) || {};
  if (!c.admin) { $('loginInitHint').style.display = 'none'; return; }
  $('loginInitHint').innerHTML = `İlk kurulum yönetici şifresi: <b>${esc(c.admin)}</b> (yalnızca bu bilgisayarda görünür; ilk girişte değiştirilecek)`;
  $('loginInitHint').style.display = 'block';
}

$('btnPwChange').onclick = async () => {
  $('pwErr').textContent = '';
  if ($('pwNew').value !== $('pwNew2').value) { $('pwErr').textContent = 'Yeni şifreler eşleşmiyor.'; return; }
  const r = await api('/api/auth/change-password', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ old_password: $('pwOld').value, new_password: $('pwNew').value }),
  });
  if (!r.ok || !r.data.ok) { $('pwErr').textContent = r.data?.error || 'Şifre değiştirilemedi.'; return; }
  ['pwOld', 'pwNew', 'pwNew2'].forEach(id => { $(id).value = ''; });
  toast('Şifre güncellendi.');
  refreshAdminSession();
};

$('btnAdminLogout').onclick = $('btnSessionLogout').onclick = async () => {
  await api('/api/auth/logout', { method: 'POST' });
  toast('Oturum kapatıldı.');
  refreshAdminSession();
};

document.querySelectorAll('.tab-btn').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('.tab-btn').forEach(x => x.classList.toggle('active', x === b));
    document.querySelectorAll('.admin-tab').forEach(p => { p.style.display = p.id === 'atab-' + b.dataset.atab ? 'block' : 'none'; });
  };
});

/* ==================== LICENSE SIGNING KEY (vendor PC only) ==================== */
async function loadSigningStatus() {
  const r = await api('/api/admin/licenses/signing-status');
  if (!r.ok) return;
  const d = r.data;
  const pill = $('signingPill');
  if (d.can_sign) {
    pill.className = 'pill pill-green';
    pill.innerHTML = '<span class="dot"></span>Lisans üretilebilir';
    $('signingStatusText').textContent = d.panel_key_installed
      ? 'İmza anahtarı bu bilgisayarda yüklü. Lisansları aşağıdan üretebilirsiniz.'
      : 'İmza anahtarı bu bilgisayarın satıcı klasöründen okunuyor.';
  } else {
    pill.className = 'pill pill-amber';
    pill.innerHTML = '<span class="dot"></span>Lisans üretilemez';
    $('signingStatusText').textContent = 'Bu bilgisayarda imza anahtarı yok. Lisans üretmek için satıcı anahtarını bir kez yükleyin.';
  }
  $('signingImport').style.display = d.can_sign ? 'none' : 'block';
  $('signingInstalled').style.display = d.panel_key_installed ? 'block' : 'none';
  $('btnIssueLic').disabled = !d.can_sign;
}

$('btnInstallSigningKey').onclick = async () => {
  const key = $('signingKeyInput').value.trim();
  if (!key) return;
  const r = await api('/api/admin/licenses/signing-key', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ private_key: key }),
  });
  $('signingKeyInput').value = '';
  if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Anahtar yüklenemedi.'); return; }
  toast('İmza anahtarı yüklendi.');
  loadSigningStatus();
};

$('btnRemoveSigningKey').onclick = async () => {
  if (!confirm('İmza anahtarı bu bilgisayardan kaldırılsın mı? Yedeğiniz yoksa yeni lisans üretemezsiniz.')) return;
  await api('/api/admin/licenses/signing-key', { method: 'DELETE' });
  toast('İmza anahtarı kaldırıldı.');
  loadSigningStatus();
};

/* ==================== ADMIN 1: LIVE VIDEO THEFT TEST LAB ==================== */
async function loadVideoLabSamples() {
  const r = await api('/api/admin/video-lab/samples');
  if (!r.ok) return;
  const cams = await api('/cameras');
  const camSel = $('vlabCam');
  if (cams.ok && camSel) {
    const keep = camSel.value;
    camSel.innerHTML = '<option value="">Bağımsız test (bölge ve kalibrasyon yok)</option>' +
      (cams.data.cameras || []).map(c => `<option value="${esc(c.name)}">${esc(c.name)} — canlı ayarlarla</option>`).join('');
    camSel.value = keep;
  }
  const sel = $('vlabSample');
  sel.innerHTML = '<option value="">— Hazır örnek seçin (isteğe bağlı) —</option>' +
    (r.data.samples || []).map(s => `<option value="${esc(s.path)}">${esc(s.name)}</option>`).join('');
}

$('vlabCam').onchange = () => {
  // A live camera brings its own sensitivity; the manual choice only applies to an independent test.
  $('vlabSens').disabled = !!$('vlabCam').value;
};
$('btnVlabStart').onclick = async () => {
  const f = $('vlabFile').files[0];
  const sp = $('vlabSample').value;
  if (!f && !sp) { toast('Lütfen bir video seçin veya örnek video belirleyin.'); return; }
  const fd = new FormData();
  if (f) fd.append('file', f);
  else fd.append('sample_path', sp);
  fd.append('playback_speed', '1.0');
  fd.append('sensitivity', $('vlabSens').value);
  fd.append('camera_name', $('vlabCam').value);

  $('btnVlabStart').disabled = true;
  $('vlabBadge').className = 'pill pill-cyan'; $('vlabBadge').textContent = 'Başlatılıyor…';
  try {
    const r = await api('/api/admin/video-lab/start', { method: 'POST', body: fd });
    if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Video testi başlatılamadı'); return; }
    S.vlabJobId = r.data.job.job_id;
    $('vlabEmpty').style.display = 'none';
    $('vlabImg').style.display = 'block';
    $('vlabImg').src = `/api/admin/video-lab/${encodeURIComponent(S.vlabJobId)}/stream?_t=${Date.now()}`;
    $('btnVlabStop').style.display = 'inline-flex';
    $('vlabResultBanner').innerHTML = '';
    $('vlabAlertsGrid').innerHTML = '';
    pollVlab();
  } finally {
    $('btnVlabStart').disabled = false;
  }
};

$('btnVlabStop').onclick = async () => {
  if (!S.vlabJobId) return;
  await api(`/api/admin/video-lab/${encodeURIComponent(S.vlabJobId)}/stop`, { method: 'POST' });
  toast('Video testi durduruldu.');
};

function pollVlab() {
  clearInterval(S.vlabTimer);
  S.vlabTimer = setInterval(async () => {
    if (!S.vlabJobId) return;
    const r = await api(`/api/admin/video-lab/${encodeURIComponent(S.vlabJobId)}/status`);
    if (!r.ok || !r.data.ok) return;
    const j = r.data.job;
    $('vlabProgressText').textContent = `${j.filename} • ${j.current_sec}s / ${j.duration_sec}s (Kare ${j.processed_frames}/${j.total_frames}) • %${j.progress_pct}`;
    $('vlabProgressBar').style.width = `${j.progress_pct}%`;

    if (j.detected_theft) {
      $('vlabBadge').className = 'pill pill-red';
      $('vlabBadge').textContent = `HIRSIZLIK TESPİT EDİLDİ (${j.alert_count})`;
    } else if (j.status === 'running') {
      $('vlabBadge').className = 'pill pill-cyan';
      $('vlabBadge').textContent = 'Canlı İzleniyor…';
    } else {
      $('vlabBadge').className = 'pill pill-green';
      $('vlabBadge').textContent = 'Tamamlandı (Normal)';
    }

    $('vlabTimelineLog').innerHTML = (j.timeline || []).slice(-12).reverse().map(t => `
      <div style="display:flex;justify-content:space-between;padding:4px 6px;border-bottom:1px solid var(--border);color:${t.alert ? 'var(--red)' : 'var(--text-soft)'}">
        <span>${t.sec}s • ${esc(t.state)} (${t.persons} kişi)</span>
        <b>%${t.score_pct}</b>
      </div>
    `).join('');

    $('vlabAlertsGrid').innerHTML = (j.alerts || []).map(a => `
      <div class="alert-item pending">
        ${a.snapshot_base64 ? `<img src="data:image/jpeg;base64,${a.snapshot_base64}" style="width:100%;height:140px;object-fit:cover;border-radius:8px;margin-bottom:6px">` : ''}
        <b>Uyarı: ${a.video_sec}. saniye • %${a.confidence}</b> ${levelPill(a)}
        <div style="font-size:0.8rem;color:var(--muted)">${esc(a.reason)}</div>
      </div>
    `).join('');

    if (['completed', 'stopped', 'error'].includes(j.status)) {
      clearInterval(S.vlabTimer);
      $('btnVlabStop').style.display = 'none';
      if (j.status === 'error') {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-error">Hata: ${esc(j.error)}</div>`;
      } else if (j.detected_theft) {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-error">SONUÇ: Video içinde <b>${j.alert_count} şüpheli olay</b> tespit edildi (Maksimum skor: %${j.max_conf_seen}).</div>`;
      } else {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-ok">SONUÇ: Video tamamlandı. Şüpheli olay uyarısı tetiklenmedi (Maksimum skor: %${j.max_conf_seen}).</div>`;
      }
    }
  }, 550);
}

/* ==================== ADMIN 2: LICENSE KEY GENERATOR ==================== */
$('licTier').onchange = () => {
  const map = { TRL: [14, 2], STD: [365, 4], PRO: [365, 8], ENT: [365, 32], LFT: [36500, 16] };
  const [d, c] = map[$('licTier').value] || [365, 8];
  $('licDays').value = d; $('licCams').value = c;
};

$('btnIssueLic').onclick = async () => {
  const hwid = $('licHwid').value.trim().toUpperCase();
  if (hwid && !/^GHOST-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}$/.test(hwid)) {
    toast('Cihaz kimliği GHOST-XXXX-XXXX-XXXX biçiminde olmalı.'); return;
  }
  if (!hwid && !confirm('Cihaz kimliği girilmedi. Bu anahtar sınırsız sayıda bilgisayarda çalışır. Yine de üretilsin mi?')) return;
  $('licHwid').value = hwid;
  const r = await api('/api/admin/licenses/issue', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      customer_name: $('licCust').value.trim() || 'Müşteri',
      store_name: $('licStore').value.trim() || 'Mağaza 1',
      tier: $('licTier').value,
      days: Number($('licDays').value) || 365,
      max_cameras: Number($('licCams').value) || 8,
      hwid_bind: $('licHwid').value.trim(),
      notes: $('licNotes').value.trim(),
    }),
  });
  if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Lisans üretilemedi.'); return; }
  const lic = r.data.license;
  S.lastLicKey = lic.license_key;
  S.lastHandover = lic.handover_text;
  $('issuedLicKey').textContent = lic.license_key;
  $('issuedLicBox').style.display = 'block';
  toast('Lisans anahtarı üretildi.');
  loadLicenses();
};

$('btnCopyLicKey').onclick = async () => { await navigator.clipboard.writeText(S.lastLicKey); toast('Anahtar kopyalandı.'); };
$('btnCopyHandover').onclick = async () => { await navigator.clipboard.writeText(S.lastHandover); toast('Müşteri mesajı kopyalandı.'); };

async function loadLicenses() {
  const r = await api('/api/admin/licenses');
  if (!r.ok) return;
  $('licTableRows').innerHTML = (r.data.licenses || []).map(l => `
    <tr>
      <td><b>${esc(l.customer_name)}</b><div style="font-size:0.78rem;color:var(--muted)">${esc(l.store_name)}</div></td>
      <td><code style="font-size:0.78rem;font-family:var(--mono)" title="${esc(l.license_key)}">${esc(String(l.license_key).slice(0, 27))}…</code>${l.hwid_bound ? `<div style="font-size:0.75rem;color:var(--muted)">${esc(l.hwid_bound)}</div>` : '<div style="font-size:0.75rem;color:var(--amber)">Cihaza kilitli değil</div>'}</td>
      <td>${esc(l.tier)}, ${l.max_cameras} kamera</td>
      <td>${esc(fmtYmd(l.expires_ymd))}</td>
      <td><span class="pill ${l.status === 'active' ? 'pill-green' : 'pill-red'}">${l.status === 'active' ? 'Aktif' : 'İptal'}</span></td>
      <td>
        <button class="btn btn-ghost btn-sm" onclick="copyText('${esc(l.license_key)}')">Kopyala</button>
        ${l.status === 'active' ? `<button class="btn btn-danger btn-sm" onclick="revokeLic('${esc(l.license_id)}')">İptal</button>` : ''}
      </td>
    </tr>
  `).join('') || '<tr><td colspan="6" style="color:var(--muted)">Henüz lisans üretilmedi.</td></tr>';
}
async function copyText(t) { await navigator.clipboard.writeText(t); toast('Kopyalandı.'); }
async function revokeLic(id) { await api(`/api/admin/licenses/${encodeURIComponent(id)}/revoke`, { method: 'POST' }); toast('Lisans iptal edildi.'); loadLicenses(); }
$('btnRefreshLics').onclick = loadLicenses;

/* ==================== ADMIN 3: BACKUP & RESTORE ==================== */
async function loadBackups() {
  const r = await api('/api/admin/backups');
  if (!r.ok) return;
  $('backupListBox').innerHTML = (r.data.backups || []).slice(0, 8).map(b => `
    <div style="display:flex;justify-content:space-between;padding:6px 10px;background:#0c1428;border:1px solid var(--border);border-radius:8px;margin-bottom:5px;font-size:0.84rem">
      <span>${esc(b.filename)}</span>
      <span style="color:var(--muted)">${b.size_kb} KB • ${esc(b.modified_utc)}</span>
    </div>
  `).join('') || '<div style="color:var(--muted);font-size:0.84rem">Henüz yedek alınmadı.</div>';
}

$('btnCreateBackup').onclick = async () => {
  const inc = $('bakIncludeMedia').checked ? 'true' : 'false';
  const r = await fetch(`/api/admin/backups/create?include_media=${inc}`, { method: 'POST' });
  if (!r.ok) { toast('Yedek oluşturulamadı.'); return; }
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = `ghost_backup_${Date.now()}.zip`; a.click();
  URL.revokeObjectURL(url);
  toast('Yedek indirildi.');
  loadBackups();
};

$('btnTrainingPackage').onclick = async () => {
  const r = await fetch('/api/admin/training-package');
  if (!r.ok) { toast('Eğitim paketi hazırlanamadı.'); return; }
  const name = (r.headers.get('Content-Disposition') || '').match(/filename="?([^";]+)"?/);
  const url = URL.createObjectURL(await r.blob());
  const a = document.createElement('a');
  a.href = url; a.download = name ? name[1] : 'ghost_egitim_paketi.zip'; a.click();
  URL.revokeObjectURL(url);
  toast('Eğitim paketi indirildi.');
};

$('btnRestoreBackup').onclick = async () => {
  const f = $('restoreFile').files[0];
  if (!f) { toast('Lütfen bir .zip yedek dosyası seçin.'); return; }
  const fd = new FormData();
  fd.append('file', f);
  const r = await api('/api/admin/backups/restore', { method: 'POST', body: fd });
  const d = r.data || {};
  $('restoreResultBox').innerHTML = d.ok
    ? `<div class="banner banner-ok">Geri yükleme doğrulandı: ${d.restored_count} dosya geri yüklendi (Veritabanı vaka sayısı: ${d.post_restore_verification?.alerts_count ?? 0}). Önceki güvenlik yedeği: ${esc(d.safety_backup)}</div>`
    : `<div class="banner banner-error">Geri yükleme başarısız: ${esc(d.error || 'Bilinmeyen hata')}</div>`;
  loadBackups();
};

/* ==================== ADMIN 4: UPDATES & ROLLBACK ==================== */
async function loadUpdates() {
  const r = await api('/api/admin/updates/status');
  if (!r.ok) return;
  const u = r.data.updates || {};
  $('updKpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">Uygulama Sürümü</div><div class="kpi-val">v${esc(u.current_version)}</div><div class="kpi-hint">Ayar Şeması: v${u.config_schema_version}</div></div>
    <div class="kpi"><div class="kpi-label">Model Manifest</div><div class="kpi-val">${esc(u.model_manifest_version)}</div><div class="kpi-hint">Son kontrol: ${esc(u.last_update_utc || '—')}</div></div>
    <div class="kpi"><div class="kpi-label">Durum</div><div class="kpi-val" style="font-size:1rem">${esc(u.last_status || 'Güncel')}</div></div>
  `;
  $('updSnapRows').innerHTML = (u.snapshots || []).map(s => `
    <tr>
      <td><code>${esc(s.snapshot_id)}</code></td>
      <td>${esc(s.created_utc)}</td>
      <td>v${esc(s.app_version)}</td>
      <td>v${s.config_schema_version}</td>
      <td>${Object.keys(s.files || {}).length} dosya</td>
      <td><button class="btn btn-warn btn-sm" onclick="rollbackUpdate('${esc(s.snapshot_id)}')">Bu Sürüme Dön</button></td>
    </tr>
  `).join('') || '<tr><td colspan="6" style="color:var(--muted)">Henüz anlık görüntü yok.</td></tr>';
}
$('btnTakeSnap').onclick = async () => { await api('/api/admin/updates/snapshot', { method: 'POST' }); toast('Çalışan sürüm anlık görüntüsü alındı.'); loadUpdates(); };
async function rollbackUpdate(sid) {
  const r = await api('/api/admin/updates/rollback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ snapshot_id: sid }) });
  toast(r.ok ? 'Önceki sürüme dönüldü.' : (r.data?.error || 'Geri alma başarısız'));
  loadUpdates();
}

/* ==================== ADMIN 5: MULTI-STORE FLEET ==================== */
async function loadFleet() {
  const r = await api('/api/admin/fleet/stores');
  if (!r.ok) return;
  $('fleetRows').innerHTML = (r.data.stores || []).map(s => `
    <tr>
      <td><b>${esc(s.store_name)}</b> ${s.is_local ? '<span class="pill pill-cyan">Bu PC</span>' : ''}<div style="font-size:0.78rem;color:var(--muted)">${esc(s.store_id)} • ${esc(s.location || '')}</div></td>
      <td><span class="pill ${s.status === 'online' ? 'pill-green' : (s.status === 'degraded' ? 'pill-amber' : 'pill-red')}">${esc(s.status)}</span></td>
      <td>v${esc(s.version)}</td>
      <td>${s.cameras_online}/${s.cameras_total}</td>
      <td>${s.analyze_fps} FPS</td>
      <td><span class="pill pill-green">Yalnız Yerel (KVKK)</span></td>
      <td>
        <select id="flSens_${esc(s.store_id)}" style="width:auto;padding:5px">
          <option value="low">Düşük</option><option value="medium" selected>Orta</option><option value="high">Yüksek</option>
        </select>
        <button class="btn btn-primary btn-sm" onclick="pushFleetCfg('${esc(s.store_id)}')">Gönder</button>
      </td>
    </tr>
  `).join('') || '<tr><td colspan="7" style="color:var(--muted)">Kayıtlı mağaza yok.</td></tr>';
}
$('btnAddFleetStore').onclick = async () => {
  const r = await api('/api/admin/fleet/stores', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ store_id: $('flStoreId').value.trim(), store_name: $('flStoreName').value.trim(), location: $('flLocation').value.trim() }),
  });
  if (r.ok) {
    $('flStoreId').value = ''; $('flStoreName').value = '';
    const tok = r.data?.store?.fleet_token || '';
    if (tok) {
      // Shown once: the remote store enters this as "heartbeat_token" in its settings.
      window.prompt('Mağaza eklendi. Bu Filo Anahtarını uzak mağazanın ayarlarına (heartbeat_token) girin. Bir daha gösterilmeyecek:', tok);
    } else {
      toast('Mağaza filoya eklendi.');
    }
    loadFleet();
  }
  else toast(r.data?.error || 'Eklenemedi.');
};
async function pushFleetCfg(sid) {
  const tier = document.getElementById('flSens_' + sid)?.value || 'medium';
  const r = await api(`/api/admin/fleet/stores/${encodeURIComponent(sid)}/config`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ patch: { sensitivity_tier: tier } }),
  });
  if (r.ok) { toast(`Mağaza ayarı kuyruğa alındı (rev ${r.data.desired_config_rev}).`); loadFleet(); }
}
$('btnRefreshFleet').onclick = loadFleet;

/* ==================== ADMIN 6: USERS & AUDIT LOG ==================== */
async function loadUsersAndAudit() {
  const [ur, ar] = await Promise.all([api('/api/admin/users'), api('/api/admin/audit?limit=120')]);
  if (ur.ok) {
    $('usersRows').innerHTML = (ur.data.users || []).map(u => `
      <tr>
        <td><b>${esc(u.username)}</b></td>
        <td>${esc(u.display_name)}</td>
        <td><span class="pill ${u.role === 'admin' ? 'pill-red' : 'pill-cyan'}">${esc(u.role)}</span></td>
        <td>${u.active ? 'Aktif' : 'Pasif'}</td>
        <td>${u.username !== 'admin' ? `<button class="btn btn-ghost btn-sm" onclick="delUser('${esc(u.username)}')">Sil</button>` : '—'}</td>
      </tr>
    `).join('');
  }
  if (ar.ok) {
    $('auditRows').innerHTML = (ar.data.entries || []).map(a => `
      <tr>
        <td style="white-space:nowrap;font-size:0.8rem">${esc(a.utc)}</td>
        <td><b>${esc(a.actor)}</b> <span style="color:var(--muted)">(${esc(a.role)})</span></td>
        <td><code>${esc(a.action)}</code></td>
        <td>${esc(a.summary)}</td>
      </tr>
    `).join('') || '<tr><td colspan="4" style="color:var(--muted)">Henüz işlem kaydı yok.</td></tr>';
  }
}
$('btnSaveUser').onclick = async () => {
  const r = await api('/api/admin/users', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: $('uName').value.trim(), display_name: $('uDisplay').value.trim(), role: $('uRole').value, password: $('uPass').value || null }),
  });
  if (r.ok) { $('uName').value = ''; $('uDisplay').value = ''; $('uPass').value = ''; toast('Kullanıcı kaydedildi.'); loadUsersAndAudit(); }
  else toast(r.data?.error || 'Kaydedilemedi.');
};
async function delUser(u) { await api(`/api/admin/users/${encodeURIComponent(u)}`, { method: 'DELETE' }); loadUsersAndAudit(); }
$('btnRefreshAudit').onclick = loadUsersAndAudit;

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
  $('fpsPill').textContent = st.too_slow
    ? 'Bilgisayar yetişemiyor, hırsızlık kaçabilir. Açık oyunu ya da ağır programı kapatın.'
    : `Görüntü ${Math.round(st.fps ?? 0)} kare/sn, yapay zekâ saniyede ${Math.round(st.analyze_fps ?? 0)} kez bakıyor`;
  $('fpsPill').style.color = st.too_slow ? 'var(--amber)' : '';
  if ($('lowLightPill')) {
    $('lowLightPill').style.display = st.low_light_active ? 'inline-flex' : 'none';
  }
  if (Array.isArray(st.camera_statuses)) {
    const prevKey = S.cameras.map(c => c.name + c.connected).join('|');
    const nextKey = st.camera_statuses.map(c => c.name + c.connected).join('|');
    S.cameras = st.camera_statuses;
    if (prevKey !== nextKey) renderCamButtons();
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
  if (!d.active && d.reason === 'expired') {
    html = `<div class="banner banner-error"><span>Lisans süresi ${fmtYmd(d.expires_ymd)} tarihinde doldu. Analiz durduruldu. Yeni lisans anahtarını kurulum sihirbazından girin.</span><a class="btn btn-sm" href="/setup">Lisans gir</a></div>`;
  } else if (!d.active) {
    html = '<div class="banner banner-error"><span>Etkin lisans yok. Analiz çalışmıyor.</span><a class="btn btn-sm" href="/setup">Lisans gir</a></div>';
  } else if (d.days_left !== null && d.days_left !== undefined && d.days_left <= 14) {
    html = `<div class="banner banner-warn"><span>Lisansın bitmesine ${d.days_left} gün kaldı (${fmtYmd(d.expires_ymd)}).</span><a class="btn btn-sm" href="/setup">Lisansı yenile</a></div>`;
  }
  box.innerHTML = html;
  box.style.display = html ? 'block' : 'none';
}
function fmtYmd(v) { v = String(v || ''); return v.length === 8 ? `${v.slice(6, 8)}.${v.slice(4, 6)}.${v.slice(0, 4)}` : v; }

loadLicenseBanner();
setInterval(loadLicenseBanner, 10 * 60 * 1000);
loadSettings();
refreshAdminSession();
connectWS();
