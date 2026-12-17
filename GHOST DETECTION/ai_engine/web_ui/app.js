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
  heatmapOn: false,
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

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  const ct = r.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    const j = await r.json();
    return { ok: r.ok, status: r.status, data: j };
  }
  return { ok: r.ok, status: r.status, data: null };
}

/* ==================== ACCESSIBILITY & NAVIGATION ==================== */
if (localStorage.getItem('ghost_large_text') === '1') {
  document.documentElement.classList.add('large-text');
  $('btnLargeText').setAttribute('aria-pressed', 'true');
}
$('btnLargeText').onclick = () => {
  const on = document.documentElement.classList.toggle('large-text');
  localStorage.setItem('ghost_large_text', on ? '1' : '0');
  $('btnLargeText').setAttribute('aria-pressed', on ? 'true' : 'false');
  toast(on ? 'Büyük yazı modu açıldı (A+)' : 'Standart yazı boyutuna dönüldü');
};

const TITLES = {
  live: 'Canlı İzleme',
  incidents: 'Olaylar ve İnceleme',
  health: 'Servis ve Kamera Sağlığı',
  reports: 'Performans Raporları ve Kalibrasyon',
  mobile: 'Uzaktan Mobil Erişim (4G/5G) ve Kurulum',
  admin: 'Yönetici Paneli',
};

function switchSection(sec) {
  document.querySelectorAll('.section').forEach(el => el.classList.toggle('active', el.id === 'sec-' + sec));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.sec === sec));
  $('pageTitle').textContent = TITLES[sec] || sec;
  if (sec === 'incidents') loadIncidents();
  if (sec === 'health') { loadHealth(); runDiagnostics(); }
  if (sec === 'reports') { loadPerformanceReport(); loadCalibrationProposal(); }
  if (sec === 'mobile') { loadMobilePanel(); loadBasicConfig(); }
  if (sec === 'admin') refreshAdminSession();
}

document.querySelectorAll('.nav-btn').forEach(b => {
  b.onclick = () => switchSection(b.dataset.sec);
});

document.addEventListener('keydown', e => {
  if (e.altKey && e.key >= '1' && e.key <= '6') {
    const order = ['live', 'incidents', 'health', 'reports', 'mobile', 'admin'];
    switchSection(order[Number(e.key) - 1]);
  }
});

/* ==================== LIVE FEED & POLYGON ROI DRAWING ==================== */
function renderCamButtons() {
  const box = $('camButtons');
  box.innerHTML = '';
  if (!S.cameras.length) return;
  const allBtn = document.createElement('button');
  allBtn.className = 'btn btn-sm' + (!S.activeCam ? ' btn-primary' : '');
  allBtn.textContent = S.cameras.length > 1 ? `Tümü (${S.cameras.length})` : S.cameras[0].name;
  allBtn.onclick = () => selectCamera('');
  box.appendChild(allBtn);

  if (S.cameras.length > 1) {
    S.cameras.forEach(c => {
      const b = document.createElement('button');
      b.className = 'btn btn-sm' + (S.activeCam === c.name ? ' btn-primary' : '');
      b.innerHTML = `<span class="sdot ${c.connected ? 'on' : 'off'}"></span>${esc(c.name)}`;
      b.onclick = () => selectCamera(c.name);
      box.appendChild(b);
    });
  }
}

function liveFeedUrl() {
  const cam = S.activeCam ? `camera=${encodeURIComponent(S.activeCam)}&` : '';
  return `/video_feed?${cam}_t=${Date.now()}`;
}

function armLivePicture() {
  const img = $('liveImg');
  if (!img || img.dataset.armed) return;
  img.dataset.armed = '1';
  img.onerror = () => {
    if (img.dataset.snap === '1') return;
    img.dataset.snap = '1';
    const paint = () => {
      const cam = S.activeCam ? `camera=${encodeURIComponent(S.activeCam)}&` : '';
      img.src = `/snapshot.jpg?${cam}_t=${Date.now()}`;
    };
    paint();
    setInterval(paint, 300);
  };
}

function selectCamera(name) {
  S.activeCam = name;
  const img = $('liveImg');
  if (img) img.src = liveFeedUrl();
  renderCamButtons();
}

/* ---- Live view mode: per-camera grid vs single, plus fullscreen enlarge ---- */
function camCols(n) { return n <= 1 ? 1 : n <= 4 ? 2 : n <= 9 ? 3 : 4; }

function setLiveView(mode) {
  // 'single' keeps the ROI-drawable one-camera stage; 'grid' shows every camera at once.
  const stage = $('liveStage'), gridEl = $('liveCamGrid');
  if (!stage || !gridEl) return;  // tolerate a cached-HTML/new-JS mismatch during an update
  S.liveView = mode;
  const single = mode !== 'grid';
  stage.style.display = single ? '' : 'none';
  gridEl.style.display = single ? 'none' : '';
  $('btnLiveGrid') && $('btnLiveGrid').classList.toggle('active', !single);
  $('btnLiveSingle') && $('btnLiveSingle').classList.toggle('active', single);
  // ROI drawing only makes sense on a single camera.
  ['btnDrawShelf', 'btnDrawCashier', 'btnDrawExclude', 'btnDrawRestricted', 'btnDrawLoiter', 'btnDrawPrivacy', 'btnClearShelf'].forEach(id => {
    const b = $(id); if (b) b.disabled = !single;
  });
  if (single) $('liveImg').src = S.activeCam ? `/video_feed?camera=${encodeURIComponent(S.activeCam)}&_t=${Date.now()}` : `/video_feed?_t=${Date.now()}`;
  else renderCamGrid();
}

function renderCamGrid() {
  const grid = $('liveCamGrid');
  if (!grid) return;
  const cams = S.cameras.length ? S.cameras : [{ name: 'Kamera 1', connected: true }];
  grid.style.setProperty('--cam-cols', camCols(cams.length));
  grid.innerHTML = cams.map(c => `
    <div class="cam-tile${c.connected === false ? ' offline' : ''}" data-cam="${esc(c.name)}" title="${esc(c.name)} — tek kamera görünümüne geç">
      <img alt="${esc(c.name)} canlı görüntü" src="/video_feed?camera=${encodeURIComponent(c.name)}&_t=${Date.now()}">
      <span class="cam-label"><span class="cam-dot"></span>${esc(c.name)}<span class="cam-fps" title="Bu kameranın saniyedeki analiz sayısı"></span></span>
      <span class="cam-expand"><svg class="ico" aria-hidden="true"><use href="#ic-expand"/></svg>Büyüt</span>
    </div>`).join('');
  grid.querySelectorAll('.cam-tile').forEach(t => {
    t.onclick = () => { selectCamera(t.dataset.cam); setLiveView('single'); };
  });
}

function toggleLiveFullscreen() {
  const card = $('liveCard');
  if (!card) return;
  const on = card.classList.toggle('live-card-full');
  document.body.classList.toggle('has-live-full', on);
  $('btnLiveFull').setAttribute('aria-pressed', on ? 'true' : 'false');
  $('btnLiveFull').innerHTML = on ? '<svg class="ico" aria-hidden="true"><use href="#ic-x"/></svg>Kapat' : '<svg class="ico" aria-hidden="true"><use href="#ic-expand"/></svg>Büyüt';
  // In fullscreen, default to the all-cameras grid so every camera is visible.
  if (on && S.cameras.length > 1) setLiveView('grid');
}

document.addEventListener('keydown', e => { const c = $('liveCard'); if (e.key === 'Escape' && c && c.classList.contains('live-card-full')) toggleLiveFullscreen(); });

function startDraw(kind) {
  S.drawKind = kind;
  S.drawPts = [];
  const cv = $('roiCanvas');
  cv.style.display = 'block';
  cv.width = $('liveStage').clientWidth;
  cv.height = $('liveStage').clientHeight;
  $('btnSaveRoi').style.display = 'inline-flex';
  $('btnCancelRoi').style.display = 'inline-flex';
  $('roiHint').style.display = 'block';
  redrawRoi();
}

function stopDraw() {
  S.drawKind = null;
  S.drawPts = [];
  $('roiCanvas').style.display = 'none';
  $('btnSaveRoi').style.display = 'none';
  $('btnCancelRoi').style.display = 'none';
  $('roiHint').style.display = 'none';
}

function redrawRoi() {
  const cv = $('roiCanvas');
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.drawPts.length) return;
  const color = { shelf: '#38bdf8', cashier: '#22c55e', restricted: '#f97316', loitering: '#a78bfa', privacy: '#94a3b8' }[S.drawKind] || '#ef4444';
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
const _on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
_on('btnLiveGrid', () => setLiveView('grid'));
_on('btnLiveSingle', () => setLiveView('single'));
_on('btnLiveFull', toggleLiveFullscreen);
$('btnDrawShelf').onclick = () => startDraw('shelf');
$('btnDrawCashier').onclick = () => startDraw('cashier');
$('btnDrawExclude').onclick = () => startDraw('exclude');
_on('btnDrawRestricted', () => startDraw('restricted'));
_on('btnDrawLoiter', () => startDraw('loitering'));
_on('btnDrawPrivacy', () => startDraw('privacy'));
$('btnCancelRoi').onclick = stopDraw;

$('btnSaveRoi').onclick = async () => {
  if (S.drawPts.length < 3) { toast('En az 3 köşe noktası işaretleyin.'); return; }
  const cam = S.activeCam || (S.cameras[0]?.name || 'Kamera 1');
  if (S.drawKind === 'shelf') {
    // Each drawn shelf run is added to the camera (wall shelves, an island, a display table ...).
    const r = await api('/shelf', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, points: S.drawPts, append: true }) });
    toast(`${cam}: raf alanı eklendi (toplam ${r?.data?.runs || 1}). Başka raf varsa yeniden "Raf Çiz".`);
  } else {
    const append = ['restricted', 'loitering', 'privacy'].includes(S.drawKind);
    await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind: S.drawKind, polygons: [S.drawPts], append }) });
    toast(`${cam} için bölge kaydedildi.`);
  }
  stopDraw();
};

$('btnClearShelf').onclick = async () => {
  const cam = S.activeCam || (S.cameras[0]?.name || 'Kamera 1');
  await api('/shelf/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam }) });
  for (const kind of ['exclude', 'cashier', 'restricted', 'loitering', 'privacy']) {
    await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind, polygons: [] }) });
  }
  toast(`${cam} bölge çizimleri temizlendi.`);
};

$('liveSensitivity').onchange = async () => {
  await api('/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sensitivity_tier: $('liveSensitivity').value }) });
  toast('Hassasiyet seviyesi güncellendi.');
};

$('btnToggleHeatmap').onclick = async () => {
  S.heatmapOn = !S.heatmapOn;
  await api('/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ heatmap_enabled: S.heatmapOn }) });
  $('btnToggleHeatmap').classList.toggle('btn-primary', S.heatmapOn);
  toast(S.heatmapOn ? 'Müşteri yoğunluk ısı haritası AÇIK' : 'Isı haritası KAPALI');
};

$('btnQuickTest').onclick = async () => {
  const r = await api('/test-alert', { method: 'POST' });
  if (r.ok) toast('Test uyarısı oluşturuldu ve bağlı telefonlara gönderildi.');
};

/* ==================== ALERTS & INCIDENT INSPECTOR ==================== */
function renderLiveAlerts() {
  const box = $('liveAlertsList');
  const pend = S.alerts.filter(a => a.status === 'pending').length;
  $('nbPending').style.display = pend > 0 ? 'inline-block' : 'none';
  $('nbPending').textContent = pend;

  if (!S.alerts.length) {
    box.innerHTML = '<div style="color:var(--muted);padding:14px">Henüz şüpheli hareket uyarısı yok. Sistem sessizce izliyor.</div>';
    return;
  }
  box.innerHTML = S.alerts.slice(0, 15).map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}" onclick="openIncident('${esc(a.id)}')">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <b>${esc(a.camera_name || 'Kamera')} • %${esc(a.confidence)}</b>
        <span style="font-size:0.78rem;color:var(--muted)">${esc(a.timestamp)}</span>
      </div>
      <div style="font-size:0.84rem;color:var(--text-soft);margin:4px 0">${esc(a.reason)}</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px">
        ${a.claimed_by ? `<span class="pill pill-green">${esc(a.claimed_by)}</span>` : `<button class="btn btn-primary btn-sm" onclick="event.stopPropagation();claimAlert('${esc(a.id)}')">Ben İlgileniyorum</button>`}
        <button class="btn btn-success btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','confirmed')"><svg class="ico" aria-hidden="true"><use href="#ic-check"/></svg>Onayla</button>
        <button class="btn btn-ghost btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','false_alarm','')"><svg class="ico" aria-hidden="true"><use href="#ic-x"/></svg>Yanlış</button>
      </div>
    </div>
  `).join('');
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
  const box = $('incidentsList');
  if (!S.alerts.length) {
    box.innerHTML = '<div style="color:var(--muted);padding:12px">Kayıtlı olay yok.</div>';
    return;
  }
  box.innerHTML = S.alerts.map(a => `
    <div class="alert-item ${esc(a.status || 'pending')} ${S.selectedAlertId === a.id ? 'selected' : ''}" onclick="renderInspector('${esc(a.id)}')">
      <div style="display:flex;justify-content:space-between;gap:8px">
        <b>${esc(a.case_id || a.id)} • ${esc(a.camera_name)}</b>
        <span class="pill ${a.status === 'caught' || a.status === 'confirmed' ? 'pill-green' : (a.status === 'false_alarm' ? '' : 'pill-red')}">${esc(a.status)}</span>
      </div>
      <div style="font-size:0.82rem;color:var(--muted);margin-top:3px">${esc(a.timestamp)} • Güven %${esc(a.confidence)}</div>
      ${a.claimed_by ? `<div style="font-size:0.8rem;color:var(--cyan);margin-top:3px">İlgilenen: ${esc(a.claimed_by)}</div>` : ''}
    </div>
  `).join('');
  if (S.selectedAlertId) renderInspector(S.selectedAlertId);
  else if (S.alerts[0]) renderInspector(S.alerts[0].id);
}

function renderInspector(alertId) {
  S.selectedAlertId = alertId;
  const a = S.alerts.find(x => x.id === alertId);
  if (!a) return;
  const tl = Array.isArray(a.signal_timeline) && a.signal_timeline.length ? a.signal_timeline : [
    { signal: 'Uyarı Kararı', score: a.confidence || 0, detail: a.reason || '' }
  ];
  const reasonOpts = S.faReasons.map(r => `<option value="${esc(r)}">${esc(r)}</option>`).join('');
  $('inspectorBody').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px">
      <div>
        <div style="font-size:1.05rem;font-weight:800">${esc(a.case_id || a.id)} — ${esc(a.camera_name)}</div>
        <div style="font-size:0.84rem;color:var(--muted)">${esc(a.timestamp)} • Güven: %${esc(a.confidence)} • Video: ${esc(a.video_status || 'hazır')}</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        ${a.case_id ? `<a class="btn btn-primary btn-sm" href="/api/cases/${encodeURIComponent(a.case_id)}/export.zip"><svg class="ico" aria-hidden="true"><use href="#ic-download"/></svg>Vaka Tutanak ZIP İndir</a>` : ''}
        <a class="btn btn-ghost btn-sm" href="/clips/${encodeURIComponent(a.id)}.mp4" download>MP4 indir</a>
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:14px">
      <div class="video-stage">
        <video id="incidentClip" controls playsinline preload="auto" src="/clips/${encodeURIComponent(a.id)}.mp4" poster="/media/alert/${encodeURIComponent(a.id)}/body.jpg"></video>
        <div id="incidentClipNote" style="font-size:0.82rem;color:var(--muted);padding:6px 8px">10 saniyelik olay kaydı</div>
      </div>
      <div class="video-stage">
        <img src="/media/alert/${encodeURIComponent(a.id)}/body.jpg" alt="Odak fotoğrafı">
      </div>
    </div>

    <div style="font-weight:800;margin-bottom:8px">Sinyal Zaman Çizelgesi (Bu Uyarı Neden Oluştu?)</div>
    ${tl.map(s => `
      <div class="timeline-step">
        <div style="flex:1">
          <div style="display:flex;justify-content:space-between;font-weight:700">
            <span>${esc(s.signal)}</span>
            <span style="color:var(--cyan)">${esc(s.score)}%</span>
          </div>
          <div style="font-size:0.83rem;color:var(--muted)">${esc(s.detail)}</div>
          <div class="timeline-bar"><div style="width:${Math.min(100, Math.max(4, Number(s.score) || 0))}%"></div></div>
        </div>
      </div>
    `).join('')}

    <div class="card" style="background:#0c1428;margin-top:14px">
      <div style="font-weight:800;margin-bottom:8px">Personel Kararı ve Kayıt</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
        <button class="btn btn-primary btn-sm" onclick="claimAlert('${esc(a.id)}')">Ben İlgileniyorum</button>
        <button class="btn btn-success btn-sm" onclick="sendFeedback('${esc(a.id)}','confirmed')"><svg class="ico" aria-hidden="true"><use href="#ic-check"/></svg>Olay Doğrulandı (Kanıtı Koru)</button>
        <button class="btn btn-ghost btn-sm" onclick="sendFeedback('${esc(a.id)}','keep_evidence')"><svg class="ico" aria-hidden="true"><use href="#ic-lock"/></svg>Kanıtı Sakla</button>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <select id="insFaReason" style="flex:1">${reasonOpts}</select>
        <button class="btn btn-danger btn-sm" onclick="sendFeedback('${esc(a.id)}','false_alarm',document.getElementById('insFaReason').value)"><svg class="ico" aria-hidden="true"><use href="#ic-x"/></svg>Yanlış Alarm İşaretle</button>
      </div>
    </div>
  `;
  const clip = $('incidentClip');
  const note = $('incidentClipNote');
  if (clip && note) {
    const tries = S.clipTries || (S.clipTries = {});
    clip.onerror = () => {
      const n = (tries[a.id] || 0) + 1;
      tries[a.id] = n;
      if (n <= 4 && (a.video_status === 'recording' || !a.video_status)) {
        note.textContent = '10 saniyelik kayıt hazırlanıyor…';
        setTimeout(() => { if (S.selectedAlertId === a.id) renderInspector(a.id); }, 1500);
      } else {
        note.textContent = 'Kayıt henüz oynatılamıyor. Fotoğraf sağda duruyor; listeyi yenileyin.';
      }
    };
    clip.onloadeddata = () => { note.textContent = '10 saniyelik olay kaydı'; tries[a.id] = 0; };
  }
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
    toast(verdict === 'false_alarm' ? 'Yanlış alarm kaydedildi (kalibrasyon önerisine eklendi).' : 'Vaka kararı kaydedildi.');
    loadIncidents();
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
    <div class="kpi"><div class="kpi-label">Yapay Zeka Hızı</div><div class="kpi-val">${h.model.preview_fps} FPS</div><div class="kpi-hint">Analiz: ${h.model.analyze_fps} FPS • ${h.model.latency_ms} ms</div></div>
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
      <td><button class="btn btn-sm" onclick="retryCam('${esc(c.name)}')"><svg class="ico" aria-hidden="true"><use href="#ic-refresh"/></svg>Tekrar Bağlan</button></td>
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
    <div class="kpi"><div class="kpi-label">Mağaza Kesinliği</div><div class="kpi-val">${st.precision_pct != null ? '%' + st.precision_pct : '—'}</div><div class="kpi-hint">Onaylı: ${st.confirmed || 0} • Yanlış: ${st.false_alarms || 0}</div></div>
    <div class="kpi"><div class="kpi-label">Bildirilen Kaçırılan Olay</div><div class="kpi-val">${st.missed_events || 0}</div><div class="kpi-hint">Personel bildirimi</div></div>
    <div class="kpi"><div class="kpi-label">Ort. Tespit Gecikmesi</div><div class="kpi-val">${st.avg_alert_latency_ms || 0} ms</div><div class="kpi-hint">Toplam kesinti: ${st.total_downtime_sec || 0} sn</div></div>
  `;
  renderHourChart();
  $('perfCamRows').innerHTML = (r.data.cameras || []).map(c => `
    <tr>
      <td><b>${esc(c.camera_name)}</b></td>
      <td>${c.total_alerts}</td>
      <td style="color:var(--green)">${c.confirmed}</td>
      <td style="color:var(--amber)">${c.false_alarms}</td>
      <td style="color:var(--red)">${c.missed_events}</td>
      <td>${c.precision_pct != null ? '%' + c.precision_pct : '—'}</td>
      <td>${c.downtime_sec} sn (${c.reconnect_count} kopma)</td>
      <td>${c.avg_alert_latency_ms} ms</td>
    </tr>
  `).join('') || '<tr><td colspan="8" style="color:var(--muted)">Henüz rapor verisi yok.</td></tr>';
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
          Mevcut Genel Eşik Farkı: <code>${p.current_global_offset}</code> → Önerilen: <code>${p.proposed_global_offset}</code>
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
      <td><button class="btn btn-ghost btn-sm" onclick="rollbackCalib('${esc(h.revision_id)}')"><svg class="ico" aria-hidden="true"><use href="#ic-back"/></svg>Geri Al</button></td>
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

/* ==================== MOBILE & REMOTE 4G/5G PANEL ==================== */
async function loadMobilePanel() {
  const r = await api('/api/devices');
  if (!r.ok) return;
  const d = r.data;
  const t = d.tunnel || {};
  S.mobileUrl = d.mobile_url || '';
  $('mobLinkBox').textContent = S.mobileUrl || '—';
  if (S.mobileUrl && window.drawQrCode) window.drawQrCode($('mobQrCanvas'), S.mobileUrl);

  const pill = $('mobTunnelPill');
  const topPill = $('remotePill');
  if (pill) { pill.className = 'pill pill-green'; pill.textContent = S.mobileUrl ? 'QR hazır' : 'QR bekleniyor'; }
  if (topPill) { topPill.className = 'pill pill-green'; topPill.textContent = 'Yerel QR'; }
  void t;

  $('pairedDevicesList').innerHTML = (d.devices || []).map(dev => `
    <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;background:#0c1428;border:1px solid var(--border);border-radius:10px;margin-bottom:6px">
      <div><b>${esc(dev.name)}</b> <span class="pill ${dev.online ? 'pill-green' : ''}">${dev.online ? 'Çevrimiçi' : 'Kayıtlı'}</span></div>
      <button class="btn btn-ghost btn-sm" onclick="removeDevice('${esc(dev.id)}')">Kaldır</button>
    </div>
  `).join('') || '<div style="color:var(--muted);font-size:0.86rem">Henüz eşleşmiş telefon yok.</div>';
}

async function removeDevice(id) {
  await api(`/api/devices/${encodeURIComponent(id)}`, { method: 'DELETE' });
  loadMobilePanel();
}
$('btnMobRotate').onclick = async () => {
  await api('/api/devices/rotate', { method: 'POST' });
  toast('QR eşleştirme kodu yenilendi.');
  loadMobilePanel();
};

async function loadBasicConfig() {
  const r = await api('/config');
  if (!r.ok) return;
  const c = r.data;
  $('cfgProfile').value = c.performance_profile || 'balanced';
  $('cfgRetention').value = c.retention_hours || 48;
  $('cfgFaceCrops').checked = !!c.save_face_crops;
  if ($('cfgNotifyFrom')) $('cfgNotifyFrom').value = c.notify_from || '09:00';
  if ($('cfgNotifyUntil')) $('cfgNotifyUntil').value = c.notify_until || '22:00';
  $('liveSensitivity').value = c.sensitivity_tier || 'medium';
  $('storeNamePill').textContent = c.store_name || 'Mağaza 1';
}

$('btnCfgAddCam').onclick = async () => {
  const src = $('cfgNewCamSrc').value.trim();
  const nm = $('cfgNewCamName').value.trim();
  if (!src) return;
  toast('Kamera test ediliyor (maks. 3 sn)…');
  const r = await api('/cameras/probe', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source: src, camera_name: nm, save_if_ok: true }) });
  if (r.ok && r.data.ok) { $('cfgNewCamSrc').value = ''; toast('Kamera eklendi ve canlı yayına alındı!'); }
  else toast(r.data?.error || 'Görüntü gelmedi.');
};

$('btnSaveBasicCfg').onclick = async () => {
  const r = await api('/config', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      performance_profile: $('cfgProfile').value,
      retention_hours: Number($('cfgRetention').value) || 48,
      save_face_crops: $('cfgFaceCrops').checked,
      notify_from: ($('cfgNotifyFrom') && $('cfgNotifyFrom').value) || '09:00',
      notify_until: ($('cfgNotifyUntil') && $('cfgNotifyUntil').value) || '22:00',
    }),
  });
  if (r.ok) toast('Ayarlar kaydedildi.');
};

/* ==================== ADMIN PANEL AUTH & SUB-TABS ==================== */
async function refreshAdminSession() {
  const r = await api('/api/auth/me');
  S.session = r.ok && r.data.authenticated ? r.data.session : null;
  const isAdmin = S.session && S.session.role === 'admin';
  const needBootstrap = r.ok && r.data.bootstrap_required && !S.session;
  const needChange = r.ok && r.data.password_change_required;
  $('adminBootstrapCard').style.display = needBootstrap ? 'block' : 'none';
  $('adminChangePassCard').style.display = needChange ? 'block' : 'none';
  if (needBootstrap) {
    const local = !!r.data.is_local;
    $('bootstrapSub').textContent = local
      ? 'Bu kurulumda henüz yönetici şifresi yok. En az 10 karakter, harf ve rakam içeren bir şifre seçin. Bu şifreyi kimseyle paylaşmayın.'
      : 'Yönetici şifresi henüz belirlenmemiş. Güvenlik nedeniyle ilk şifre yalnızca mağaza bilgisayarının kendisinden (http://localhost:8080) belirlenebilir.';
    $('btnBootstrap').disabled = !local;
  }
  $('adminLoginCard').style.display = (isAdmin || needBootstrap || needChange) ? 'none' : 'block';
  $('adminWorkspace').style.display = isAdmin ? 'block' : 'none';
  if (S.session) {
    $('authBadge').className = 'pill pill-green';
    $('authBadge').innerHTML = `<span class="dot"></span>${esc(S.session.display_name)} (${esc(S.session.role)})`;
  } else {
    $('authBadge').className = 'pill';
    $('authBadge').innerHTML = '<span class="dot"></span>Yerel Konsol';
  }
  if (isAdmin) {
    $('adminWelcome').textContent = `Hoş geldiniz, ${S.session.display_name} (${S.session.username})`;
    loadVideoLabSamples();
    loadMcamSamples();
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
  if (r.data.session.must_change) {
    toast('Devam etmek için şifrenizi değiştirin.');
  } else if (r.data.session.role !== 'admin') {
    toast('Personel oturumu açıldı. Yönetici araçları için admin hesabı gerekir.');
  } else {
    toast('Yönetici Paneli açıldı!');
  }
  refreshAdminSession();
};
$('loginPass').addEventListener('keydown', e => { if (e.key === 'Enter') $('btnAdminLogin').click(); });

$('btnBootstrap').onclick = async () => {
  $('bootErr').textContent = '';
  if ($('bootPass1').value !== $('bootPass2').value) { $('bootErr').textContent = 'Şifreler aynı değil.'; return; }
  const r = await api('/api/auth/bootstrap', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password: $('bootPass1').value }),
  });
  if (!r.ok || !r.data.ok) { $('bootErr').textContent = r.data?.error || 'Şifre kaydedilemedi.'; return; }
  $('bootPass1').value = ''; $('bootPass2').value = '';
  toast('Yönetici şifresi kaydedildi.');
  refreshAdminSession();
};

$('btnChangePass').onclick = async () => {
  $('cpErr').textContent = '';
  if ($('cpNew1').value !== $('cpNew2').value) { $('cpErr').textContent = 'Yeni şifreler aynı değil.'; return; }
  const r = await api('/api/auth/change-password', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ old_password: $('cpOld').value, new_password: $('cpNew1').value }),
  });
  if (!r.ok || !r.data.ok) { $('cpErr').textContent = r.data?.error || 'Şifre değiştirilemedi.'; return; }
  $('cpOld').value = ''; $('cpNew1').value = ''; $('cpNew2').value = '';
  toast('Şifreniz değiştirildi.');
  refreshAdminSession();
};

$('btnAdminLogout').onclick = async () => {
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

/* ==================== ADMIN 1: LIVE VIDEO THEFT TEST LAB ==================== */
async function loadVideoLabSamples() {
  const r = await api('/api/admin/video-lab/samples');
  if (!r.ok) return;
  const sel = $('vlabSample');
  sel.innerHTML = '<option value="">— Hazır örnek seçin (isteğe bağlı) —</option>' +
    (r.data.samples || []).map(s => `<option value="${esc(s.path)}">${esc(s.name)}</option>`).join('');
}

function beginVlabJob(job) {
  S.vlabJobId = job.job_id;
  $('vlabEmpty').style.display = 'none';
  $('vlabImg').style.display = 'block';
  $('vlabImg').src = `/api/admin/video-lab/${encodeURIComponent(S.vlabJobId)}/stream?_t=${Date.now()}`;
  $('btnVlabStop').style.display = 'inline-flex';
  $('vlabResultBanner').innerHTML = '';
  $('vlabAlertsGrid').innerHTML = '';
  pollVlab();
}

$('btnVlabScan').onclick = async () => {
  $('btnVlabScan').disabled = true;
  toast('Kameralar aranıyor…');
  try {
    const r = await api('/api/admin/video-lab/cameras/scan', { method: 'POST' });
    if (!r.ok) { toast(r.data?.error || 'Kamera taraması yapılamadı'); return; }
    const saved = r.data.saved || [];
    const usb = r.data.usb || [];
    const net = r.data.network || [];
    const savedOpts = [];
    saved.forEach(c => {
      if (/^\d+$/.test(String(c.source)) || String(c.source).startsWith('rtsp://')) {
        savedOpts.push(`<option value="${esc(c.source)}">${esc(c.name)}</option>`);
      }
    });
    usb.forEach(c => savedOpts.push(`<option value="${esc(c.source)}">${esc(c.name)} (bilgisayar)</option>`));
    $('vlabSavedCam').innerHTML = '<option value="">— Kayıtlı kamera seçin —</option>' + savedOpts.join('');
    $('vlabNetCam').innerHTML = '<option value="">— Kayıt cihazı seçin —</option>' + net.map(d =>
      `<option value="${esc(d.ip)}" data-port="${esc(d.port || 554)}" data-brand="${esc(d.brand || '')}">${esc(d.ip)} · ${esc(d.brand || 'Kayıt')}</option>`
    ).join('');
    toast(`${savedOpts.length} kamera, ${net.length} kayıt cihazı bulundu.`);
  } finally {
    $('btnVlabScan').disabled = false;
  }
};

$('btnVlabChannels').onclick = async () => {
  const sel = $('vlabNetCam');
  const opt = sel.options[sel.selectedIndex];
  if (!sel.value) { toast('Önce bir kayıt cihazı seçin.'); return; }
  const brandGuess = (opt.dataset.brand || '').toLowerCase();
  if (brandGuess.includes('dahua')) $('vlabCamBrand').value = 'Dahua';
  else if (brandGuess.includes('uniview')) $('vlabCamBrand').value = 'Uniview';
  else if (brandGuess.includes('xmeye')) $('vlabCamBrand').value = 'XMeye';
  else if (brandGuess.includes('hik')) $('vlabCamBrand').value = 'Hikvision';
  $('btnVlabChannels').disabled = true;
  toast('Kanallar deneniyor…');
  try {
    const r = await api('/api/admin/video-lab/cameras/channels', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ip: sel.value,
        port: Number(opt.dataset.port) || 554,
        brand: $('vlabCamBrand').value,
        username: $('vlabCamUser').value.trim() || 'admin',
        password: $('vlabCamPass').value,
        max_channels: 8,
      }),
    });
    if (!r.ok) { toast(r.data?.error || 'Kanallar alınamadı'); return; }
    const ch = r.data.channels || [];
    $('vlabChannel').innerHTML = '<option value="">— Kanal seçin —</option>' + ch.map(c =>
      `<option value="${esc(c.active_url)}">${esc(c.name)} · ${c.width}x${c.height}</option>`
    ).join('');
    toast(ch.length ? `${ch.length} kanal hazır.` : 'Görüntü veren kanal bulunamadı. Marka veya şifreyi kontrol edin.');
  } finally {
    $('btnVlabChannels').disabled = false;
  }
};

$('btnVlabCamStart').onclick = async () => {
  const saved = $('vlabSavedCam').value;
  const channel = $('vlabChannel').value;
  const stream = channel || saved;
  if (!stream) { toast('Bir kamera veya kanal seçin.'); return; }
  const name = channel
    ? ($('vlabChannel').options[$('vlabChannel').selectedIndex].textContent || 'Kanal')
    : ($('vlabSavedCam').options[$('vlabSavedCam').selectedIndex].textContent || 'Kamera');
  $('btnVlabCamStart').disabled = true;
  try {
    const r = await api('/api/admin/video-lab/cameras/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stream_url: stream, name, sensitivity: Number($('vlabSens').value) || 0.65 }),
    });
    if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Kamera testi başlatılamadı'); return; }
    beginVlabJob(r.data.job);
  } finally {
    $('btnVlabCamStart').disabled = false;
  }
};

$('btnVlabStart').onclick = async () => {
  const f = $('vlabFile').files[0];
  const sp = $('vlabSample').value;
  if (!f && !sp) { toast('Lütfen bir video seçin veya örnek video belirleyin.'); return; }
  const fd = new FormData();
  if (f) fd.append('file', f);
  else fd.append('sample_path', sp);
  fd.append('playback_speed', $('vlabSpeed').value);
  fd.append('sensitivity', $('vlabSens').value);

  $('btnVlabStart').disabled = true;
  $('vlabBadge').className = 'pill pill-cyan'; $('vlabBadge').textContent = 'Başlatılıyor…';
  try {
    const r = await api('/api/admin/video-lab/start', { method: 'POST', body: fd });
    if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Video testi başlatılamadı'); return; }
    beginVlabJob(r.data.job);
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
        <b>${a.video_sec}. saniye • %${a.confidence}</b>
        <div style="font-size:0.8rem;color:var(--muted)">${esc(a.reason)}</div>
      </div>
    `).join('');

    if (['completed', 'stopped', 'error'].includes(j.status)) {
      clearInterval(S.vlabTimer);
      $('btnVlabStop').style.display = 'none';
      if (j.status === 'error') {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-error">Hata: ${esc(j.error)}</div>`;
      } else if (j.detected_theft) {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-error">SONUÇ: Video içinde <b>${j.alert_count} şüpheli gizleme/hırsızlık anı</b> tespit edildi (Maks. skor: %${j.max_conf_seen}).</div>`;
      } else {
        $('vlabResultBanner').innerHTML = `<div class="banner banner-ok">SONUÇ: Video tamamlandı — şüpheli gizleme uyarısı tetiklenmedi (Maks. skor: %${j.max_conf_seen}).</div>`;
      }
    }
  }, 550);
}

/* ==================== ADMIN 1b: MULTI-CAMERA TEST (1-8 windows) ==================== */
const MCAM = { samples: [], timer: null, sessionId: '', running: false };

function mcamCols(n) { return n <= 1 ? 1 : n <= 4 ? 2 : n <= 6 ? 3 : 4; }

function mcamSampleOptions() {
  return '<option value="">— Hazır örnek seç —</option>' +
    MCAM.samples.map(s => `<option value="${esc(s.path)}">${esc(s.name)}</option>`).join('');
}

/* Picker windows: one file input + one sample list per window (kept when the count changes). */
function mcamBuildPickers() {
  if (MCAM.running) return;
  const n = parseInt($('mcamCount').value, 10) || 1;
  const grid = $('mcamGrid');
  const prev = {};
  grid.querySelectorAll('.mcam-win').forEach(w => {
    const i = w.dataset.idx;
    prev[i] = { sample: w.querySelector('select')?.value || '', file: w.querySelector('input[type=file]') };
  });
  grid.style.setProperty('--mcam-cols', mcamCols(n));
  grid.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const w = document.createElement('div');
    w.className = 'mcam-win';
    w.dataset.idx = String(i);
    w.innerHTML = `
      <div class="mcam-head"><b>Test Kamera ${i + 1}</b><span class="mcam-file">video seçin</span></div>
      <div class="mcam-view"><div class="mcam-pick">
        <input class="input" type="file" accept="video/*" aria-label="Kamera ${i + 1} videosu">
        <select aria-label="Kamera ${i + 1} hazır örnek">${mcamSampleOptions()}</select>
      </div></div>`;
    const p = prev[String(i)];
    const sel = w.querySelector('select');
    if (p) {
      sel.value = p.sample;
      if (p.file && p.file.files.length) w.querySelector('.mcam-pick').replaceChild(p.file, w.querySelector('input[type=file]'));
    }
    const fileIn = w.querySelector('input[type=file]');
    const label = () => {
      const f = fileIn.files[0];
      w.querySelector('.mcam-file').textContent = f ? f.name : (sel.value ? sel.options[sel.selectedIndex].text.split('— ').pop() : 'video seçin');
    };
    fileIn.onchange = () => { if (fileIn.files.length) sel.value = ''; label(); };
    sel.onchange = () => { if (sel.value) fileIn.value = ''; label(); };
    label();
    grid.appendChild(w);
  }
}

async function loadMcamSamples() {
  const r = await api('/api/admin/video-lab/samples');
  MCAM.samples = (r.ok && r.data.samples) ? r.data.samples : [];
  mcamBuildPickers();
  const s = await api('/api/admin/video-lab/multi/status');
  if (s.ok && s.data.session && ['starting', 'running'].includes(s.data.session.status)) mcamShowRunning(s.data.session);
}

$('mcamCount').onchange = mcamBuildPickers;

$('btnMcamFillSamples').onclick = () => {
  if (!MCAM.samples.length) { toast('Hazır örnek video bulunamadı.'); return; }
  // Alternate theft and normal clips so the test shows both alarms and quiet cameras.
  const theft = MCAM.samples.filter(s => s.category !== 'normal');
  const normal = MCAM.samples.filter(s => s.category === 'normal');
  const order = [];
  for (let i = 0; i < Math.max(theft.length, normal.length); i++) {
    if (theft[i]) order.push(theft[i]);
    if (normal[i]) order.push(normal[i]);
  }
  let k = 0;
  $('mcamGrid').querySelectorAll('.mcam-win').forEach(w => {
    const sel = w.querySelector('select');
    const fileIn = w.querySelector('input[type=file]');
    if (!sel || fileIn.files.length || sel.value) return;
    sel.value = order[k % order.length].path;
    k += 1;
    sel.onchange();
  });
};

$('btnMcamStart').onclick = async () => {
  const wins = [...$('mcamGrid').querySelectorAll('.mcam-win')];
  const fd = new FormData();
  fd.append('count', String(wins.length));
  fd.append('sensitivity', $('mcamSens').value);
  for (const [i, w] of wins.entries()) {
    const f = w.querySelector('input[type=file]')?.files[0];
    const sp = w.querySelector('select')?.value;
    if (f) fd.append(`file_${i}`, f);
    else if (sp) fd.append(`sample_${i}`, sp);
    else { toast(`Kamera ${i + 1} için video seçin.`); return; }
  }
  $('btnMcamStart').disabled = true;
  $('mcamBadge').className = 'pill pill-cyan'; $('mcamBadge').textContent = 'Başlatılıyor…';
  try {
    const r = await api('/api/admin/video-lab/multi/start', { method: 'POST', body: fd });
    if (!r.ok || !r.data.ok) { toast(r.data?.error || 'Çoklu kamera testi başlatılamadı'); $('mcamBadge').className = 'pill'; $('mcamBadge').textContent = 'Hazır'; return; }
    mcamShowRunning(r.data.session);
  } finally {
    $('btnMcamStart').disabled = false;
  }
};

$('btnMcamStop').onclick = async () => {
  await api('/api/admin/video-lab/multi/stop', { method: 'POST' });
  toast('Çoklu kamera testi durduruldu.');
};

/* Running: every window becomes a live view of its camera. */
function mcamShowRunning(sess) {
  MCAM.running = true;
  MCAM.sessionId = sess.session_id;
  const grid = $('mcamGrid');
  grid.style.setProperty('--mcam-cols', mcamCols(sess.camera_count));
  grid.innerHTML = (sess.cameras || []).map(c => `
    <div class="mcam-win" data-idx="${c.index}">
      <div class="mcam-head"><b>${esc(c.camera)}</b><span class="mcam-file">${esc(c.filename)}</span></div>
      <div class="mcam-view"><img alt="${esc(c.camera)} canlı görüntü"></div>
      <div class="mcam-bar"><div></div></div>
      <div class="mcam-foot"><span class="mcam-persons">0 kişi</span><span class="mcam-loop"></span><span class="mcam-alarms"></span></div>
    </div>`).join('');
  $('mcamAlerts').innerHTML = '';
  $('btnMcamStop').style.display = 'inline-flex';
  $('btnMcamStart').style.display = 'none';
  $('btnMcamFillSamples').style.display = 'none';
  $('mcamCount').value = String(sess.camera_count);
  $('mcamCount').disabled = true;
  grid.querySelectorAll('.mcam-win').forEach(w => mcamFrameLoop(w.querySelector('img'), w.dataset.idx, sess.session_id));
  mcamPoll();
}

/* Each window fetches its next frame only after the last one arrived: short requests, so 8 windows
   never hold the browser's 6 connections per server the way 8 open MJPEG streams would. */
async function mcamFrameLoop(img, idx, sid) {
  let seq = -1;
  let prevUrl = '';
  while (MCAM.running && MCAM.sessionId === sid && img.isConnected) {
    try {
      const r = await fetch(`/api/admin/video-lab/multi/cam/${idx}/frame.jpg?after=${seq}`, { cache: 'no-store', credentials: 'same-origin' });
      if (r.status === 200) {
        seq = parseInt(r.headers.get('X-Frame-Seq') || '-1', 10);
        const url = URL.createObjectURL(await r.blob());
        img.src = url;
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        prevUrl = url;
        await new Promise(res => setTimeout(res, 60));
      } else {
        await new Promise(res => setTimeout(res, 500));
      }
    } catch (e) {
      await new Promise(res => setTimeout(res, 1000));
    }
  }
}

function mcamReset() {
  MCAM.running = false;
  clearInterval(MCAM.timer);
  $('btnMcamStop').style.display = 'none';
  $('btnMcamStart').style.display = 'inline-flex';
  $('btnMcamFillSamples').style.display = 'inline-flex';
  $('mcamCount').disabled = false;
  mcamBuildPickers();
}

function mcamPoll() {
  clearInterval(MCAM.timer);
  MCAM.timer = setInterval(async () => {
    const r = await api('/api/admin/video-lab/multi/status');
    if (!r.ok || !r.data.session) return;
    const s = r.data.session;
    if (s.session_id !== MCAM.sessionId) return;
    $('mcamStats').textContent = s.model_loaded
      ? `${s.camera_count} kamera • ${Math.round(s.elapsed_sec)} sn • görüntü ${s.display_fps} fps • analiz ${s.analyze_fps}/sn (tüm kameralar toplamı) • ${s.alert_count} alarm`
      : 'Yapay zekâ modeli yükleniyor…';
    if (s.alert_count > 0) { $('mcamBadge').className = 'pill pill-red'; $('mcamBadge').textContent = `${s.alert_count} Alarm`; }
    else if (s.status === 'running') { $('mcamBadge').className = 'pill pill-cyan'; $('mcamBadge').textContent = 'Canlı İzleniyor…'; }
    for (const c of s.cameras || []) {
      const w = $('mcamGrid').querySelector(`.mcam-win[data-idx="${c.index}"]`);
      if (!w) continue;
      w.classList.toggle('alarm', c.alerts > 0);
      w.querySelector('.mcam-persons').textContent = `${c.persons} kişi`;
      w.querySelector('.mcam-loop').textContent = c.loop > 1 ? `${c.loop}. tur` : '';
      w.querySelector('.mcam-alarms').textContent = c.alerts > 0 ? `${c.alerts} alarm` : '';
      w.querySelector('.mcam-bar > div').style.width = `${c.progress_pct}%`;
    }
    $('mcamAlerts').innerHTML = (s.alerts || []).slice().reverse().map(a => `
      <div class="alert-item pending">
        ${a.snapshot_base64 ? `<img src="data:image/jpeg;base64,${a.snapshot_base64}" style="width:100%;height:120px;object-fit:cover;border-radius:8px;margin-bottom:6px">` : ''}
        <b>${esc(a.camera)} • ${a.elapsed_sec}. sn • %${a.confidence}</b>
        <div style="font-size:0.8rem;color:var(--muted)">${esc(a.reason)}</div>
      </div>`).join('');
    if (['stopped', 'error'].includes(s.status)) {
      if (s.status === 'error') toast(`Çoklu kamera testi hatası: ${s.error}`);
      $('mcamBadge').className = 'pill pill-green';
      $('mcamBadge').textContent = s.alert_count ? `Durdu • ${s.alert_count} alarm` : 'Durdu';
      mcamReset();
    }
  }, 1000);
}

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
  toast('Doğrulanmış yedek indirildi!');
  loadBackups();
};

$('btnRestoreBackup').onclick = async () => {
  const f = $('restoreFile').files[0];
  if (!f) { toast('Lütfen bir .zip yedek dosyası seçin.'); return; }
  const fd = new FormData();
  fd.append('file', f);
  const r = await api('/api/admin/backups/restore', { method: 'POST', body: fd });
  const d = r.data || {};
  $('restoreResultBox').innerHTML = d.ok
    ? `<div class="banner banner-ok">Geri yükleme doğrulandı! ${d.restored_count} dosya geri yüklendi (Veritabanı vaka sayısı: ${d.post_restore_verification?.alerts_count ?? 0}). Önceki güvenlik yedeği: ${esc(d.safety_backup)}</div>`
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
      <td><button class="btn btn-warn btn-sm" onclick="rollbackUpdate('${esc(s.snapshot_id)}')"><svg class="ico" aria-hidden="true"><use href="#ic-back"/></svg>Bu Sürüme Dön</button></td>
    </tr>
  `).join('') || '<tr><td colspan="6" style="color:var(--muted)">Henüz anlık görüntü yok.</td></tr>';
}
$('btnTakeSnap').onclick = async () => { await api('/api/admin/updates/snapshot', { method: 'POST' }); toast('Çalışan sürüm anlık görüntüsü alındı.'); loadUpdates(); };
async function rollbackUpdate(sid) {
  const r = await api('/api/admin/updates/rollback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ snapshot_id: sid }) });
  toast(r.ok ? 'Önceki sürüme geri dönüldü!' : (r.data?.error || 'Geri alma başarısız'));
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
  if (r.ok) { $('flStoreId').value = ''; $('flStoreName').value = ''; toast('Mağaza filoya eklendi.'); loadFleet(); }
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
function renderHourChart() {
  const box = $('hourChart');
  if (!box) return;
  const hours = Array(24).fill(0);
  (S.alerts || []).forEach(a => {
    const m = String(a.timestamp || '').match(/(\d{1,2}):/);
    if (m) hours[Number(m[1]) % 24] += 1;
  });
  const max = Math.max(1, ...hours);
  const confirmed = (S.alerts || []).filter(a => a.status === 'confirmed' || a.status === 'caught').length;
  box.innerHTML = hours.map((n, h) => `<div title="${h}:00 • ${n}" style="flex:1;min-width:6px;background:${n ? '#38bdf8' : '#1e293b'};height:${Math.max(4, Math.round(n / max * 72))}px;border-radius:3px 3px 0 0"></div>`).join('');
  const hint = $('hourChartHint');
  if (hint) hint.textContent = `Kayıtlı ${S.alerts.length} hareket, ${confirmed} tanesi ekip tarafından doğrulandı.`;
}

function enterFocusMode(a) {
  document.body.classList.add('focus-live');
  switchSection('live');
  const exit = $('btnExitFocus');
  if (exit) exit.style.display = 'inline-flex';
  const quiet = $('liveQuietStatus');
  if (quiet) quiet.textContent = `${a.camera_name || 'Kamera'}: ${a.reason || 'Şüpheli hareket'}`;
  if (a.camera_name) selectCamera(a.camera_name);
  const stage = $('liveStage');
  if (stage && stage.requestFullscreen) {
    stage.requestFullscreen().catch(() => {});
  }
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.frequency.value = 880;
    gain.gain.value = 0.04;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    setTimeout(() => { osc.stop(); ctx.close(); }, 260);
  } catch (e) { /* sound is optional */ }
}

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/alerts`);
  ws.onopen = () => {
    $('enginePill').className = 'pill pill-green';
    $('enginePill').innerHTML = '<span class="dot"></span>Motor Bağlı';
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
      renderHourChart();
      enterFocusMode(msg.data);
      toast(`${msg.data.camera_name}: ${msg.data.reason}`);
    } else if (msg.type === 'devices') {
      loadMobilePanel();
    } else if (msg.type === 'claim' || msg.type === 'feedback') {
      loadIncidents();
      renderLiveAlerts();
    }
  };
  ws.onclose = () => {
    $('enginePill').className = 'pill pill-red';
    $('enginePill').innerHTML = '<span class="dot"></span>Motor Bağlantısı Koptu';
    $('globalBanner').style.display = 'block';
    $('globalBanner').innerHTML = '<div class="banner banner-error"><span>Yapay zeka motoru bağlantısı kesildi; otomatik yeniden bağlanılıyor…</span><button class="btn btn-sm" onclick="connectWS()">Yeniden Dene</button></div>';
    setTimeout(connectWS, 2500);
  };
}

function updateStats(st) {
  if (st.version) $('sbVersion').textContent = `v${st.version} • Yerel + 4G/5G`;
  $('fpsPill').textContent = `Önizleme: ${st.fps ?? 0} FPS • Analiz: ${st.analyze_fps ?? 0} FPS`;
  if (Array.isArray(st.camera_statuses)) {
    const prevKey = S.cameras.map(c => c.name + c.connected).join('|');
    const nextKey = st.camera_statuses.map(c => c.name + c.connected).join('|');
    S.cameras = st.camera_statuses;
    if (prevKey !== nextKey) {
      renderCamButtons();
      // First time we learn there are several cameras, default the live view to the grid.
      if (!S._liveViewInit && S.cameras.length > 1) { S._liveViewInit = true; setLiveView('grid'); }
      else if (S.liveView === 'grid') renderCamGrid();
    }
    // Mark tiles whose camera currently has an active alarm.
    const gridEl = $('liveCamGrid');
    if (gridEl && S.liveView === 'grid' && Array.isArray(st.camera_statuses)) {
      const alarmed = new Set(st.camera_statuses.filter(c => c.alarm_active).map(c => c.name));
      gridEl.querySelectorAll('.cam-tile').forEach(t => t.classList.toggle('alarm', alarmed.has(t.dataset.cam)));
      // Each camera's own analysis rate: shows at a glance that every camera is watched equally.
      const rate = new Map(st.camera_statuses.map(c => [c.name, c.analyze_fps]));
      gridEl.querySelectorAll('.cam-tile').forEach(t => {
        const f = t.querySelector('.cam-fps'), v = rate.get(t.dataset.cam);
        if (f) f.textContent = (v != null && v > 0) ? `${Number(v).toFixed(1)} analiz/sn` : '';
      });
    }
  }
}

loadBasicConfig();
loadMobilePanel();
refreshAdminSession();
armLivePicture();
if ($('btnExitFocus')) $('btnExitFocus').onclick = () => {
  document.body.classList.remove('focus-live');
  $('btnExitFocus').style.display = 'none';
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
};
connectWS();
