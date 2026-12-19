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
  toast(on ? 'Büyük yazı modu açıldı.' : 'Standart yazı boyutu etkin.');
};

const TITLES = {
  live: 'Canlı izleme',
  incidents: 'Olaylar',
  health: 'Sistem durumu',
  reports: 'Raporlar',
  mobile: 'Telegram & Ayarlar',
  admin: 'Yönetim',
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
      b.innerHTML = `${c.connected ? '[AKTİF] ' : '[PASİF] '}${esc(c.name)}`;
      b.onclick = () => selectCamera(c.name);
      box.appendChild(b);
    });
  }
}

function selectCamera(name) {
  S.activeCam = name;
  $('liveImg').src = name ? `/video_feed?camera=${encodeURIComponent(name)}&_t=${Date.now()}` : `/video_feed?_t=${Date.now()}`;
  renderCamButtons();
}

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
$('btnDrawShelf').onclick = () => startDraw('shelf');
$('btnDrawCashier').onclick = () => startDraw('cashier');
$('btnDrawExclude').onclick = () => startDraw('exclude');
$('btnDrawExit').onclick = () => startDraw('exit');
$('btnCancelRoi').onclick = stopDraw;

$('btnSaveRoi').onclick = async () => {
  if (S.drawPts.length < 3) { toast('En az 3 köşe noktası işaretleyin.'); return; }
  const cam = S.activeCam || (S.cameras[0]?.name || 'Kamera 1');
  if (S.drawKind === 'shelf') {
    await api('/shelf', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, points: S.drawPts }) });
  } else {
    await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind: S.drawKind, polygons: [S.drawPts] }) });
  }
  toast(`${cam} için bölge kaydedildi.`);
  stopDraw();
};

$('btnClearShelf').onclick = async () => {
  const cam = S.activeCam || (S.cameras[0]?.name || 'Kamera 1');
  await api('/shelf/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam }) });
  await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind: 'exclude', polygons: [] }) });
  await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind: 'cashier', polygons: [] }) });
  await api('/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_name: cam, kind: 'exit', polygons: [] }) });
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
  toast(S.heatmapOn ? 'Isı haritası açıldı.' : 'Isı haritası kapatıldı.');
};

$('btnQuickTest').onclick = async () => {
  const r = await api('/test-alert', { method: 'POST' });
  if (r.ok) toast('Test uyarısı oluşturuldu ve bağlı telefonlara gönderildi.');
};

/* ==================== ALERTS & INCIDENT INSPECTOR ==================== */
function renderLiveAlerts() {
  const box = $('liveAlertsList');
  const pend = S.alerts.filter(a => a.status === 'pending' && a.level !== 'suspect').length;
  $('nbPending').style.display = pend > 0 ? 'inline-block' : 'none';
  document.body.classList.toggle('has-alert', pend > 0);
  $('nbPending').textContent = pend;

  if (!S.alerts.length) {
    box.innerHTML = '<div style="color:var(--muted);padding:14px">Uyarı yok. İzleme sürüyor.</div>';
    return;
  }
  box.innerHTML = S.alerts.slice(0, 15).map(a => `
    <div class="alert-item ${esc(a.status || 'pending')}${a.level === 'suspect' ? ' suspect' : ''}" onclick="openIncident('${esc(a.id)}')">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <b>${esc(a.camera_name || 'Kamera')} • %${esc(a.confidence)}</b>
        ${levelPill(a)}
        <span style="font-size:0.78rem;color:var(--muted)">${esc(a.timestamp)}</span>
      </div>
      <div style="font-size:0.84rem;color:var(--text-soft);margin:4px 0">${esc(a.reason)}</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px">
        ${a.claimed_by ? `<span class="pill pill-green">${esc(a.claimed_by)}</span>` : `<button class="btn btn-primary btn-sm" onclick="event.stopPropagation();claimAlert('${esc(a.id)}')">Ben İlgileniyorum</button>`}
        <button class="btn btn-success btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','confirmed')">Onayla</button>
        <button class="btn btn-ghost btn-sm" onclick="event.stopPropagation();sendFeedback('${esc(a.id)}','false_alarm','')">Yanlış</button>
      </div>
    </div>
  `).join('');
}

// 'alarm' = several cues agree (phone push); 'suspect' = single cue, panel only.
function levelPill(a) {
  return a.level === 'suspect'
    ? '<span class="pill pill-amber">Şüpheli hareket</span>'
    : '<span class="pill pill-red">Hırsızlık alarmı</span>';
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
      <div style="display:flex;gap:6px;flex-wrap:wrap"><a class="btn btn-primary btn-sm" href="${a.case_id ? `/api/cases/${encodeURIComponent(a.case_id)}/export.zip` : `/alerts/${encodeURIComponent(a.id)}/export.zip`}">Resmi Kanıt &amp; Tutanak ZIP</a>${a.case_id ? `<a class="btn btn-ghost btn-sm" target="_blank" rel="noopener" href="/api/cases/${encodeURIComponent(a.case_id)}/report">Polis Tutanağı (PDF)</a>` : ''}</div>
    </div>

    <div class="grid-2" style="margin-bottom:14px">
      <div class="video-stage">
        <video controls preload="metadata" src="/clips/${encodeURIComponent(a.id)}.mp4" poster="/media/alert/${encodeURIComponent(a.id)}/body.jpg"></video>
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
        <button class="btn btn-success btn-sm" onclick="sendFeedback('${esc(a.id)}','confirmed')">Olay Doğrulandı (Kanıtı Koru)</button>
        <button class="btn btn-ghost btn-sm" onclick="sendFeedback('${esc(a.id)}','keep_evidence')">Kanıtı Sakla</button>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <select id="insFaReason" style="flex:1">${reasonOpts}</select>
        <button class="btn btn-danger btn-sm" onclick="sendFeedback('${esc(a.id)}','false_alarm',document.getElementById('insFaReason').value)">Yanlış Alarm İşaretle</button>
      </div>
    </div>
  `;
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

/* ==================== TELEGRAM COMMAND CENTER & SETTINGS ==================== */
async function loadMobilePanel() {
  const [stRes, cfgRes] = await Promise.all([api('/api/telegram/status'), api('/config')]);
  const st = stRes.ok ? (stRes.data || {}) : {};
  const cfg = cfgRes.ok ? (cfgRes.data || {}) : {};

  if ($('tgPanelChatId') && cfg.telegram_chat_id && !$('tgPanelChatId').value) {
    $('tgPanelChatId').value = cfg.telegram_chat_id;
  }
  const pill = $('tgPanelPill');
  const topPill = $('tgStatusPill');
  const remMin = Math.max(1, Math.ceil((st.mute_remaining_sec || 0) / 60));

  if (st.configured && st.muted) {
    if (pill) { pill.className = 'pill pill-amber'; pill.textContent = `Sessizde (${remMin} dk kaldı)`; }
    if (topPill) { topPill.className = 'pill pill-amber'; topPill.textContent = `Telegram: sessizde (${remMin} dk)`; }
    if ($('btnTgUnmute')) $('btnTgUnmute').style.display = 'inline-flex';
  } else if (st.configured) {
    if (pill) { pill.className = 'pill pill-green'; pill.textContent = 'Telegram bağlı ve aktif'; }
    if (topPill) { topPill.className = 'pill pill-green'; topPill.textContent = 'Telegram bağlı'; }
    if ($('btnTgUnmute')) $('btnTgUnmute').style.display = 'none';
  } else {
    if (pill) { pill.className = 'pill pill-amber'; pill.textContent = 'Henüz bağlanmadı'; }
    if (topPill) { topPill.className = 'pill pill-amber'; topPill.textContent = 'Telegram: bağlı değil'; }
    if ($('btnTgUnmute')) $('btnTgUnmute').style.display = 'none';
  }
}

if ($('btnPanelDiscoverChat')) {
  $('btnPanelDiscoverChat').onclick = async () => {
    const tok = ($('tgPanelToken')?.value || '').trim();
    const msgEl = $('tgPanelMsg');
    if (msgEl) msgEl.innerHTML = '<span style="color:var(--cyan)">Telegram sohbetleri taranıyor…</span>';
    const r = await api('/api/telegram/discover-chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ telegram_bot_token: tok }),
    });
    const d = r.data || {};
    if (!d.ok) {
      if (msgEl) msgEl.innerHTML = `<span style="color:var(--red)">${esc(d.error || 'Sohbet bulunamadı.')}</span>`;
      return;
    }
    if (d.chat_id && $('tgPanelChatId')) $('tgPanelChatId').value = d.chat_id;
    const box = $('tgPanelChatChoices');
    if (box && (d.chats || []).length > 1) {
      box.style.display = 'flex';
      box.innerHTML = d.chats.map(c =>
        `<button type="button" class="btn btn-sm btn-ghost" data-pick-cid="${esc(c.chat_id)}">${esc(c.title)} (${esc(c.chat_id)})</button>`
      ).join('');
      box.querySelectorAll('[data-pick-cid]').forEach(btn => {
        btn.onclick = () => { $('tgPanelChatId').value = btn.dataset.pickCid; toast('Chat ID seçildi.'); };
      });
    } else if (box) {
      box.style.display = 'none';
    }
    if (msgEl) msgEl.innerHTML = `<span style="color:var(--green)">Bulundu: @${esc(d.bot_username || 'bot')} • Chat ID: ${esc(d.chat_id)}</span>`;
  };
}

if ($('btnPanelSaveTestTg')) {
  $('btnPanelSaveTestTg').onclick = async () => {
    const tok = ($('tgPanelToken')?.value || '').trim();
    const cid = ($('tgPanelChatId')?.value || '').trim();
    const msgEl = $('tgPanelMsg');
    if (!cid) { toast('Önce Chat ID girin veya Otomatik Bul butonuna basın.'); return; }
    const sv = await api('/api/telegram/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        telegram_bot_token: tok,
        telegram_chat_id: cid,
        kvkk_blur_faces: $('cfgKvkkBlur') ? $('cfgKvkkBlur').checked : true,
      }),
    });
    if (!sv.ok || !sv.data?.ok) {
      if (msgEl) msgEl.innerHTML = `<span style="color:var(--red)">${esc(sv.data?.error || 'Kaydedilemedi.')}</span>`;
      return;
    }
    const ts = await api('/api/telegram/test', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    if (ts.ok && ts.data?.ok) {
      if (msgEl) msgEl.innerHTML = '<span style="color:var(--green)">Telegram kaydedildi ve test bildirimi gönderildi!</span>';
      toast('Telegram testi başarılı!');
      loadMobilePanel();
    } else {
      if (msgEl) msgEl.innerHTML = `<span style="color:var(--red)">${esc(ts.data?.error || 'Test bildirimi gönderilemedi.')}</span>`;
    }
  };
}

if ($('btnTgMute30')) {
  $('btnTgMute30').onclick = async () => {
    const r = await api('/api/telegram/mute', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ minutes: 30 }) });
    if (r.ok) { toast('Telegram bildirimleri 30 dakika susturuldu.'); loadMobilePanel(); }
  };
}
if ($('btnTgUnmute')) {
  $('btnTgUnmute').onclick = async () => {
    const r = await api('/api/telegram/mute', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ minutes: 0 }) });
    if (r.ok) { toast('Telegram bildirimleri yeniden açıldı.'); loadMobilePanel(); }
  };
}

async function loadBasicConfig() {
  const r = await api('/config');
  if (!r.ok) return;
  const c = r.data;
  $('cfgProfile').value = c.performance_profile || 'balanced';
  $('cfgRetention').value = c.retention_hours || 48;
  if ($('cfgKvkkBlur')) $('cfgKvkkBlur').checked = c.kvkk_blur_faces !== false;
  if ($('cfgTamperAlert')) $('cfgTamperAlert').checked = c.tamper_alert_enabled !== false;
  if ($('cfgAutoLowLight')) $('cfgAutoLowLight').checked = c.auto_low_light !== false;
  $('cfgFaceCrops').checked = !!c.save_face_crops;
  $('cfgVlmCheck').checked = !!c.vlm_check_enabled;
  $('liveSensitivity').value = c.sensitivity_tier || 'medium';
  $('storeNamePill').textContent = c.store_name || 'Mağaza 1';
}

$('btnCfgAddCam').onclick = async () => {
  const src = $('cfgNewCamSrc').value.trim();
  const nm = $('cfgNewCamName').value.trim();
  if (!src) return;
  toast('Kamera test ediliyor (maks. 3 sn)…');
  const r = await api('/cameras/probe', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source: src, camera_name: nm, save_if_ok: true }) });
  if (r.ok && r.data.ok) { $('cfgNewCamSrc').value = ''; toast('Kamera eklendi.'); }
  else toast(r.data?.error || 'Görüntü gelmedi.');
};

$('btnSaveBasicCfg').onclick = async () => {
  const r = await api('/config', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      performance_profile: $('cfgProfile').value,
      retention_hours: Number($('cfgRetention').value) || 48,
      kvkk_blur_faces: $('cfgKvkkBlur') ? $('cfgKvkkBlur').checked : true,
      tamper_alert_enabled: $('cfgTamperAlert') ? $('cfgTamperAlert').checked : true,
      auto_low_light: $('cfgAutoLowLight') ? $('cfgAutoLowLight').checked : true,
      save_face_crops: $('cfgFaceCrops').checked,
      vlm_check_enabled: $('cfgVlmCheck').checked,
    }),
  });
  if (r.ok) toast('Ayarlar kaydedildi.');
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
      loadMobilePanel();
    } else if (msg.type === 'claim' || msg.type === 'feedback') {
      loadIncidents();
      renderLiveAlerts();
    }
  };
  ws.onclose = () => {
    $('enginePill').className = 'pill pill-red';
    $('enginePill').innerHTML = '<span class="dot"></span>Motor bağlantısı yok';
    $('globalBanner').style.display = 'block';
    $('globalBanner').innerHTML = '<div class="banner banner-error"><span>Yapay zeka motoru bağlantısı kesildi; otomatik yeniden bağlanılıyor…</span><button class="btn btn-sm" onclick="connectWS()">Yeniden Dene</button></div>';
    setTimeout(connectWS, 2500);
  };
}

function updateStats(st) {
  if (st.version) $('sbVersion').textContent = `Sürüm ${st.version}`;
  $('fpsPill').textContent = `Önizleme ${st.fps ?? 0} fps, analiz ${st.analyze_fps ?? 0} fps`;
  if ($('lowLightPill')) {
    $('lowLightPill').style.display = st.low_light_active ? 'inline-flex' : 'none';
  }
  if ($('tamperPill')) {
    const hasTamper = Boolean(st.tamper_warning);
    $('tamperPill').style.display = hasTamper ? 'inline-flex' : 'none';
    if (hasTamper) $('tamperPill').title = String(st.tamper_warning);
  }
  if (Array.isArray(st.camera_statuses)) {
    const prevKey = S.cameras.map(c => c.name + c.connected).join('|');
    const nextKey = st.camera_statuses.map(c => c.name + c.connected).join('|');
    S.cameras = st.camera_statuses;
    if (prevKey !== nextKey) renderCamButtons();
  }
}

async function loadLicenseBanner() {
  const r = await api('/api/license/status');
  const box = $('licenseBanner');
  if (!r.ok || !box) return;
  const d = r.data;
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
loadBasicConfig();
loadMobilePanel();
refreshAdminSession();
connectWS();
