"""Embedded Dark-Mode Turkish Admin Dashboard HTML v2.0 for Ghost Central Hub."""

ADMIN_DASHBOARD_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Ghost Central Hub v2.0 — Filo, Kanıt Arşivi, Lisans &amp; VLM Komuta Merkezi</title>
<style>
  :root {
    --bg: #070b14; --bg2: #0d1424; --card: #111a2e; --border: #22304d;
    --text: #f1f5f9; --muted: #94a3b8; --primary: #6366f1; --cyan: #38bdf8;
    --green: #10b981; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 24px 20px 60px; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 22px; padding-bottom: 16px; border-bottom: 1px solid var(--border); }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-dot { width: 40px; height: 40px; border-radius: 12px; background: linear-gradient(135deg,#6366f1,#38bdf8); display: grid; place-items: center; font-weight: 900; font-size: 1.15rem; box-shadow: 0 8px 24px rgba(99,102,241,0.35); }
  .brand h1 { font-size: 1.25rem; font-weight: 800; }
  .brand small { color: var(--muted); font-size: 0.82rem; display: block; }
  .btn { border: 1px solid var(--border); background: var(--card); color: var(--text); padding: 8px 14px; border-radius: 9px; font-weight: 600; font-size: 0.85rem; cursor: pointer; }
  .btn:hover { border-color: var(--cyan); }
  .btn-primary { background: linear-gradient(135deg,#6366f1,#4f46e5); border-color: transparent; color: #fff; }
  .btn-green { background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.45); color: #6ee7b7; }
  .btn-amber { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.45); color: #fcd34d; }
  .btn-red { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  .btn-cyan { background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.45); color: #7dd3fc; }
  .btn-sm { padding: 5px 9px; font-size: 0.75rem; border-radius: 7px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 22px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
  .kpi .lbl { font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 700; }
  .kpi .val { font-size: 1.7rem; font-weight: 900; margin: 6px 0 3px; }
  .kpi .sub { font-size: 0.79rem; color: var(--muted); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  .tab { padding: 9px 15px; border-radius: 10px; background: var(--bg2); border: 1px solid var(--border); color: var(--muted); font-weight: 700; font-size: 0.85rem; cursor: pointer; }
  .tab.active { background: var(--primary); color: #fff; border-color: transparent; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 18px; overflow-x: auto; }
  .card h2 { font-size: 1rem; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; min-width: 740px; }
  th, td { padding: 10px 9px; text-align: left; border-bottom: 1px solid rgba(34,48,77,0.7); vertical-align: middle; }
  th { font-size: 0.73rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
  .pill { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 800; }
  .pill-ok { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
  .pill-off { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
  .pill-warn { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
  .bar-bg { width: 105px; height: 7px; border-radius: 999px; background: #1e293b; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg,#38bdf8,#6366f1); }
  .bar-fill.high { background: linear-gradient(90deg,#f59e0b,#ef4444); }
  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 12px; }
  label { display: block; font-size: 0.75rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input, select { width: 100%; padding: 9px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg2); color: var(--text); font-size: 0.85rem; }
  .login-box { max-width: 390px; margin: 11vh auto; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 28px; }
  .login-box h2 { font-size: 1.25rem; margin-bottom: 6px; }
  .login-box p { color: var(--muted); font-size: 0.86rem; margin-bottom: 18px; }
  .msg { margin-top: 10px; font-size: 0.84rem; padding: 9px 12px; border-radius: 9px; display: none; }
  .msg.ok { display: block; background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.4); color: #a7f3d0; }
  .msg.err { display: block; background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.4); color: #fecaca; }
  code { background: #070d1b; border: 1px solid var(--border); padding: 2px 6px; border-radius: 6px; font-family: Consolas, monospace; font-size: 0.82rem; color: #7dd3fc; }
  .mono { font-family: Consolas, monospace; font-size: 0.8rem; }
  .actions { display: flex; gap: 5px; flex-wrap: wrap; }
  .ev-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }
  .ev-card { background: var(--bg2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }
  .ev-thumb { width: 100%; height: 165px; object-fit: cover; background: #04070e; cursor: pointer; }
  .ev-body { padding: 12px; flex: 1; display: flex; flex-direction: column; gap: 6px; }
  .modal { position: fixed; inset: 0; background: rgba(3,6,14,0.84); display: none; place-items: center; z-index: 99; padding: 18px; }
  .modal.open { display: grid; }
  .modal-inner { max-width: 780px; width: 100%; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 18px; }
  .chart-wrap { width: 100%; overflow-x: auto; padding-top: 6px; }
</style>
</head>
<body>
<div id="loginView" class="login-box" style="display:none;">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
    <div class="logo-dot">G</div>
    <div><h2>Ghost Central Hub v2.0</h2><div style="font-size:0.78rem;color:var(--muted);">Filo, Kanıt Arşivi, Lisans &amp; VLM Komuta Merkezi</div></div>
  </div>
  <p>Devam etmek için yönetici şifresini girin.</p>
  <label for="pwInput">Yönetici Şifresi</label>
  <input id="pwInput" type="password" placeholder="Şifre" onkeydown="if(event.key==='Enter') doLogin()" />
  <button class="btn btn-primary" style="width:100%;margin-top:12px;" onclick="doLogin()">Giriş Yap</button>
  <div id="loginMsg" class="msg"></div>
</div>

<div id="appView" class="wrap" style="display:none;">
  <div class="top">
    <div class="brand">
      <div class="logo-dot">G</div>
      <div>
        <h1>Ghost Central Hub <span style="font-size:0.75rem;color:var(--cyan);font-weight:700;">v2.0</span></h1>
        <small id="sysBanner">VDS Durumu yükleniyor...</small>
      </div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="btn" onclick="refreshAll()">↻ Yenile</button>
      <button class="btn btn-red" onclick="doLogout()">Çıkış</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Çevrimiçi Mağazalar</div><div class="val" id="kOnline">0 / 0</div><div class="sub" id="kOfflineSub">Kesinti yok</div></div>
    <div class="kpi"><div class="lbl">Aktif Lisanslar</div><div class="val" id="kLic">0</div><div class="sub" id="kLicSub">0 askıda / iptal</div></div>
    <div class="kpi"><div class="lbl">Bugün Gemini VLM</div><div class="val" id="kVlm">0</div><div class="sub" id="kVlmSub">Tahmini: ₺0,00</div></div>
    <div class="kpi"><div class="lbl">Bulut Kanıt Arşivi</div><div class="val" id="kEv">0</div><div class="sub" id="kEvSub">0 MB / 40 GB</div></div>
    <div class="kpi"><div class="lbl">VDS Sunucu Yükü</div><div class="val" id="kVds">—</div><div class="sub" id="kVdsSub">RAM &amp; Disk</div></div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('fleet', this)">🏪 Canlı Mağaza Filosu</button>
    <button class="tab" onclick="showTab('evidence', this)">🎬 Kanıt Arşivi (Bulut MP4)</button>
    <button class="tab" onclick="showTab('licenses', this)">🔑 Lisanslar &amp; VLM Kotası</button>
    <button class="tab" onclick="showTab('vlm', this)">📊 7 Günlük VLM Analitiği</button>
    <button class="tab" onclick="showTab('settings', this)">⚙️ Telegram Gözcü &amp; Ayarlar</button>
  </div>

  <!-- TAB 1: FLEET + REMOTE COMMANDS -->
  <div id="tab-fleet" class="panel active">
    <div class="card">
      <h2><span>Bağlı Mağaza Bilgisayarları &amp; Uzaktan Kontrol</span><span style="font-size:0.78rem;color:var(--muted);">Komutlar port açmadan 60 sn içinde mağazaya ulaşır</span></h2>
      <table>
        <thead><tr><th>Durum</th><th>Mağaza</th><th>Lisans / HWID</th><th>Kamera</th><th>FPS</th><th>Kaynak</th><th>Bugün</th><th>Son Sinyal</th><th>Uzaktan Komutlar</th></tr></thead>
        <tbody id="storesTbody"><tr><td colspan="9" style="color:var(--muted);">Henüz bağlı mağaza yok.</td></tr></tbody>
      </table>
      <div id="cmdMsg" class="msg"></div>
    </div>
  </div>

  <!-- TAB 2: CLOUD EVIDENCE ARCHIVE -->
  <div id="tab-evidence" class="panel">
    <div class="card">
      <h2><span>Bulut Kanıt Klibi Arşivi (KVKK Yüz Maskeli)</span><span id="evQuotaLbl" style="font-size:0.8rem;color:var(--muted);">0 MB / 40 GB (30 gün otomatik temizlik)</span></h2>
      <div id="evGrid" class="ev-grid"><div style="color:var(--muted);font-size:0.88rem;">Henüz yüklenmiş kırmızı alarm klibi yok. Mağazada kırmızı alarm oluştuğunda 10 sn kanıt MP4 otomatik buraya yedeklenir.</div></div>
    </div>
  </div>

  <!-- TAB 3: LICENSES -->
  <div id="tab-licenses" class="panel">
    <div class="card">
      <h2>Lisans Kaydet / Yeni Lisans Üret</h2>
      <div class="form-grid">
        <div><label>Mağaza / İşletme Adı</label><input id="fStore" placeholder="Örn: Yıldız Market" /></div>
        <div><label>E-posta (İsteğe Bağlı)</label><input id="fEmail" placeholder="patron@market.com" /></div>
        <div><label>Paket (Tier)</label>
          <select id="fTier"><option value="STD">STD (4 Kam)</option><option value="PRO" selected>PRO (8 Kam)</option><option value="ENT">ENT (32 Kam)</option><option value="LFT">LFT (Ömür Boyu)</option><option value="TRL">TRL (Deneme)</option></select>
        </div>
        <div><label>Günlük Gemini VLM Kotası</label><input id="fQuota" type="number" value="250" min="0" max="50000" /></div>
        <div><label>Süre (Gün)</label><input id="fDays" type="number" value="31" min="1" max="36500" /></div>
        <div><label>Mevcut Lisans ID / Anahtar</label><input id="fKey" placeholder="Boşsa yeni üretir" /></div>
        <div><label>HWID Kilidi</label><input id="fHwid" placeholder="Boş = tüm PC'ler" /></div>
      </div>
      <button class="btn btn-primary" onclick="createLicense()">+ Lisansı Kaydet / Üret</button>
      <div id="licMsg" class="msg"></div>
    </div>

    <div class="card">
      <h2>Kayıtlı Lisanslar — Tek Tıkla Askıya Al / İptal Et / Kota Değiştir</h2>
      <table>
        <thead><tr><th>ID / Paket</th><th>Mağaza &amp; E-posta</th><th>Durum</th><th>Bitiş</th><th>Bugün VLM / Kota</th><th>HWID</th><th>Hızlı İşlemler</th></tr></thead>
        <tbody id="licTbody"><tr><td colspan="7" style="color:var(--muted);">Kayıtlı lisans yok.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 4: 7-DAY ANALYTICS -->
  <div id="tab-vlm" class="panel">
    <div class="card">
      <h2>Son 7 Günlük Gemini VLM Çağrı &amp; Onaylı Hırsızlık Grafiği</h2>
      <div id="vlmChart" class="chart-wrap"></div>
    </div>
    <div class="card">
      <h2>Bugünkü Kalıcı SQLite Gemini VLM Dağılımı</h2>
      <table>
        <thead><tr><th>Kimlik</th><th>Paket</th><th>Mağaza</th><th>Çağrı</th><th>Hırsızlık Onayı</th><th>Normal/Elenen</th><th>Stage-2 Pro</th><th>Son Çağrı</th></tr></thead>
        <tbody id="vlmTbody"><tr><td colspan="8" style="color:var(--muted);">Bugün henüz VLM çağrısı yok.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 5: SETTINGS + AUDIT -->
  <div id="tab-settings" class="panel">
    <div class="card">
      <h2>7/24 Elektrik / İnternet Kesintisi Telegram Gözcüsü (SSH Gerekmez)</h2>
      <div class="form-grid">
        <div><label>Telegram Bot Token</label><input id="sTgTok" type="password" placeholder="Değiştirmek için yeni token girin" /></div>
        <div><label>Telegram Chat ID</label><input id="sTgChat" placeholder="Örn: -1001234567890" /></div>
        <div><label>Çevrimdışı Alarm Süresi (sn)</label><input id="sOffSec" type="number" value="180" min="60" max="3600" /></div>
        <div><label>Kanıt Arşivi Maks. Disk (GB)</label><input id="sMaxGb" type="number" value="40" min="1" max="50" /></div>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button class="btn btn-primary" onclick="saveSettings()">💾 Ayarları Kaydet</button>
        <button class="btn btn-green" onclick="testTelegram()">📨 Telegram Test Mesajı Gönder</button>
      </div>
      <div id="setMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2>Mağaza Bağlantı Adresleri</h2>
      <p style="color:var(--muted);font-size:0.86rem;line-height:1.75;">
        • <strong>VLM Gateway:</strong> <code id="uVlm"></code><br/>
        • <strong>Heartbeat &amp; Uzaktan Komut:</strong> <code id="uHb"></code><br/>
        • <strong>Bulut Kanıt Yükleme:</strong> <code id="uEv"></code><br/>
        • <strong>Online Lisans Sync:</strong> <code id="uSync"></code>
      </p>
    </div>
    <div class="card">
      <h2>Yönetici Denetim Kaydı (Audit Log)</h2>
      <table>
        <thead><tr><th>Zaman</th><th>Aktör</th><th>İşlem</th><th>Hedef</th><th>Detay</th></tr></thead>
        <tbody id="auditTbody"><tr><td colspan="5" style="color:var(--muted);">Kayıt yok.</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<!-- Video Player Modal -->
<div id="vidModal" class="modal" onclick="if(event.target===this) closeVideo()">
  <div class="modal-inner">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong id="vidTitle">Kanıt Klibi</strong>
      <button class="btn btn-sm" onclick="closeVideo()">✕ Kapat</button>
    </div>
    <video id="vidEl" controls playsinline style="width:100%;max-height:70vh;border-radius:10px;background:#000;"></video>
    <div id="vidSub" style="margin-top:8px;font-size:0.84rem;color:var(--muted);"></div>
  </div>
</div>

<script>
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtTime = ts => ts ? new Date(ts * 1000).toLocaleString('tr-TR') : '—';
const fmtAge = sec => sec < 60 ? `${Math.round(sec)} sn önce` : sec < 3600 ? `${Math.round(sec/60)} dk önce` : `${(sec/3600).toFixed(1)} sa önce`;

function showTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401) {
    document.getElementById('appView').style.display = 'none';
    document.getElementById('loginView').style.display = 'block';
    throw new Error('auth');
  }
  return { ok: res.ok, status: res.status, data };
}

async function doLogin() {
  const pw = document.getElementById('pwInput').value;
  const msg = document.getElementById('loginMsg');
  msg.className = 'msg';
  const res = await fetch('/admin/login', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ password: pw }) });
  const d = await res.json().catch(() => ({}));
  if (!res.ok || !d.ok) {
    msg.className = 'msg err'; msg.textContent = d.error || 'Şifre hatalı.';
    return;
  }
  document.getElementById('loginView').style.display = 'none';
  document.getElementById('appView').style.display = 'block';
  refreshAll();
}

async function doLogout() { await fetch('/admin/logout', { method: 'POST' }); location.reload(); }

function renderChart(days) {
  const wrap = document.getElementById('vlmChart');
  if (!days || !days.length) { wrap.innerHTML = '<div style="color:var(--muted);">Veri yok.</div>'; return; }
  const maxV = Math.max(10, ...days.map(d => d.calls));
  const W = 740, H = 175, padB = 28, padT = 20, bw = 54, gap = 42;
  const bars = days.map((d, i) => {
    const x = 32 + i * (bw + gap);
    const hAll = Math.round(((H - padB - padT) * d.calls) / maxV);
    const hTh = Math.round(((H - padB - padT) * d.thefts) / maxV);
    const yAll = H - padB - hAll;
    const yTh = H - padB - hTh;
    return `
      <rect x="${x}" y="${yAll}" width="${bw}" height="${Math.max(2, hAll)}" rx="6" fill="url(#gBlue)" opacity="0.9"/>
      ${hTh > 0 ? `<rect x="${x + 12}" y="${yTh}" width="${bw - 24}" height="${Math.max(3, hTh)}" rx="4" fill="#ef4444"/>` : ''}
      <text x="${x + bw/2}" y="${yAll - 5}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700">${d.calls}</text>
      <text x="${x + bw/2}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">${esc(d.label)}</text>`;
  }).join('');
  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:780px;height:auto;">
    <defs><linearGradient id="gBlue" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs>
    <line x1="20" y1="${H-padB}" x2="${W-10}" y2="${H-padB}" stroke="#22304d" stroke-width="1"/>
    ${bars}
  </svg>
  <div style="font-size:0.78rem;color:var(--muted);margin-top:4px;">🟦 Toplam VLM Kontrolü &nbsp;&nbsp; 🟥 Onaylanan Hırsızlık Alarmı</div>`;
}

async function refreshAll() {
  try {
    const { ok, data } = await api('/admin/api/overview');
    if (!ok || !data.ok) return;
    document.getElementById('loginView').style.display = 'none';
    document.getElementById('appView').style.display = 'block';

    const stores = data.stores || [];
    const online = stores.filter(s => s.online).length;
    const offline = stores.length - online;
    document.getElementById('kOnline').textContent = `${online} / ${stores.length}`;
    document.getElementById('kOfflineSub').textContent = offline > 0 ? `⚠️ ${offline} mağaza çevrimdışı!` : 'Tüm mağazalar aktif';

    const lics = data.licenses || [];
    const activeLics = lics.filter(l => l.status === 'active').length;
    document.getElementById('kLic').textContent = String(activeLics);
    document.getElementById('kLicSub').textContent = `${lics.length - activeLics} askıda / iptal`;

    const vlm = data.vlm || {};
    document.getElementById('kVlm').textContent = String(vlm.total_calls || 0);
    document.getElementById('kVlmSub').textContent = `Onaylı: ${vlm.total_thefts || 0} • ₺${Number(vlm.est_cost_tl || 0).toFixed(2)}`;

    const evSt = data.evidence_storage || {};
    document.getElementById('kEv').textContent = String(evSt.count || 0);
    document.getElementById('kEvSub').textContent = `${evSt.total_mb || 0} MB / ${evSt.max_gb || 40} GB`;
    document.getElementById('evQuotaLbl').textContent = `${evSt.total_mb || 0} MB / ${evSt.max_gb || 40} GB (30 gün otomatik temizlik)`;

    const sys = data.system || {};
    document.getElementById('kVds').textContent = `RAM %${sys.ram_pct ?? '—'}`;
    document.getElementById('kVdsSub').textContent = `Boş Disk: ${sys.disk_free_gb ?? '—'} GB • Load: ${sys.load_1m ?? '—'}`;
    document.getElementById('sysBanner').textContent =
      `VLM: ${data.vlm_ready ? 'AKTİF (' + esc(data.vlm_model) + ' + 2.5 yedekli)' : 'Pasif'} • ` +
      `Telegram Gözcü: ${data.telegram_ready ? 'AKTİF' : 'Ayarlanmadı'} • İmzalayıcı: ${data.can_issue_keys ? 'HAZIR' : 'Kayıt Modu'}`;

    const origin = location.origin;
    document.getElementById('uVlm').textContent = `${origin}/api/vlm/verify`;
    document.getElementById('uHb').textContent = `${origin}/api/heartbeat`;
    document.getElementById('uEv').textContent = `${origin}/api/evidence/upload`;
    document.getElementById('uSync').textContent = `${origin}/api/license/sync`;

    if (!document.getElementById('sTgChat').value && data.telegram_chat_id) document.getElementById('sTgChat').value = data.telegram_chat_id;
    document.getElementById('sOffSec').value = data.offline_sec || 180;
    document.getElementById('sMaxGb').value = evSt.max_gb || 40;

    // Fleet table
    const stBody = document.getElementById('storesTbody');
    stBody.innerHTML = stores.length ? stores.map(s => `
      <tr>
        <td><span class="pill ${s.online ? 'pill-ok' : 'pill-off'}">${s.online ? '● Çevrimiçi' : '● Çevrimdışı'}</span></td>
        <td><strong>${esc(s.store_name)}</strong><div style="font-size:0.74rem;color:var(--muted);">${esc(s.app_version || 'v2.3')} • ${esc(s.ip_addr)}</div></td>
        <td class="mono">${esc(s.license_id || '—')}<div style="color:var(--muted);">${esc(s.store_id)}</div></td>
        <td><strong>${s.cameras_online}/${s.cameras_total}</strong></td>
        <td>${Number(s.fps || 0).toFixed(1)}</td>
        <td>CPU %${Math.round(s.cpu_pct||0)} • RAM %${Math.round(s.ram_pct||0)} • ${Number(s.disk_free_gb||0).toFixed(1)} GB</td>
        <td>🚨 ${s.alerts_today} • 👥 ${s.visitors_today}</td>
        <td>${fmtAge(s.age_sec)}</td>
        <td><div class="actions">
          <button class="btn btn-sm btn-cyan" onclick="sendSens('${esc(s.store_id)}')">🎚️ Hassasiyet</button>
          <button class="btn btn-sm btn-amber" onclick="sendCmd('${esc(s.store_id)}','mute_alerts',{minutes:60})">🔇 1 Sa</button>
          <button class="btn btn-sm" onclick="sendCmd('${esc(s.store_id)}','request_summary',{})">📊 Özet</button>
          <button class="btn btn-sm btn-red" onclick="deleteStore('${esc(s.store_id)}')">Sil</button>
        </div></td>
      </tr>`).join('') : '<tr><td colspan="9" style="color:var(--muted);">Henüz bağlı mağaza yok.</td></tr>';

    // Evidence cards
    const evs = data.evidence || [];
    const evGrid = document.getElementById('evGrid');
    evGrid.innerHTML = evs.length ? evs.map(e => `
      <div class="ev-card">
        ${e.thumb_file ? `<img class="ev-thumb" src="/admin/api/evidence/${esc(e.clip_id)}.jpg" onclick="openVideo('${esc(e.clip_id)}','${esc(e.store_name)} — ${esc(e.camera_name)}','${esc(e.reason)}')" alt="Kanıt" />` : '<div class="ev-thumb" style="display:grid;place-items:center;color:var(--muted);">🎬 MP4 Klibi</div>'}
        <div class="ev-body">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>${esc(e.store_name)} • ${esc(e.camera_name)}</strong>
            <span class="pill pill-off">%${Math.round((e.confidence||0)*100)}</span>
          </div>
          <div style="font-size:0.8rem;color:#cbd5e1;">${esc(e.reason)}</div>
          <div style="font-size:0.74rem;color:var(--muted);">${fmtTime(e.created_at)} • ${(Number(e.size_bytes||0)/1024/1024).toFixed(2)} MB</div>
          <div class="actions" style="margin-top:4px;">
            ${e.video_file ? `<button class="btn btn-sm btn-primary" onclick="openVideo('${esc(e.clip_id)}','${esc(e.store_name)} — ${esc(e.camera_name)}','${esc(e.reason)}')">▶ İzle</button>` : ''}
            <button class="btn btn-sm btn-red" onclick="deleteEvidence('${esc(e.clip_id)}')">Sil</button>
          </div>
        </div>
      </div>`).join('') : '<div style="color:var(--muted);font-size:0.88rem;">Henüz yüklenmiş kırmızı alarm klibi yok. Mağazada kırmızı alarm oluştuğunda 10 sn kanıt MP4 otomatik buraya yedeklenir.</div>';

    // Licenses table
    const licBody = document.getElementById('licTbody');
    licBody.innerHTML = lics.length ? lics.map(l => {
      const pct = l.daily_vlm_limit > 0 ? Math.min(100, Math.round(100 * (l.vlm_used_today || 0) / l.daily_vlm_limit)) : 100;
      const stCls = l.status === 'active' ? 'pill-ok' : l.status === 'suspended' ? 'pill-warn' : 'pill-off';
      const stTxt = l.status === 'active' ? 'Aktif' : l.status === 'suspended' ? 'Askıda' : 'İptal';
      return `<tr>
        <td><strong class="mono">${esc(l.license_id)}</strong> <span class="pill" style="background:#1e293b;color:#93c5fd;">${esc(l.tier)}</span>
            ${l.license_key ? `<div class="mono" style="color:#6ee7b7;font-size:0.72rem;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(l.license_key)}">${esc(l.license_key)}</div>` : ''}</td>
        <td><strong>${esc(l.store_name || '—')}</strong><div style="font-size:0.75rem;color:var(--muted);">${esc(l.email || '')}</div></td>
        <td><span class="pill ${stCls}">${stTxt}</span>${l.revoke_reason ? `<div style="font-size:0.72rem;color:#fca5a5;">${esc(l.revoke_reason)}</div>` : ''}</td>
        <td class="mono">${esc(l.expires_ymd)}</td>
        <td><span class="bar-bg"><span class="bar-fill ${pct>=85?'high':''}" style="width:${pct}%"></span></span><span class="mono">${l.vlm_used_today||0}/${l.daily_vlm_limit}</span></td>
        <td class="mono">${esc(l.hwid || '*')}</td>
        <td><div class="actions">
          ${l.status !== 'active' ? `<button class="btn btn-sm btn-green" onclick="setLicStatus('${esc(l.license_id)}','active')">Aktif Et</button>` : ''}
          ${l.status !== 'suspended' ? `<button class="btn btn-sm btn-amber" onclick="setLicStatus('${esc(l.license_id)}','suspended')">Askıya Al</button>` : ''}
          ${l.status !== 'revoked' ? `<button class="btn btn-sm btn-red" onclick="setLicStatus('${esc(l.license_id)}','revoked')">İptal Et</button>` : ''}
          <button class="btn btn-sm" onclick="editQuota('${esc(l.license_id)}',${l.daily_vlm_limit})">Kota</button>
        </div></td>
      </tr>`;
    }).join('') : '<tr><td colspan="7" style="color:var(--muted);">Kayıtlı lisans yok.</td></tr>';

    renderChart(data.vlm_7d || []);

    const subjs = vlm.subjects || [];
    document.getElementById('vlmTbody').innerHTML = subjs.length ? subjs.map(u => `
      <tr><td class="mono"><strong>${esc(u.subject)}</strong></td><td>${esc(u.tier)}</td><td>${esc(u.store_name || '—')}</td>
      <td><strong>${u.calls_used}</strong></td><td style="color:#fda4af;font-weight:700;">${u.theft_count}</td>
      <td style="color:#6ee7b7;">${u.normal_count}</td><td>${u.escalated_count}</td><td>${fmtTime(u.last_call_ts)}</td></tr>`).join('')
      : '<tr><td colspan="8" style="color:var(--muted);">Bugün henüz VLM çağrısı yok.</td></tr>';

    const aud = data.audit || [];
    document.getElementById('auditTbody').innerHTML = aud.length ? aud.map(a => `
      <tr><td class="mono">${fmtTime(a.ts)}</td><td>${esc(a.actor)}</td><td><strong>${esc(a.action)}</strong></td><td class="mono">${esc(a.target)}</td><td style="color:var(--muted);">${esc(a.detail)}</td></tr>`).join('')
      : '<tr><td colspan="5" style="color:var(--muted);">Kayıt yok.</td></tr>';
  } catch (_) {}
}

function openVideo(clipId, title, sub) {
  document.getElementById('vidTitle').textContent = title;
  document.getElementById('vidSub').textContent = sub;
  const v = document.getElementById('vidEl');
  v.src = `/admin/api/evidence/${clipId}.mp4`;
  document.getElementById('vidModal').classList.add('open');
  v.play().catch(() => {});
}
function closeVideo() {
  const v = document.getElementById('vidEl');
  v.pause(); v.removeAttribute('src'); v.load();
  document.getElementById('vidModal').classList.remove('open');
}

async function sendCmd(storeId, command, payload) {
  const msg = document.getElementById('cmdMsg');
  const { ok, data } = await api('/admin/api/store/command', { method: 'POST', body: JSON.stringify({ store_id: storeId, command, payload }) });
  msg.className = ok ? 'msg ok' : 'msg err';
  msg.textContent = ok ? `✓ '${command}' komutu ${storeId} kuyruğuna eklendi (bir sonraki heartbeat ile uygulanır).` : (data.error || 'Komut gönderilemedi.');
  refreshAll();
}
function sendSens(storeId) {
  const v = prompt(`${storeId} için yeni hassasiyet (0.50 Düşük, 0.65 Orta, 0.80 Yüksek):`, '0.65');
  if (v === null) return;
  const num = parseFloat(v);
  if (!Number.isFinite(num) || num < 0.3 || num > 0.95) return;
  sendCmd(storeId, 'set_sensitivity', { sensitivity: num });
}

async function createLicense() {
  const msg = document.getElementById('licMsg');
  msg.className = 'msg';
  const payload = {
    store_name: document.getElementById('fStore').value.trim(),
    email: document.getElementById('fEmail').value.trim(),
    tier: document.getElementById('fTier').value,
    daily_vlm_limit: Number(document.getElementById('fQuota').value || 250),
    duration_days: Number(document.getElementById('fDays').value || 31),
    license_key_or_id: document.getElementById('fKey').value.trim(),
    hwid: document.getElementById('fHwid').value.trim(),
  };
  const { ok, data } = await api('/admin/api/license/create', { method: 'POST', body: JSON.stringify(payload) });
  if (!ok || !data.ok) { msg.className = 'msg err'; msg.textContent = data.error || 'İşlem başarısız.'; return; }
  msg.className = 'msg ok';
  msg.innerHTML = data.license && data.license.license_key
    ? `✓ Lisans kaydedildi (ID: <strong>${esc(data.license.license_id)}</strong>)<br/><code>${esc(data.license.license_key)}</code>`
    : `✓ Lisans kaydı oluşturuldu (ID: <strong>${esc(data.license.license_id)}</strong>, Kota: ${data.license.daily_vlm_limit}).`;
  document.getElementById('fKey').value = '';
  refreshAll();
}

async function setLicStatus(licId, status) {
  let reason = status !== 'active' ? (prompt(`${licId} için sebep (isteğe bağlı):`, '') ?? '') : '';
  await api('/admin/api/license/status', { method: 'POST', body: JSON.stringify({ license_id: licId, status, reason }) });
  refreshAll();
}
async function editQuota(licId, current) {
  const v = prompt(`${licId} için yeni günlük Gemini VLM kotası:`, String(current));
  if (v === null) return;
  const n = parseInt(v, 10);
  if (!Number.isFinite(n) || n < 0) return;
  await api('/admin/api/license/quota', { method: 'POST', body: JSON.stringify({ license_id: licId, daily_vlm_limit: n }) });
  refreshAll();
}
async function deleteStore(sid) {
  if (!confirm(`${sid} silinsin mi?`)) return;
  await api('/admin/api/store/delete', { method: 'POST', body: JSON.stringify({ store_id: sid }) });
  refreshAll();
}
async function deleteEvidence(cid) {
  if (!confirm('Bu kanıt klibi VDS sunucusundan kalıcı olarak silinsin mi?')) return;
  await api('/admin/api/evidence/delete', { method: 'POST', body: JSON.stringify({ clip_id: cid }) });
  refreshAll();
}
async function saveSettings() {
  const msg = document.getElementById('setMsg');
  const payload = {
    telegram_bot_token: document.getElementById('sTgTok').value.trim(),
    telegram_chat_id: document.getElementById('sTgChat').value.trim(),
    offline_sec: Number(document.getElementById('sOffSec').value || 180),
    evidence_max_gb: Number(document.getElementById('sMaxGb').value || 40),
  };
  const { ok } = await api('/admin/api/settings', { method: 'POST', body: JSON.stringify(payload) });
  msg.className = ok ? 'msg ok' : 'msg err';
  msg.textContent = ok ? '✓ Ayarlar SQLite veritabanına kalıcı olarak kaydedildi.' : 'Kaydedilemedi.';
  document.getElementById('sTgTok').value = '';
  refreshAll();
}
async function testTelegram() {
  const msg = document.getElementById('setMsg');
  const { ok, data } = await api('/admin/api/telegram/test', { method: 'POST', body: '{}' });
  msg.className = ok ? 'msg ok' : 'msg err';
  msg.textContent = ok ? '✓ Telegram test mesajı başarıyla gönderildi!' : `Hata: ${data.detail || 'Token ve Chat ID girip önce kaydedin.'}`;
}

refreshAll();
setInterval(() => { if (document.getElementById('appView').style.display !== 'none') refreshAll(); }, 15000);
</script>
</body>
</html>
"""
