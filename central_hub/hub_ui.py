"""Embedded Enterprise Dark-Mode Turkish Admin Dashboard HTML (v3.5) for Ghost Central Hub.

Includes:
  - 6-KPI glassmorphic command deck + Executive Fleet/Tier/Pool Summary Strip + Auto-Refresh & Keyboard Shortcuts
  - Searchable/filterable Store Fleet with Bulk Actions, Live Diagnostics & per-store Remote Control Modal
  - Enterprise License Manager: Full Edit & Expiry Extension Modal (+7/+15/+30/+90/+180/+365/Lifetime, Calendar Picker,
    HWID Reset, Pinned Quota Toggle, Bulk Extend, Visual Expiry Progress Bars, WhatsApp Handover, CSV Export)
  - Encrypted Evidence Gallery with search/filter + pro Video Player (0.5x/1x/1.5x, frame step, download)
  - Built-in offline ISO/IEC 18004 QR Code Generator for Per-License Isolated Telegram Chat / Group Pairing
  - 7-Day VLM Analytics, Global Pool Auto-Split & Live Cost/Margin Simulator
  - Live PostgreSQL 17 MVCC Pool / SQLite Health Monitor, Encrypted Backup Status & Searchable Audit Log
"""

ADMIN_DASHBOARD_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Ghost Central Hub — Yönetici Komuta Merkezi v3.5 Enterprise</title>
<style>
  :root {
    --bg: #050914; --bg2: #0c1324; --card: #101a30; --card2: #14213d; --border: #233356;
    --text: #f1f5f9; --muted: #94a3b8; --primary: #6366f1; --primary2: #4f46e5;
    --cyan: #38bdf8; --green: #10b981; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(1200px 600px at 12% -10%, rgba(99,102,241,0.16), transparent 60%),
                radial-gradient(900px 500px at 88% 0%, rgba(56,189,248,0.12), transparent 55%),
                var(--bg);
    color: var(--text); min-height: 100vh;
  }
  .wrap { max-width: 1420px; margin: 0 auto; padding: 20px 18px 68px; }
  .top {
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
    margin-bottom: 20px; padding: 14px 18px; background: rgba(16,26,48,0.85);
    border: 1px solid var(--border); border-radius: 16px; backdrop-filter: blur(10px);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-dot {
    width: 44px; height: 44px; border-radius: 13px;
    background: linear-gradient(135deg,#6366f1,#38bdf8);
    display: grid; place-items: center; font-weight: 900; font-size: 1.25rem;
    box-shadow: 0 8px 24px rgba(99,102,241,0.38); color: #fff;
  }
  .brand h1 { font-size: 1.24rem; font-weight: 800; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .brand small { color: var(--muted); font-size: 0.81rem; display: block; margin-top: 2px; }
  .live-dot { width: 8px; height: 8px; border-radius: 99px; background: var(--green); display: inline-block; box-shadow: 0 0 10px var(--green); animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .btn {
    border: 1px solid var(--border); background: var(--card2); color: var(--text);
    padding: 8px 13px; border-radius: 9px; font-weight: 600; font-size: 0.83rem; cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px; transition: .15s border-color, .15s transform;
  }
  .btn:hover { border-color: var(--cyan); }
  .btn:active { transform: translateY(1px); }
  .btn-primary { background: linear-gradient(135deg,#6366f1,#4f46e5); border-color: transparent; color: #fff; }
  .btn-green { background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.45); color: #6ee7b7; }
  .btn-amber { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.45); color: #fcd34d; }
  .btn-red { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  .btn-cyan { background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.45); color: #7dd3fc; }
  .btn-sm { padding: 5px 9px; font-size: 0.74rem; border-radius: 7px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 13px; margin-bottom: 20px; }
  .kpi {
    background: linear-gradient(180deg, rgba(20,33,61,0.9), rgba(16,26,48,0.95));
    border: 1px solid var(--border); border-radius: 14px; padding: 15px 17px; position: relative; overflow: hidden;
  }
  .kpi::after { content: ''; position: absolute; inset: 0 0 auto 0; height: 2px; background: linear-gradient(90deg, var(--primary), var(--cyan)); opacity: .65; }
  .kpi .lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 700; }
  .kpi .val { font-size: 1.6rem; font-weight: 900; margin: 6px 0 3px; }
  .kpi .sub { font-size: 0.78rem; color: var(--muted); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  .tab {
    padding: 9px 15px; border-radius: 10px; background: var(--bg2); border: 1px solid var(--border);
    color: var(--muted); font-weight: 700; font-size: 0.84rem; cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
  }
  .tab:hover { color: var(--text); border-color: #365083; }
  .tab.active { background: linear-gradient(135deg,#6366f1,#4f46e5); color: #fff; border-color: transparent; box-shadow: 0 6px 18px rgba(99,102,241,0.3); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 15px; padding: 18px; margin-bottom: 16px; overflow-x: auto; }
  .card h2 { font-size: 1.02rem; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .toolbar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
  .toolbar input, .toolbar select { width: auto; min-width: 170px; }
  .seg { display: inline-flex; background: var(--bg2); border: 1px solid var(--border); border-radius: 9px; padding: 2px; gap: 2px; }
  .seg button { background: transparent; border: none; color: var(--muted); padding: 6px 10px; border-radius: 7px; font-size: 0.78rem; font-weight: 700; cursor: pointer; }
  .seg button.active { background: var(--primary); color: #fff; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; min-width: 780px; }
  th, td { padding: 10px 9px; text-align: left; border-bottom: 1px solid rgba(35,51,86,0.68); vertical-align: middle; }
  th { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
  tbody tr:hover { background: rgba(56,189,248,0.04); }
  .pill { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 800; white-space: nowrap; }
  .pill-ok { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
  .pill-off { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
  .pill-warn { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
  .pill-cyan { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
  .bar-bg { width: 96px; height: 7px; border-radius: 999px; background: #1e293b; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg,#38bdf8,#6366f1); }
  .bar-fill.high { background: linear-gradient(90deg,#f59e0b,#ef4444); }
  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 12px; }
  label { display: block; font-size: 0.74rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input, select, textarea { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg2); color: var(--text); font-size: 0.84rem; }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--cyan); }
  .login-box { max-width: 400px; margin: 11vh auto; background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 30px; box-shadow: 0 24px 60px rgba(0,0,0,0.45); }
  .login-box h2 { font-size: 1.28rem; margin-bottom: 6px; }
  .login-box p { color: var(--muted); font-size: 0.86rem; margin-bottom: 18px; }
  .msg { margin-top: 10px; font-size: 0.83rem; padding: 9px 12px; border-radius: 9px; display: none; }
  .msg.ok { display: block; background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.4); color: #a7f3d0; }
  .msg.err { display: block; background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.4); color: #fecaca; }
  code { background: #070d1b; border: 1px solid var(--border); padding: 2px 6px; border-radius: 6px; font-family: Consolas, monospace; font-size: 0.8rem; color: #7dd3fc; }
  .mono { font-family: Consolas, monospace; font-size: 0.79rem; }
  .actions { display: flex; gap: 5px; flex-wrap: wrap; }
  .ev-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(295px, 1fr)); gap: 14px; }
  .ev-card { background: var(--bg2); border: 1px solid var(--border); border-radius: 13px; overflow: hidden; display: flex; flex-direction: column; transition: .15s border-color; }
  .ev-card:hover { border-color: var(--cyan); }
  .ev-thumb { width: 100%; height: 168px; object-fit: cover; background: #04070e; cursor: pointer; }
  .ev-body { padding: 12px; flex: 1; display: flex; flex-direction: column; gap: 6px; }
  .modal { position: fixed; inset: 0; background: rgba(3,6,14,0.85); display: none; place-items: center; z-index: 99; padding: 16px; backdrop-filter: blur(4px); }
  .modal.open { display: grid; }
  .modal-inner { max-width: 800px; width: 100%; max-height: 92vh; overflow-y: auto; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px; box-shadow: 0 24px 60px rgba(0,0,0,0.6); }
  .qr-stage { background: #fff; padding: 14px; border-radius: 14px; display: inline-block; box-shadow: 0 12px 30px rgba(0,0,0,0.35); }
  .toast {
    position: fixed; bottom: 20px; right: 20px; z-index: 120; background: #0f1b33;
    border: 1px solid var(--cyan); color: #f8fafc; padding: 10px 16px; border-radius: 11px;
    font-size: 0.85rem; font-weight: 600; box-shadow: 0 12px 32px rgba(0,0,0,0.45); display: none;
  }
  .ep-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 8px 0; border-bottom: 1px solid rgba(35,51,86,0.5); flex-wrap: wrap; }
  .chart-wrap { width: 100%; overflow-x: auto; padding-top: 6px; }
  .pilot-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .metric-box { background: var(--bg2); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; }
  .metric-box h3 { font-size: 0.84rem; color: var(--cyan); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  .metric-row { display: flex; justify-content: space-between; font-size: 0.82rem; padding: 4px 0; border-bottom: 1px solid rgba(35,51,86,0.45); }
  .metric-row:last-child { border-bottom: none; }
  .hr-bars { display: grid; grid-template-columns: repeat(24, 1fr); gap: 3px; align-items: end; height: 68px; padding: 6px 4px 2px; background: var(--bg2); border: 1px solid var(--border); border-radius: 10px; }
  .hr-col { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; gap: 2px; }
  .hr-bar { width: 100%; border-radius: 3px 3px 0 0; background: linear-gradient(180deg,#38bdf8,#6366f1); min-height: 2px; }
  .hr-lbl { font-size: 0.58rem; color: var(--muted); }
  .fa-row { display: flex; align-items: center; gap: 10px; padding: 6px 0; border-bottom: 1px solid rgba(35,51,86,0.45); font-size: 0.82rem; }
  .fa-row:last-child { border-bottom: none; }
  .health-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .summary-strip {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    background: rgba(16,26,48,0.72); border: 1px solid var(--border); border-radius: 13px;
    padding: 10px 14px; margin-bottom: 16px; font-size: 0.8rem;
  }
  .strip-group { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .exp-bar { width: 88px; height: 6px; border-radius: 999px; background: #1e293b; overflow: hidden; margin-top: 4px; }
  .exp-bar-in { height: 100%; border-radius: 999px; }
  .quick-ext-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }
  .chk { width: 16px; height: 16px; accent-color: var(--primary); cursor: pointer; }
  .sim-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-top: 10px; }
  .sim-kpi { background: var(--bg2); border: 1px solid var(--border); border-radius: 11px; padding: 11px 13px; }
  .sim-kpi .k { font-size: 0.7rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }
  .sim-kpi .v { font-size: 1.25rem; font-weight: 900; margin-top: 3px; color: var(--cyan); }
  .kbd { display: inline-block; padding: 1px 5px; font-size: 0.69rem; font-family: Consolas, monospace; background: #0b1326; border: 1px solid var(--border); border-radius: 5px; color: var(--muted); }
</style>
</head>
<body>
<div id="loginView" class="login-box" style="display:none;">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px;">
    <div class="logo-dot">G</div>
    <div><h2>Ghost Central Hub</h2><div style="font-size:0.79rem;color:var(--muted);">Filo, Lisans, Telegram QR &amp; Bulut VLM Komuta Merkezi</div></div>
  </div>
  <p>Merkezi yönetici paneline erişmek için şifrenizi girin.</p>
  <label for="pwInput">Yönetici Şifresi</label>
  <input id="pwInput" type="password" placeholder="Şifre" onkeydown="if(event.key==='Enter') doLogin()" />
  <button class="btn btn-primary" style="width:100%;margin-top:14px;justify-content:center;padding:10px;" onclick="doLogin()">Giriş Yap</button>
  <div id="loginMsg" class="msg"></div>
</div>

<div id="appView" class="wrap" style="display:none;">
  <div class="top">
    <div class="brand">
      <div class="logo-dot">G</div>
      <div>
        <h1>Ghost Central Hub <span class="pill pill-cyan">v3.5 Enterprise</span> <span id="hdrDbPill" class="pill pill-ok">DB</span> <span class="live-dot" title="Canlı veri akışı"></span></h1>
        <small id="sysBanner">VDS Durumu yükleniyor...</small>
      </div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <span id="lastSyncLbl" style="font-size:0.76rem;color:var(--muted);"></span>
      <select id="autoRefSel" onchange="setAutoRefresh(this.value)" title="Otomatik yenileme süresi" style="width:auto;padding:6px 9px;font-size:0.77rem;">
        <option value="15000" selected>⏱️ Oto: 15 sn</option>
        <option value="30000">⏱️ Oto: 30 sn</option>
        <option value="60000">⏱️ Oto: 60 sn</option>
        <option value="0">⏸️ Oto: Kapalı</option>
      </select>
      <span style="font-size:0.72rem;color:var(--muted);" title="Kısayollar: / Ara, R Yenile, Esc Kapat"><span class="kbd">/</span> <span class="kbd">R</span> <span class="kbd">Esc</span></span>
      <button class="btn" onclick="refreshAll(true)">↻ Yenile</button>
      <button class="btn btn-red" onclick="doLogout()">Çıkış</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Çevrimiçi Mağazalar</div><div class="val" id="kOnline">0 / 0</div><div class="sub" id="kOfflineSub">Kesinti yok</div></div>
    <div class="kpi"><div class="lbl">Aktif Lisanslar</div><div class="val" id="kLic">0</div><div class="sub" id="kLicSub">0 askıda / iptal</div></div>
    <div class="kpi"><div class="lbl">Bugün Gemini VLM</div><div class="val" id="kVlm">0</div><div class="sub" id="kVlmSub">Tahmini: ₺0,00</div></div>
    <div class="kpi"><div class="lbl">Telegram QR Bağlantı</div><div class="val" id="kTg">0</div><div class="sub" id="kTgSub">Lisansa özel sohbet</div></div>
    <div class="kpi"><div class="lbl">Şifreli Kanıt Arşivi</div><div class="val" id="kEv">0</div><div class="sub" id="kEvSub">0 MB / 40 GB</div></div>
    <div class="kpi"><div class="lbl">VDS Sunucu Sağlığı</div><div class="val" id="kVds">—</div><div class="sub" id="kVdsSub">RAM &amp; Disk</div></div>
  </div>

  <div id="summaryStrip" class="summary-strip">
    <div class="strip-group" id="stripTiers"><span class="pill pill-cyan">Paket dağılımı yükleniyor...</span></div>
    <div class="strip-group" id="stripAlerts"></div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('fleet', this)">🏪 Canlı Mağaza Filosu</button>
    <button class="tab" onclick="showTab('pilot', this)">📋 Pilot Raporları</button>
    <button class="tab" onclick="showTab('licenses', this)">🔑 Lisanslar &amp; Telegram QR</button>
    <button class="tab" onclick="showTab('evidence', this)">🎬 Alarm Yedekleri</button>
    <button class="tab" onclick="showTab('vlm', this)">📊 VLM Analitik &amp; Maliyet</button>
    <button class="tab" onclick="showTab('settings', this)">⚙️ Bot, Gözcü &amp; Denetim</button>
  </div>

  <!-- TAB 1: FLEET + BULK & PER-STORE COMMANDS -->
  <div id="tab-fleet" class="panel active">
    <div class="card">
      <h2>
        <span>Bağlı Mağaza Bilgisayarları &amp; Uzaktan Komuta</span>
        <div class="actions">
          <button class="btn btn-sm btn-primary" onclick="bulkCmd('push_pilot_report',{})">📡 Tümünden Canlı Rapor Çek</button>
          <button class="btn btn-sm btn-cyan" onclick="bulkCmd('request_summary',{})">📊 Tümünden Özet İste</button>
          <button class="btn btn-sm btn-amber" onclick="bulkCmd('mute_alerts',{minutes:60})">🔇 Tümünü 1 Sa Sustur</button>
          <button class="btn btn-sm btn-green" onclick="bulkCmd('unmute_alerts',{})">🔔 Tüm Bildirimleri Aç</button>
        </div>
      </h2>
      <div class="toolbar">
        <input id="qFleet" placeholder="Mağaza adı, lisans ID, HWID veya IP ara..." oninput="renderFleet()" style="flex:1;min-width:220px;" />
        <div class="seg" id="fleetSeg">
          <button class="active" onclick="setFleetFilter('all',this)">Tümü</button>
          <button onclick="setFleetFilter('online',this)">Çevrimiçi</button>
          <button onclick="setFleetFilter('offline',this)">Çevrimdışı</button>
        </div>
      </div>
      <table>
        <thead><tr><th>Durum &amp; Sağlık</th><th>Mağaza &amp; Not</th><th>Lisans / HWID</th><th>Kamera</th><th>FPS</th><th>CPU / RAM / Disk</th><th>Bugün</th><th>Son Sinyal</th><th>Komutlar</th></tr></thead>
        <tbody id="storesTbody"><tr><td colspan="9" style="color:var(--muted);">Henüz bağlı mağaza yok.</td></tr></tbody>
      </table>
      <div id="cmdMsg" class="msg"></div>
    </div>
  </div>

  <!-- TAB 1.5: INSTANT REMOTE PILOT MARKET REPORTS (KVKK-SAFE, ZERO MEDIA/PII) -->
  <div id="tab-pilot" class="panel">
    <div class="kpis" style="margin-bottom:14px;">
      <div class="kpi"><div class="lbl">Raporlayan Pilot Market</div><div class="val" id="pStores">0 / 0</div><div class="sub" id="pStoresSub">60 sn otomatik telemetri</div></div>
      <div class="kpi"><div class="lbl">7 Gün Yakalanan Hırsızlık</div><div class="val" id="pCaught">0</div><div class="sub" id="pCaughtSub">Yanlış: 0 • Bekleyen: 0</div></div>
      <div class="kpi"><div class="lbl">Filo Doğruluk Oranı</div><div class="val" id="pPrec">—</div><div class="sub" id="pPrecSub">Etiketlenen alarmlardan</div></div>
      <div class="kpi"><div class="lbl">7g Tahmini Kurtarılan</div><div class="val" id="pSaved">₺0</div><div class="sub" id="pSavedSub">Aylık tahmini: ₺0</div></div>
    </div>

    <div class="card">
      <h2>
        <span>Pilot Marketler — Tek Tıkla Canlı Rapor, PDF &amp; WhatsApp Özeti</span>
        <div class="actions">
          <button class="btn btn-sm btn-primary" onclick="bulkCmd('push_pilot_report',{})">📡 Tüm Pilotlardan Canlı Rapor Çek</button>
          <button class="btn btn-sm" onclick="exportPilotCsv()">⬇ Pilot Özeti (CSV)</button>
        </div>
      </h2>
      <p style="color:var(--muted);font-size:0.81rem;margin-bottom:10px;">Her pilot market bilgisayarı her 60 saniyede bir <strong>yüzsüz / görüntüsüz / KVKK-uyumlu</strong> özet metrikleri şifreli olarak buraya iletir. Market sahibine sunacağın raporu tek tıkla PDF veya WhatsApp mesajı olarak alabilirsin.</p>
      <div class="toolbar">
        <input id="qPilot" placeholder="Pilot market adı, lisans ID veya sektör ara..." oninput="renderPilotTab()" style="flex:1;min-width:220px;" />
      </div>
      <table>
        <thead><tr><th>Mağaza</th><th>Bugün (Top/Doğru/Yanlış)</th><th>7 Gün (Top/Doğru/Yanlış)</th><th>Doğruluk</th><th>Kurtarılan (7g)</th><th>En Riskli Saat</th><th>AI Motor &amp; Hız</th><th>Rapor İşlemleri</th></tr></thead>
        <tbody id="pilotTbody"><tr><td colspan="8" style="color:var(--muted);">Henüz pilot raporu göndermiş mağaza yok.</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h2><span>Tüm Pilot Marketlerde En Sık Yanlış Alarm Nedenleri (7 Gün)</span><span style="font-size:0.78rem;color:var(--muted);">Uzaktan ince ayar öncelik listesi</span></h2>
      <div id="pilotFaWrap"><div style="color:var(--muted);font-size:0.84rem;">Henüz yanlış alarm nedeni kaydedilmedi.</div></div>
    </div>
  </div>

  <!-- TAB 2: LICENSES + PER-LICENSE TELEGRAM QR -->
  <div id="tab-licenses" class="panel">
    <div class="card">
      <h2>Yeni Lisans Üret / Kaydet (Her Lisansa Özel Telegram QR Otomatik Hazırlanır)</h2>
      <div class="form-grid">
        <div><label>Mağaza / İşletme Adı</label><input id="fStore" placeholder="Örn: Yıldız Market" /></div>
        <div><label>E-posta (İsteğe Bağlı)</label><input id="fEmail" placeholder="patron@market.com" /></div>
        <div><label>Paket (Tier)</label>
          <select id="fTier" onchange="onTierPick()"><option value="STD">STD (4 Kam)</option><option value="PRO" selected>PRO (8 Kam)</option><option value="ENT">ENT (64 Kam)</option><option value="LFT">LFT (Ömür Boyu)</option><option value="TRL">TRL (14g Deneme)</option></select>
        </div>
        <div><label>Günlük Gemini VLM Kotası</label><input id="fQuota" type="number" value="250" min="0" max="50000" /></div>
        <div><label>Süre (Gün)</label><input id="fDays" type="number" value="31" min="1" max="36500" /></div>
        <div><label>Mevcut Lisans ID / Anahtar</label><input id="fKey" placeholder="Boşsa yeni üretir" /></div>
        <div><label>HWID Kilidi</label><input id="fHwid" placeholder="Boş = tüm PC'ler" /></div>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;">
        <button class="btn btn-primary" onclick="createLicense()">+ Lisansı Üret &amp; Kaydet</button>
        <button class="btn" onclick="exportLicensesCsv()">⬇ Lisans Listesi (CSV)</button>
      </div>
      <div id="licMsg" class="msg"></div>
    </div>

    <div class="card">
      <h2>
        <span>Kayıtlı Lisanslar — Süre Uzatma, Tam Yönetim &amp; Telegram QR</span>
        <div class="actions">
          <button class="btn btn-sm btn-green" onclick="bulkExtendSelected(30)">⏱️ Seçililere +30g</button>
          <button class="btn btn-sm btn-cyan" onclick="bulkExtendSelected(90)">⏱️ Seçililere +90g</button>
          <button class="btn btn-sm btn-primary" onclick="bulkExtendAllActive(30)">🌐 Tüm Aktiflere +30g</button>
        </div>
      </h2>
      <div class="toolbar">
        <input id="qLic" placeholder="Lisans ID, mağaza, e-posta veya HWID ara..." oninput="renderLicenses()" style="flex:1;min-width:220px;" />
        <div class="seg" id="licSeg">
          <button class="active" onclick="setLicFilter('all',this)">Tümü</button>
          <button onclick="setLicFilter('active',this)">Aktif</button>
          <button onclick="setLicFilter('expiring',this)">Yakında Dolan</button>
          <button onclick="setLicFilter('expired',this)">Süresi Dolan</button>
          <button onclick="setLicFilter('suspended',this)">Askıda</button>
          <button onclick="setLicFilter('revoked',this)">İptal</button>
        </div>
      </div>
      <table>
        <thead><tr><th style="width:28px;"><input type="checkbox" class="chk" id="licSelAll" onchange="toggleSelectAllLic(this.checked)" title="Tümünü seç"/></th><th>ID / Paket / Anahtar</th><th>Mağaza &amp; İletişim</th><th>Durum</th><th>Bitiş &amp; Kalan Süre</th><th>Telegram Sohbeti</th><th>Bugün VLM / Kota</th><th>İşlemler</th></tr></thead>
        <tbody id="licTbody"><tr><td colspan="8" style="color:var(--muted);">Kayıtlı lisans yok.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 3: CLOUD EVIDENCE ARCHIVE -->
  <div id="tab-evidence" class="panel">
    <div class="card">
      <h2><span>Şifreli Alarm Yedekleri</span><span id="evQuotaLbl" style="font-size:0.8rem;color:var(--muted);">0 MB / 40 GB</span></h2>
      <p style="color:var(--muted);font-size:0.82rem;line-height:1.55;margin-bottom:12px;">Yalnız sunucu yedeğini açan mağazaların yüzleri kapatılmış ve şifrelenmiş alarmları burada en geç 30 gün saklanır. Her izleme denetim kaydına yazılır.</p>
      <div class="toolbar">
        <input id="qEv" placeholder="Mağaza, kamera veya sebep ara..." oninput="renderEvidence()" style="flex:1;min-width:220px;" />
        <select id="fEvStore" onchange="renderEvidence()"><option value="">Tüm Mağazalar</option></select>
        <select id="fEvSort" onchange="renderEvidence()">
          <option value="newest">En Yeni</option>
          <option value="conf">En Yüksek Güven</option>
          <option value="size">En Büyük Boyut</option>
        </select>
      </div>
      <div id="evGrid" class="ev-grid"><div style="color:var(--muted);font-size:0.86rem;">Yedeklenmiş alarm yok.</div></div>
    </div>
  </div>

  <!-- TAB 4: 7-DAY ANALYTICS & COST -->
  <div id="tab-vlm" class="panel">
    <div class="card">
      <h2>
        <span>⚖️ Global Gemini Havuzu &amp; Aktif Lisanslara Otomatik Bölüştürme</span>
        <span id="poolBadge" class="pill pill-cyan">Yükleniyor...</span>
      </h2>
      <p style="color:var(--muted);font-size:0.82rem;margin-bottom:12px;">
        Gemini API toplam günlük hakkını buraya gir; Hub bu havuzu <b>aktif lisans sayısına otomatik böler</b>. Yeni lisans açıldığında veya iptal edildiğinde tüm mağazaların günlük payı anında yeniden hesaplanır ve toplam kullanım asla havuzu aşmaz.
      </p>
      <div class="form-grid">
        <div><label>Toplam Günlük Gemini Limiti (RPD)</label><input id="pGlobalLim" type="number" value="1500" min="0" max="500000" /></div>
        <div><label>Otomatik Bölüştürme</label>
          <select id="pAutoSplit">
            <option value="1">Açık (Aktif lisanslara eşit böl)</option>
            <option value="0">Kapalı (Her lisans kendi sabit kotasını kullanır)</option>
          </select>
        </div>
        <div><label>Sabit Limitli Özel Lisans ID'leri (virgülle)</label><input id="pPinned" placeholder="Örn: DEV-LOCAL-PC" /></div>
      </div>
      <div id="poolStatsBox" class="metric-box" style="margin:10px 0 12px;font-size:0.82rem;color:var(--muted);">Havuz durumu yükleniyor...</div>
      <div class="actions" style="margin-bottom:10px;">
        <button class="btn btn-primary" onclick="saveVlmPool()">💾 Havuz &amp; Bölüştürmeyi Kaydet</button>
        <button class="btn btn-cyan" onclick="allocateVlmQuick('reset_all_auto')">⚖️ Tüm Lisansları Eşit Bölüşüme Döndür</button>
      </div>
      <div id="poolMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2><span>⚡ Tek Tıkla Uzaktan Gemini API Kotası Atama (Pilot Mağazaya %100 Ver)</span><span class="pill pill-ok">Anında Geçerli</span></h2>
      <p style="color:var(--muted);font-size:0.81rem;margin-bottom:10px;">Seçtiğin pilot mağazaya veya lisansa toplam Gemini API hakkının <b>tamamını (%100)</b>, yarısını ya da istediğin tam günlük sayıyı uzaktan tek tıkla atayabilirsin. Mağaza PC yeniden başlamadan anında geçerli olur.</p>
      <div class="form-grid">
        <div><label for="allocTarget">Hedef Lisans veya Bağlı Mağaza</label><select id="allocTarget"><option value="">Seçin...</option></select></div>
        <div><label for="allocExact">Özel Günlük İstek Sayısı</label><input id="allocExact" type="number" value="1500" min="0" max="500000" /></div>
      </div>
      <div class="actions">
        <button class="btn btn-amber" onclick="allocateVlmQuick('give_all')">🔥 Tüm API Havuzunu Buna Ver (%100)</button>
        <button class="btn btn-cyan" onclick="allocateVlmQuick('percent', 75)">%75 Ver</button>
        <button class="btn btn-cyan" onclick="allocateVlmQuick('percent', 50)">%50 Ver</button>
        <button class="btn btn-primary" onclick="allocateVlmQuick('exact')">🎯 Özel Sayıyı Ata</button>
        <button class="btn" onclick="allocateVlmQuick('reset_auto')">⚖️ Oto Bölüşüme Al</button>
      </div>
      <div id="allocMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2><span>🧮 Canlı Gemini API Kota &amp; Maliyet Simülatörü (gemini-3.1-flash-lite)</span><span class="pill pill-cyan">$0.25/1M in • $1.50/1M out</span></h2>
      <div class="form-grid">
        <div><label>Aktif Mağaza Sayısı</label><input id="simStores" type="number" value="10" min="1" max="5000" oninput="renderVlmSimulator()" /></div>
        <div><label>Toplam Günlük API Havuzu (RPD)</label><input id="simPool" type="number" value="1500" min="100" max="500000" oninput="renderVlmSimulator()" /></div>
        <div><label>Mağaza Başı Günlük Ort. Çağrı</label><input id="simAvg" type="number" value="45" min="1" max="1000" oninput="renderVlmSimulator()" /></div>
        <div><label>USD/TL Kuru</label><input id="simUsd" type="number" value="38.5" step="0.5" min="1" max="200" oninput="renderVlmSimulator()" /></div>
      </div>
      <div id="simOut" class="sim-grid"></div>
    </div>
    <div class="card">
      <h2><span>Son 7 Günlük Gemini VLM Çağrı, Hırsızlık Onayı &amp; Maliyet Grafiği</span><span id="vlm7Summary" style="font-size:0.82rem;color:var(--cyan);"></span></h2>
      <div id="vlmChart" class="chart-wrap"></div>
    </div>
    <div class="card">
      <h2><span>Bugünkü Kalıcı Gemini VLM Dağılımı</span><button class="btn btn-sm" onclick="exportVlmCsv()">⬇ VLM CSV</button></h2>
      <table>
        <thead><tr><th>Kimlik</th><th>Paket</th><th>Mağaza</th><th>Çağrı</th><th>Hırsızlık Onayı</th><th>Elenen (Normal)</th><th>Stage-2 Pro</th><th>Tahmini Maliyet</th><th>Son Çağrı</th></tr></thead>
        <tbody id="vlmTbody"><tr><td colspan="9" style="color:var(--muted);">Bugün henüz VLM çağrısı yok.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 5: SETTINGS + AUDIT -->
  <div id="tab-settings" class="panel">
    <div class="card">
      <h2>Merkezi Telegram Botu &amp; 7/24 Kesinti Gözcüsü <span id="botUserPill" class="pill pill-cyan">Bot kontrol ediliyor</span></h2>
      <p style="color:var(--muted);font-size:0.82rem;margin-bottom:12px;">Buraya girdiğin Bot Token hem 7/24 elektrik/internet kesintisi uyarılarında hem de her yeni lisans için üretilen <b>QR Kodlu Hızlı Telegram Kurulumunda</b> kullanılır.</p>
      <div class="form-grid">
        <div><label>Merkezi Telegram Bot Token</label><input id="sTgTok" type="password" placeholder="Değiştirmek için yeni BotFather token girin" /></div>
        <div><label>Yönetici Gözcü Chat ID (Kesinti Uyarıları)</label><input id="sTgChat" placeholder="Örn: -1001234567890" /></div>
        <div><label>Çevrimdışı Alarm Süresi (sn)</label><input id="sOffSec" type="number" value="180" min="60" max="3600" /></div>
        <div><label>Kanıt Arşivi Maks. Disk (GB)</label><input id="sMaxGb" type="number" value="40" min="1" max="50" /></div>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button class="btn btn-primary" onclick="saveSettings()">💾 Ayarları Kaydet</button>
        <button class="btn btn-green" onclick="testTelegram()">📨 Test Mesajı Gönder</button>
      </div>
      <div id="setMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2>
        <span>🚀 Ed25519 İmzalı Uzaktan Güncelleme Merkezi (OTA Kod &amp; Model)</span>
        <button class="btn btn-sm btn-primary" onclick="bulkCmd('ota_check',{})">🚀 Tüm Filoyu Şimdi Güncelle</button>
      </h2>
      <p style="color:var(--muted);font-size:0.82rem;margin-bottom:10px;"><code>ai_engine/</code> veya <code>web_ui/</code> dosyalarını içeren <code>.zip</code> paketini yükle; Central Hub paketi Ed25519 ile imzalar. Mağaza PC'si imzayı + SHA-256'yı + Python sözdizimini doğrular, hata çıkarsa <b>otomatik olarak önceki sürüme geri döner (rollback)</b>.</p>
      <div id="otaStatusBox" class="metric-box" style="margin-bottom:12px;font-size:0.82rem;color:var(--muted);">Henüz yayınlanmış OTA paketi yok.</div>
      <div class="form-grid">
        <div><label>Yeni Sürüm Etiketi</label><input id="otaVer" placeholder="Örn: 2.7.1" /></div>
        <div><label>Sürüm Notu</label><input id="otaNotes" placeholder="Örn: Uzak kamera ince ayarı + yeni kural" /></div>
        <div><label>OTA ZIP Paketi (.py / web_ui)</label><input id="otaFile" type="file" accept=".zip" /></div>
      </div>
      <button class="btn btn-green" onclick="publishOtaBundle()">🔐 Ed25519 İmzala &amp; Yayınla</button>
      <div id="otaMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2>
        <span>💾 Veritabanı Motoru (PostgreSQL 17 / SQLite), Şifreli Yedek &amp; HTTPS</span>
        <button class="btn btn-sm btn-green" onclick="runHubBackupNow()">💾 Şimdi Şifreli Yedek Al</button>
      </h2>
      <div class="pilot-grid" style="margin-bottom:0;">
        <div class="metric-box">
          <h3><span id="dbEngineTitle">Veritabanı Sağlığı</span><span id="dbEngineBadge" class="pill pill-ok">Kontrol ediliyor</span></h3>
          <div id="dbHealthInfo" style="font-size:0.81rem;color:var(--muted);line-height:1.6;">Yükleniyor...</div>
        </div>
        <div class="metric-box">
          <h3><span>Son Doğrulanmış Şifreli Yedek</span><span id="bkBadge" class="pill pill-cyan">Kontrol ediliyor</span></h3>
          <div id="bkInfo" style="font-size:0.81rem;color:var(--muted);line-height:1.55;">Yükleniyor...</div>
        </div>
        <div class="metric-box">
          <h3><span>HTTPS &amp; Alan Adı Durumu</span><span id="domBadge" class="pill pill-cyan">Ed25519 Pinned TLS</span></h3>
          <div id="domInfo" style="font-size:0.8rem;color:var(--muted);line-height:1.55;">Alan adı bağladığında tek komutla ücretsiz Let's Encrypt sertifikası aktif olur:<br/><code>sudo bash /opt/ghost-hub/enable_domain_tls.sh hub.alanadin.com mail@alanadin.com</code></div>
        </div>
      </div>
      <div id="bkMsg" class="msg"></div>
    </div>
    <div class="card">
      <h2>Mağaza Bağlantı Adresleri (Tek Tıkla Kopyala)</h2>
      <div class="ep-row"><span><strong>VLM Gateway:</strong> <code id="uVlm"></code></span><button class="btn btn-sm" onclick="copyById('uVlm')">Kopyala</button></div>
      <div class="ep-row"><span><strong>Heartbeat &amp; Uzaktan Komut:</strong> <code id="uHb"></code></span><button class="btn btn-sm" onclick="copyById('uHb')">Kopyala</button></div>
      <div class="ep-row"><span><strong>Bulut Kanıt Yükleme:</strong> <code id="uEv"></code></span><button class="btn btn-sm" onclick="copyById('uEv')">Kopyala</button></div>
      <div class="ep-row"><span><strong>Online Lisans Sync:</strong> <code id="uSync"></code></span><button class="btn btn-sm" onclick="copyById('uSync')">Kopyala</button></div>
      <div class="ep-row" style="border-bottom:none;"><span><strong>OTA Güncelleme Manifesti:</strong> <code id="uOta"></code></span><button class="btn btn-sm" onclick="copyById('uOta')">Kopyala</button></div>
    </div>
    <div class="card">
      <h2><span>Yönetici Denetim Kaydı (Audit Log)</span><input id="qAudit" placeholder="İşlem, hedef veya detay ara..." oninput="renderAudit()" style="width:240px;" /></h2>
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
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap;">
      <strong id="vidTitle">Kanıt Klibi</strong>
      <div class="actions">
        <button class="btn btn-sm" onclick="setVidRate(0.5)">0.5x</button>
        <button class="btn btn-sm btn-cyan" onclick="setVidRate(1.0)">1x</button>
        <button class="btn btn-sm" onclick="setVidRate(1.5)">1.5x</button>
        <button class="btn btn-sm" onclick="stepVid(-0.125)">◀ Kare</button>
        <button class="btn btn-sm" onclick="stepVid(0.125)">Kare ▶</button>
        <a id="vidDl" class="btn btn-sm btn-green" download style="text-decoration:none;">⬇ İndir</a>
        <button class="btn btn-sm btn-red" onclick="closeVideo()">✕</button>
      </div>
    </div>
    <video id="vidEl" controls playsinline style="width:100%;max-height:66vh;border-radius:10px;background:#000;"></video>
    <div id="vidSub" style="margin-top:8px;font-size:0.84rem;color:var(--muted);"></div>
  </div>
</div>

<!-- Store Remote Control Modal -->
<div id="storeModal" class="modal" onclick="if(event.target===this) closeStoreModal()">
  <div class="modal-inner" style="max-width:650px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <strong id="smTitle">Mağaza Uzaktan Komuta</strong>
      <button class="btn btn-sm" onclick="closeStoreModal()">✕ Kapat</button>
    </div>
    <div id="smMeta" style="font-size:0.82rem;color:var(--muted);margin-bottom:12px;"></div>

    <div class="metric-box" style="margin-bottom:12px;">
      <h3><span>⏱️ Uzaktan Deneme Süresi &amp; Kamera Limiti Artır</span><span id="smExpPill" class="pill pill-cyan">—</span></h3>
      <div class="quick-ext-row">
        <button class="btn btn-sm btn-green" onclick="extendStoreTrial(7)">+7 Gün</button>
        <button class="btn btn-sm btn-green" onclick="extendStoreTrial(14)">+14 Gün</button>
        <button class="btn btn-sm btn-green" onclick="extendStoreTrial(30)">+30 Gün</button>
        <button class="btn btn-sm btn-cyan" onclick="extendStoreTrial(90)">+90 Gün</button>
        <button class="btn btn-sm btn-primary" onclick="extendStoreTrial(365)">+1 Yıl</button>
        <button class="btn btn-sm btn-amber" onclick="extendStoreTrial(30, 64)">🏪 64 Kamera Pilot Aç (+30g)</button>
      </div>
      <div class="form-grid" style="margin-bottom:6px;">
        <div><label>Özel Eklenecek Gün</label><input id="smTrialDays" type="number" value="30" min="1" max="36500" /></div>
        <div><label>Maks. Kamera Limiti (0 = değiştirme)</label><input id="smTrialCams" type="number" value="64" min="0" max="99" /></div>
      </div>
      <button class="btn btn-sm btn-primary" onclick="extendStoreTrial(Number(document.getElementById('smTrialDays').value||30), Number(document.getElementById('smTrialCams').value||0))">🚀 Uzaktan Deneme / Kamera Limitini Uygula</button>
    </div>

    <div class="metric-box" style="margin-bottom:12px;">
      <h3><span>🤖 Uzaktan Gemini API Kotası (Bu Mağaza)</span><span class="pill pill-ok">Anında Geçerli</span></h3>
      <div class="actions" style="margin-bottom:8px;">
        <button class="btn btn-sm btn-amber" onclick="allocStoreVlm('give_all')">🔥 Tüm Havuzu Buna Ver (%100)</button>
        <button class="btn btn-sm btn-cyan" onclick="allocStoreVlm('percent', 50)">%50 Ver</button>
        <button class="btn btn-sm" onclick="allocStoreVlm('reset_auto')">⚖️ Eşit Bölüşüme Al</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <input id="smVlmExact" type="number" value="1500" min="0" max="500000" style="width:140px;" />
        <button class="btn btn-sm btn-primary" onclick="allocStoreVlm('exact')">🎯 Tam Bu Sayıyı Ata</button>
      </div>
    </div>

    <div style="margin-bottom:12px;">
      <label>Tespit Hassasiyeti: <strong id="smSensVal" style="color:var(--cyan);">0.65</strong></label>
      <input id="smSens" type="range" min="0.45" max="0.90" step="0.05" value="0.65" oninput="document.getElementById('smSensVal').textContent=this.value" />
      <button class="btn btn-sm btn-primary" style="margin-top:6px;" onclick="sendModalSens()">🎚️ Hassasiyeti Mağazaya Gönder</button>
    </div>
    <div style="margin-bottom:12px;">
      <label>Hızlı Uzaktan Aksiyonlar</label>
      <div class="actions">
        <button class="btn btn-sm btn-amber" onclick="sendModalCmd('mute_alerts',{minutes:30})">🔇 30 dk Sustur</button>
        <button class="btn btn-sm btn-amber" onclick="sendModalCmd('mute_alerts',{minutes:120})">🔇 2 Sa Sustur</button>
        <button class="btn btn-sm btn-green" onclick="sendModalCmd('unmute_alerts',{})">🔔 Bildirimi Aç</button>
        <button class="btn btn-sm btn-cyan" onclick="sendModalCmd('request_summary',{})">📊 Anlık Özet</button>
        <button class="btn btn-sm btn-primary" onclick="sendModalCmd('ota_check',{})">🚀 OTA Güncelle</button>
        <button class="btn btn-sm btn-amber" onclick="if(STATE.activeStore){closeStoreModal();openLogsModal(STATE.activeStore.store_id);}">🩺 Sorunlar &amp; Loglar</button>
        <button class="btn btn-sm btn-red" onclick="if(confirm('Mağaza motoru yeniden başlatılsın mı?')) sendModalCmd('restart_service',{})">⟳ Servisi Yeniden Başlat</button>
      </div>
    </div>
    <div>
      <label for="smNotes">Yönetici Mağaza Notu (Şifreli Saklanır)</label>
      <textarea id="smNotes" rows="3" placeholder="Örn: Kadıköy şube, 50 kamera, pilot kurulum..."></textarea>
      <button class="btn btn-sm btn-green" style="margin-top:8px;" onclick="saveModalNotes()">💾 Notu Kaydet</button>
    </div>
  </div>
</div>

<!-- Per-Store Remote Diagnostic Logs & Problem Center Modal (KVKK-Safe, Secret-Scrubbed) -->
<div id="logsModal" class="modal" onclick="if(event.target===this) closeLogsModal()">
  <div class="modal-inner" style="max-width:980px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
      <div>
        <strong id="lmTitle" style="font-size:1.08rem;">🩺 Pilot Market Sorun Merkezi &amp; Canlı Tanı Logları</strong>
        <div id="lmSub" style="font-size:0.78rem;color:var(--muted);margin-top:2px;"></div>
      </div>
      <div class="actions">
        <button class="btn btn-sm btn-amber" onclick="pullLiveLogs()">🚨 Tüm Sorunları &amp; 300 Logu Çek</button>
        <button class="btn btn-sm btn-cyan" onclick="copyStoreLogs()">📋 Log Kopyala</button>
        <button class="btn btn-sm btn-green" onclick="downloadStoreLogs()">⬇ .log</button>
        <button class="btn btn-sm btn-primary" onclick="downloadProblemBundle()">📦 Sorun Paketi (.json)</button>
        <button class="btn btn-sm btn-red" onclick="closeLogsModal()">✕</button>
      </div>
    </div>
    <div id="lmProblems" style="margin-bottom:10px;"></div>
    <div id="lmMeta" style="margin-bottom:10px;"></div>
    <div class="toolbar" style="margin-bottom:8px;">
      <input id="qLogs" placeholder="Log satırlarında ara (ERROR, kamera, RTSP, OpenVINO, RAM...)..." oninput="renderLogsLines()" style="flex:1;min-width:200px;" />
      <div class="seg" id="logSeg">
        <button class="active" onclick="setLogFilter('all',this)">Tümü</button>
        <button onclick="setLogFilter('warn',this)">Uyarı &amp; Hata</button>
        <button onclick="setLogFilter('err',this)">Sadece Hata</button>
      </div>
    </div>
    <pre id="lmPre" style="background:#040812;border:1px solid var(--border);border-radius:10px;padding:12px;max-height:46vh;overflow:auto;font-family:Consolas,monospace;font-size:0.76rem;line-height:1.45;color:#cbd5e1;white-space:pre-wrap;word-break:break-word;"></pre>
  </div>
</div>

<!-- Per-Store Executive Pilot Report Modal -->
<div id="pilotModal" class="modal" onclick="if(event.target===this) closePilotModal()">
  <div class="modal-inner" style="max-width:920px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
      <div>
        <strong id="pmTitle" style="font-size:1.08rem;">📊 Pilot Market Raporu</strong>
        <div id="pmSub" style="font-size:0.79rem;color:var(--muted);margin-top:2px;"></div>
      </div>
      <div class="actions">
        <button class="btn btn-sm btn-primary" onclick="pullLivePilotReport()">📡 Canlı Çek</button>
        <button class="btn btn-sm btn-green" onclick="printPilotReport()">🖨️ Müşteri PDF / Yazdır</button>
        <button class="btn btn-sm btn-cyan" onclick="copyPilotWhatsapp()">💬 WhatsApp Özeti</button>
        <button class="btn btn-sm" onclick="downloadPilotJson()">⬇ JSON</button>
        <button class="btn btn-sm btn-red" onclick="closePilotModal()">✕</button>
      </div>
    </div>
    <div id="pmBody"></div>
  </div>
</div>

<!-- Per-License Full Edit & Expiry Extension Modal -->
<div id="licEditModal" class="modal" onclick="if(event.target===this) closeLicModal()">
  <div class="modal-inner" style="max-width:680px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap;">
      <div>
        <strong id="leTitle" style="font-size:1.06rem;">🔑 Lisans Yönetimi &amp; Süre Uzatma</strong>
        <div id="leSub" style="font-size:0.78rem;color:var(--muted);margin-top:2px;"></div>
      </div>
      <button class="btn btn-sm" onclick="closeLicModal()">✕ Kapat</button>
    </div>

    <div class="metric-box" style="margin-bottom:12px;">
      <h3><span>⏱️ Hızlı Süre Uzatma (Tek Tıkla)</span><span id="leExpPreview" class="pill pill-ok">—</span></h3>
      <div class="quick-ext-row">
        <button class="btn btn-sm btn-green" type="button" onclick="quickAddLicDays(7)">+7 Gün</button>
        <button class="btn btn-sm btn-green" type="button" onclick="quickAddLicDays(15)">+15 Gün</button>
        <button class="btn btn-sm btn-green" type="button" onclick="quickAddLicDays(30)">+30 Gün (1 Ay)</button>
        <button class="btn btn-sm btn-cyan" type="button" onclick="quickAddLicDays(90)">+90 Gün (3 Ay)</button>
        <button class="btn btn-sm btn-cyan" type="button" onclick="quickAddLicDays(180)">+180 Gün (6 Ay)</button>
        <button class="btn btn-sm btn-primary" type="button" onclick="quickAddLicDays(365)">+365 Gün (1 Yıl)</button>
        <button class="btn btn-sm btn-amber" type="button" onclick="setLicLifetime()">∞ Ömür Boyu</button>
      </div>
      <div class="form-grid" style="margin-bottom:0;">
        <div>
          <label for="leExpDate">Tam Bitiş Tarihi (Takvimden Seç)</label>
          <input id="leExpDate" type="date" oninput="onLicDatePicked()" />
        </div>
        <div>
          <label for="leStatus">Lisans Durumu</label>
          <select id="leStatus">
            <option value="active">✅ Aktif</option>
            <option value="suspended">⏸️ Askıda (Geçici Durdur)</option>
            <option value="revoked">🚫 İptal Edildi</option>
          </select>
        </div>
      </div>
    </div>

    <div class="form-grid">
      <div><label for="leStore">Mağaza / İşletme Adı</label><input id="leStore" /></div>
      <div><label for="leEmail">E-posta</label><input id="leEmail" /></div>
      <div><label for="leTier">Paket (Tier)</label>
        <select id="leTier" onchange="onLeTierChange()">
          <option value="TRL">TRL (Deneme)</option>
          <option value="STD">STD (4 Kam)</option>
          <option value="PRO">PRO (8 Kam)</option>
          <option value="ENT">ENT (64 Kam)</option>
          <option value="LFT">LFT (Ömür Boyu)</option>
        </select>
      </div>
      <div><label for="leCams">Maks. Kamera</label><input id="leCams" type="number" min="1" max="256" /></div>
      <div><label for="leQuota">Günlük Gemini VLM Kotası</label><input id="leQuota" type="number" min="0" max="500000" /></div>
      <div>
        <label for="leHwid">HWID Kilidi <button type="button" class="btn btn-sm" style="padding:1px 6px;margin-left:6px;font-size:0.68rem;" onclick="document.getElementById('leHwid').value='';toast('HWID temizlendi — kaydetmeye basın')">🔓 Sıfırla</button></label>
        <input id="leHwid" placeholder="Boş = tüm bilgisayarlar" />
      </div>
    </div>

    <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;padding:8px 11px;background:var(--bg2);border:1px solid var(--border);border-radius:9px;flex-wrap:wrap;justify-content:space-between;">
      <div style="display:flex;align-items:center;gap:8px;">
        <input type="checkbox" id="lePinned" class="chk" />
        <label for="lePinned" style="margin:0;cursor:pointer;font-size:0.81rem;color:var(--text);"><strong>Sabit Kota (Pinned):</strong> Otomatik havuz bölüştürmeden muaf tut.</label>
      </div>
      <button type="button" class="btn btn-sm btn-amber" onclick="giveAllVlmToEditLic()">🔥 Tüm API Havuzunu Buna Ver (%100)</button>
    </div>

    <div style="margin-bottom:12px;">
      <label for="leReason">Askı / İptal Sebebi (İsteğe Bağlı)</label>
      <input id="leReason" placeholder="Örn: Ödeme bekleniyor / İade edildi" />
    </div>

    <div id="leKeyBox" style="display:none;margin-bottom:12px;background:#070d1b;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:0.74rem;word-break:break-all;" class="mono"></div>
    <div id="leMsg" class="msg" style="margin-bottom:10px;"></div>

    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="actions">
        <button class="btn btn-sm btn-cyan" type="button" onclick="if(STATE.editLicId){closeLicModal();openQrModal(STATE.editLicId);}">📱 Telegram QR</button>
        <button class="btn btn-sm btn-green" type="button" onclick="if(STATE.editLicId) copyHandover(STATE.editLicId)">💬 WhatsApp Teslim</button>
        <button class="btn btn-sm btn-red" type="button" onclick="deleteLicFromModal()">🗑️ Lisansı Sil</button>
      </div>
      <div class="actions">
        <button class="btn" type="button" onclick="closeLicModal()">Vazgeç</button>
        <button class="btn btn-primary" type="button" onclick="saveLicModal()">💾 Değişiklikleri Kaydet</button>
      </div>
    </div>
  </div>
</div>

<!-- Per-License Telegram QR Modal -->
<div id="qrModal" class="modal" onclick="if(event.target===this) closeQrModal()">
  <div class="modal-inner" style="max-width:540px;text-align:center;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;text-align:left;">
      <strong id="qrTitle">📱 Lisansa Özel Telegram QR Kurulumu</strong>
      <button class="btn btn-sm" onclick="closeQrModal()">✕ Kapat</button>
    </div>
    <p id="qrSub" style="font-size:0.82rem;color:var(--muted);margin-bottom:12px;text-align:left;"></p>
    <div class="seg" style="margin-bottom:14px;">
      <button id="qrModeGrp" class="active" onclick="setQrMode('group')">👥 Mağaza Grubu (Önerilen)</button>
      <button id="qrModePriv" onclick="setQrMode('private')">👤 Patron Özel Sohbet</button>
    </div>
    <div style="margin:6px 0 12px;">
      <div class="qr-stage" id="qrCanvasWrap"></div>
    </div>
    <div id="qrUrlBox" class="mono" style="word-break:break-all;background:var(--bg2);border:1px solid var(--border);padding:8px 10px;border-radius:8px;margin-bottom:12px;color:#7dd3fc;"></div>
    <div id="qrStatusBox" class="msg" style="text-align:left;margin-bottom:12px;"></div>
    <div class="actions" style="justify-content:center;">
      <button class="btn btn-sm btn-primary" onclick="copyQrLink()">📋 Linki Kopyala</button>
      <button class="btn btn-sm btn-green" onclick="pollQrPair(true)">🔄 Eşleşmeyi Kontrol Et</button>
      <button class="btn btn-sm btn-amber" onclick="rotateQrToken()">♻️ Kodu Yenile</button>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
/* Compact Offline ISO/IEC 18004 QR SVG Generator (Zero CDN) */
(function(root){
  const EXP=new Uint8Array(512),LOG=new Uint8Array(256);
  for(let i=0,x=1;i<255;i++){EXP[i]=x;LOG[x]=i;x<<=1;if(x&256)x^=285;}
  for(let i=255;i<512;i++)EXP[i]=EXP[i-255];
  const gf=(a,b)=>(!a||!b)?0:EXP[LOG[a]+LOG[b]];
  const rsGen=d=>{let p=[1];for(let i=0;i<d;i++){const n=new Array(p.length+1).fill(0);for(let j=0;j<p.length;j++){n[j]^=p[j];n[j+1]^=gf(p[j],EXP[i]);}p=n;}return p;};
  const rsRem=(data,ec)=>{const g=rsGen(ec),r=new Uint8Array(ec);for(let i=0;i<data.length;i++){const f=data[i]^r[0];r.copyWithin(0,1);r[ec-1]=0;for(let j=0;j<ec;j++)r[j]^=gf(g[j+1],f);}return r;};
  const bchV=v=>{let d=v<<12;for(let i=17;i>=12;i--)if((d>>i)&1)d^=0x1f25<<(i-12);return(v<<12)|d;};
  const V=[null,{cap:16,ec:10,g1:[1,16],g2:[0,0],al:[]},{cap:28,ec:16,g1:[1,28],g2:[0,0],al:[6,18]},{cap:44,ec:26,g1:[1,44],g2:[0,0],al:[6,22]},{cap:64,ec:18,g1:[2,32],g2:[0,0],al:[6,26]},{cap:86,ec:24,g1:[2,43],g2:[0,0],al:[6,30]},{cap:108,ec:16,g1:[4,27],g2:[0,0],al:[6,34]},{cap:124,ec:18,g1:[4,31],g2:[0,0],al:[6,22,38]},{cap:154,ec:22,g1:[2,38],g2:[2,39],al:[6,24,42]},{cap:182,ec:22,g1:[3,36],g2:[2,37],al:[6,26,46]},{cap:216,ec:26,g1:[4,43],g2:[1,44],al:[6,28,50]}];
  root.renderQrSvg=function(el,text,px=220){
    const bytes=new TextEncoder().encode(String(text||''));
    let ver=1;while(ver<V.length){const cb=ver>=10?16:8;if(bytes.length<=Math.floor((V[ver].cap*8-4-cb)/8))break;ver++;}
    if(ver>=V.length)ver=V.length-1;
    const info=V[ver],sz=ver*4+17,cb=ver>=10?16:8,take=Math.min(bytes.length,Math.floor((info.cap*8-4-cb)/8));
    const bits=[],pb=(v,l)=>{for(let i=l-1;i>=0;i--)bits.push((v>>i)&1);};
    pb(4,4);pb(take,cb);for(let i=0;i<take;i++)pb(bytes[i],8);
    const mb=info.cap*8;for(let i=0;i<4&&bits.length<mb;i++)bits.push(0);while(bits.length%8)bits.push(0);
    for(let p=0;bits.length<mb;p++)pb((p&1)?0x11:0xec,8);
    const data=new Uint8Array(info.cap);for(let i=0;i<info.cap;i++){let b=0;for(let j=0;j<8;j++)b=(b<<1)|(bits[i*8+j]||0);data[i]=b;}
    const dbs=[],ebs=[];let off=0;
    for(const[c,s]of[info.g1,info.g2])for(let b=0;b<c;b++){const sl=data.slice(off,off+s);off+=s;dbs.push(sl);ebs.push(rsRem(sl,info.ec));}
    const cw=[],ml=Math.max(info.g1[1],info.g2[1]||0);
    for(let i=0;i<ml;i++)for(const b of dbs)if(i<b.length)cw.push(b[i]);
    for(let i=0;i<info.ec;i++)for(const b of ebs)cw.push(b[i]);
    const m=Array.from({length:sz},()=>new Int8Array(sz)),fn=Array.from({length:sz},()=>new Uint8Array(sz));
    const sf=(r,c,dk)=>{if(r>=0&&c>=0&&r<sz&&c<sz){m[r][c]=dk?1:-1;fn[r][c]=1;}};
    const df=(tr,tc)=>{for(let dr=-1;dr<=7;dr++)for(let dc=-1;dc<=7;dc++)sf(tr+dr,tc+dc,dr>=0&&dr<=6&&dc>=0&&dc<=6&&(dr===0||dr===6||dc===0||dc===6||(dr>=2&&dr<=4&&dc>=2&&dc<=4)));};
    df(0,0);df(0,sz-7);df(sz-7,0);
    for(let i=8;i<sz-8;i++){sf(6,i,(i&1)===0);sf(i,6,(i&1)===0);}
    for(const ar of info.al)for(const ac of info.al){if((ar<=8&&ac<=8)||(ar<=8&&ac>=sz-9)||(ar>=sz-9&&ac<=8))continue;for(let dr=-2;dr<=2;dr++)for(let dc=-2;dc<=2;dc++)sf(ar+dr,ac+dc,Math.max(Math.abs(dr),Math.abs(dc))!==1);}
    sf(sz-8,8,true);
    for(let i=0;i<9;i++){if(!fn[8][i])sf(8,i,false);if(!fn[i][8])sf(i,8,false);}
    for(let i=0;i<8;i++){sf(8,sz-1-i,false);sf(sz-1-i,8,false);}
    if(ver>=7){const vb=bchV(ver);for(let i=0;i<18;i++){const dk=((vb>>i)&1)===1,r=Math.floor(i/3),c=sz-11+(i%3);sf(r,c,dk);sf(c,r,dk);}}
    let bi=0,tb=cw.length*8;
    for(let rt=sz-1;rt>=1;rt-=2){if(rt===6)rt=5;for(let v=0;v<sz;v++){const r=(((rt+1)&2)===0)?(sz-1-v):v;for(let dx=0;dx<2;dx++){const c=rt-dx;if(fn[r][c])continue;let b=bi<tb?((cw[bi>>3]>>(7-(bi&7)))&1):0;bi++;if(((r+c)&1)===0)b^=1;m[r][c]=b?1:-1;}}}
    const fmt=0x5412;
    for(let i=0;i<=5;i++)sf(8,i,((fmt>>(14-i))&1)===1);sf(8,7,((fmt>>8)&1)===1);sf(8,8,((fmt>>7)&1)===1);sf(7,8,((fmt>>6)&1)===1);
    for(let i=0;i<6;i++)sf(5-i,8,((fmt>>(5-i))&1)===1);for(let i=0;i<8;i++)sf(8,sz-8+i,((fmt>>(7-i))&1)===1);for(let i=0;i<7;i++)sf(sz-1-i,8,((fmt>>(14-i))&1)===1);
    const pad=4,tot=sz+pad*2;let d='';for(let r=0;r<sz;r++)for(let c=0;c<sz;c++)if(m[r][c]===1)d+=`M${c+pad},${r+pad}h1v1h-1z`;
    el.innerHTML=`<svg xmlns="http://www.w3.org/2000/svg" width="${px}" height="${px}" viewBox="0 0 ${tot} ${tot}" shape-rendering="crispEdges"><rect width="${tot}" height="${tot}" fill="#fff"/><path d="${d}" fill="#090d16"/></svg>`;
  };
})(window);

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const js = s => esc(JSON.stringify(String(s ?? '')));
const fmtTime = ts => ts ? new Date(ts * 1000).toLocaleString('tr-TR') : '—';
const fmtAge = sec => sec < 60 ? `${Math.round(sec)} sn önce` : sec < 3600 ? `${Math.round(sec/60)} dk önce` : `${(sec/3600).toFixed(1)} sa önce`;
const fmtYmd = y => (y && y.length === 8) ? (y === '20991231' ? 'Süresiz' : `${y.slice(6,8)}.${y.slice(4,6)}.${y.slice(0,4)}`) : (y || '—');
const daysUntilYmd = y => { if (!y || y.length !== 8 || y === '20991231') return 9999; const dt = new Date(`${y.slice(0,4)}-${y.slice(4,6)}-${y.slice(6,8)}T23:59:59Z`); return Math.ceil((dt - Date.now()) / 86400000); };

const STATE = { data: null, fleetFilter: 'all', licFilter: 'all', selectedLics: new Set(), editLicId: null, editLicLifetime: false, activeStore: null, pilotStoreId: null, logsStoreId: null, logsData: null, logFilter: 'all', qrData: null, qrMode: 'group', qrTimer: null, refTimer: null };

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.style.display = 'block';
  clearTimeout(t._tm); t._tm = setTimeout(() => { t.style.display = 'none'; }, 3200);
}
async function copyStr(text, label = 'Kopyalandı') {
  try { await navigator.clipboard.writeText(text); toast(`✓ ${label}`); }
  catch { prompt('Kopyalamak için Ctrl+C:', text); }
}
function copyById(id) { copyStr(document.getElementById(id).textContent, 'Adres kopyalandı'); }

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
  if (!res.ok || !d.ok) { msg.className = 'msg err'; msg.textContent = d.error || 'Şifre hatalı.'; return; }
  document.getElementById('loginView').style.display = 'none';
  document.getElementById('appView').style.display = 'block';
  refreshAll();
}
async function doLogout() { await fetch('/admin/logout', { method: 'POST' }); location.reload(); }

function onTierPick() {
  const m = { TRL: [14, 60], STD: [31, 150], PRO: [31, 250], ENT: [31, 800], LFT: [36500, 500] };
  const [d, q] = m[document.getElementById('fTier').value] || [31, 250];
  document.getElementById('fDays').value = d;
  document.getElementById('fQuota').value = q;
}

function renderChart(days) {
  const wrap = document.getElementById('vlmChart');
  if (!days || !days.length) { wrap.innerHTML = '<div style="color:var(--muted);">Veri yok.</div>'; return; }
  const sumCalls = days.reduce((a, b) => a + (b.calls || 0), 0);
  const sumTh = days.reduce((a, b) => a + (b.thefts || 0), 0);
  const sumCost = days.reduce((a, b) => a + Number(b.est_cost_tl || 0), 0);
  document.getElementById('vlm7Summary').textContent = `7 Gün: ${sumCalls} çağrı • ${sumTh} onaylı • ₺${sumCost.toFixed(2)} (Aylık tahmini: ₺${(sumCost * 30 / 7).toFixed(0)})`;
  const maxV = Math.max(10, ...days.map(d => d.calls));
  const W = 780, H = 195, padB = 34, padT = 24, bw = 58, gap = 46;
  const bars = days.map((d, i) => {
    const x = 34 + i * (bw + gap);
    const hAll = Math.round(((H - padB - padT) * d.calls) / maxV);
    const hTh = Math.round(((H - padB - padT) * d.thefts) / maxV);
    const yAll = H - padB - hAll;
    const yTh = H - padB - hTh;
    return `
      <rect x="${x}" y="${yAll}" width="${bw}" height="${Math.max(3, hAll)}" rx="7" fill="url(#gBlue)" opacity="0.92"/>
      ${hTh > 0 ? `<rect x="${x + 13}" y="${yTh}" width="${bw - 26}" height="${Math.max(4, hTh)}" rx="4" fill="#ef4444"/>` : ''}
      <text x="${x + bw/2}" y="${yAll - 6}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="800">${d.calls}</text>
      <text x="${x + bw/2}" y="${H - 16}" text-anchor="middle" fill="#94a3b8" font-size="11">${esc(d.label)}</text>
      <text x="${x + bw/2}" y="${H - 3}" text-anchor="middle" fill="#38bdf8" font-size="9.5">₺${Number(d.est_cost_tl||0).toFixed(2)}</text>`;
  }).join('');
  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:820px;height:auto;">
    <defs><linearGradient id="gBlue" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs>
    <line x1="20" y1="${H-padB}" x2="${W-10}" y2="${H-padB}" stroke="#233356" stroke-width="1"/>
    ${bars}
  </svg>
  <div style="font-size:0.78rem;color:var(--muted);margin-top:6px;">🟦 Toplam VLM Kontrolü &nbsp;&nbsp; 🟥 Onaylanan Hırsızlık &nbsp;&nbsp; 💧 Günlük Tahmini Maliyet (₺)</div>`;
}

function setFleetFilter(mode, btn) {
  STATE.fleetFilter = mode;
  document.querySelectorAll('#fleetSeg button').forEach(b => b.classList.toggle('active', b === btn));
  renderFleet();
}
function renderFleet() {
  const stores = (STATE.data?.stores || []).filter(s => {
    if (STATE.fleetFilter === 'online' && !s.online) return false;
    if (STATE.fleetFilter === 'offline' && s.online) return false;
    const q = (document.getElementById('qFleet').value || '').trim().toLowerCase();
    if (!q) return true;
    return [s.store_name, s.store_id, s.license_id, s.ip_addr, s.notes].some(v => String(v || '').toLowerCase().includes(q));
  });
  const body = document.getElementById('storesTbody');
  body.innerHTML = stores.length ? stores.map(s => {
    const pr = s.pilot_report?.problems || {};
    const pCnt = Number(pr.count || 0);
    const pCrit = Number(pr.critical || 0);
    const probBadge = pCnt > 0
      ? `<div style="margin-top:4px;"><button class="btn btn-sm ${pCrit > 0 ? 'btn-red' : 'btn-amber'}" onclick="openLogsModal(${js(s.store_id)})">🚨 ${pCnt} Sorun</button></div>`
      : `<div style="margin-top:4px;"><span class="pill pill-ok" style="font-size:0.67rem;">✓ Sorunsuz</span></div>`;
    return `
    <tr>
      <td><span class="pill ${s.online ? 'pill-ok' : 'pill-off'}">${s.online ? '● Çevrimiçi' : '● Çevrimdışı'}</span>${probBadge}</td>
      <td><strong>${esc(s.store_name)}</strong>
        <div style="font-size:0.73rem;color:var(--muted);">${esc(s.app_version || 'v2.7')} • ${esc(s.ip_addr)}</div>
        ${s.notes ? `<div style="font-size:0.73rem;color:#fcd34d;margin-top:2px;">📝 ${esc(s.notes)}</div>` : ''}</td>
      <td class="mono">${esc(s.license_id || 'DENEME')}<div style="color:var(--muted);">${esc(s.store_id)}</div></td>
      <td><strong>${s.cameras_online}/${s.cameras_total}</strong></td>
      <td>${Number(s.fps || 0).toFixed(1)}</td>
      <td>CPU %${Math.round(s.cpu_pct||0)} • RAM %${Math.round(s.ram_pct||0)} • ${Number(s.disk_free_gb||0).toFixed(1)} GB</td>
      <td>🚨 ${s.alerts_today} • 👥 ${s.visitors_today}</td>
      <td>${fmtAge(s.age_sec)}</td>
      <td><div class="actions">
        <button class="btn btn-sm btn-amber" onclick="openLogsModal(${js(s.store_id)})">🩺 Sorun/Log</button>
        <button class="btn btn-sm btn-cyan" onclick="openPilotModal(${js(s.store_id)})">📊 Rapor</button>
        <button class="btn btn-sm btn-primary" onclick="openStoreModal(${js(s.store_id)})">⏱️ Süre &amp; API</button>
        <button class="btn btn-sm btn-red" onclick="deleteStore(${js(s.store_id)})">Sil</button>
      </div></td>
    </tr>`;
  }).join('') : '<tr><td colspan="9" style="color:var(--muted);">Eşleşen mağaza bulunamadı.</td></tr>';
}

function setLicFilter(mode, btn) {
  STATE.licFilter = mode;
  document.querySelectorAll('#licSeg button').forEach(b => b.classList.toggle('active', b === btn));
  renderLicenses();
}
function toggleSelectLic(licId, checked) {
  if (checked) STATE.selectedLics.add(licId);
  else STATE.selectedLics.delete(licId);
}
function toggleSelectAllLic(checked) {
  document.querySelectorAll('.lic-row-chk').forEach(el => {
    el.checked = checked;
    toggleSelectLic(el.dataset.lid, checked);
  });
}
function renderLicenses() {
  const lics = (STATE.data?.licenses || []).filter(l => {
    const dl = daysUntilYmd(l.expires_ymd);
    if (STATE.licFilter === 'active' && l.status !== 'active') return false;
    if (STATE.licFilter === 'suspended' && l.status !== 'suspended') return false;
    if (STATE.licFilter === 'revoked' && l.status !== 'revoked') return false;
    if (STATE.licFilter === 'expiring' && !(l.status === 'active' && dl > 0 && dl <= 14)) return false;
    if (STATE.licFilter === 'expired' && !(dl <= 0)) return false;
    const q = (document.getElementById('qLic').value || '').trim().toLowerCase();
    if (!q) return true;
    return [l.license_id, l.store_name, l.email, l.hwid, l.tier].some(v => String(v || '').toLowerCase().includes(q));
  });
  const body = document.getElementById('licTbody');
  body.innerHTML = lics.length ? lics.map(l => {
    const effLim = (l.effective_vlm_limit !== undefined && l.effective_vlm_limit !== null) ? Number(l.effective_vlm_limit) : Number(l.daily_vlm_limit || 0);
    const pct = effLim > 0 ? Math.min(100, Math.round(100 * (l.vlm_used_today || 0) / effLim)) : 100;
    const qTag = l.quota_mode === 'auto' ? ' <span class="pill pill-cyan" style="font-size:0.65rem;">Oto</span>' : (l.quota_mode === 'pinned' ? ' <span class="pill pill-ok" style="font-size:0.65rem;">Sabit</span>' : '');
    const stCls = l.status === 'active' ? 'pill-ok' : l.status === 'suspended' ? 'pill-warn' : 'pill-off';
    const stTxt = l.status === 'active' ? 'Aktif' : l.status === 'suspended' ? 'Askıda' : 'İptal';
    const dl = daysUntilYmd(l.expires_ymd);
    const isLife = l.expires_ymd === '20991231';
    const expPct = isLife ? 100 : Math.max(0, Math.min(100, Math.round((dl / 365) * 100)));
    const expCol = isLife ? '#38bdf8' : dl <= 0 ? '#ef4444' : dl <= 7 ? '#ef4444' : dl <= 30 ? '#f59e0b' : '#10b981';
    const expPill = isLife
      ? `<span class="pill pill-cyan" style="font-size:0.68rem;">∞ Süresiz</span>`
      : dl <= 0
        ? `<span class="pill pill-off" style="font-size:0.68rem;">Süresi Doldu (${Math.abs(dl)}g)</span>`
        : dl <= 14
          ? `<span class="pill pill-warn" style="font-size:0.68rem;">⏳ ${dl} gün kaldı</span>`
          : `<span style="font-size:0.71rem;color:#6ee7b7;">${dl} gün kaldı</span>`;
    const tgPaired = Boolean(l.telegram_chat_id);
    const tgCell = tgPaired
      ? `<span class="pill pill-ok">✓ ${esc(l.telegram_chat_title || l.telegram_chat_id)}</span>`
      : `<span class="pill pill-warn">Bağlı değil</span>`;
    const chk = STATE.selectedLics.has(l.license_id) ? 'checked' : '';
    return `<tr>
      <td><input type="checkbox" class="chk lic-row-chk" data-lid="${esc(l.license_id)}" ${chk} onchange="toggleSelectLic(${js(l.license_id)},this.checked)"/></td>
      <td><strong class="mono">${esc(l.license_id)}</strong> <span class="pill pill-cyan">${esc(l.tier)} • ${l.max_cameras || 8}k</span>
          ${l.license_key ? `<div class="mono" style="color:#6ee7b7;font-size:0.71rem;max-width:190px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(l.license_key)}">${esc(l.license_key)}</div>` : ''}
          <div class="mono" style="color:var(--muted);font-size:0.7rem;">HWID: ${esc(l.hwid || '* (Serbest)')}</div></td>
      <td><strong>${esc(l.store_name || '—')}</strong><div style="font-size:0.74rem;color:var(--muted);">${esc(l.email || '')}</div></td>
      <td><span class="pill ${stCls}">${stTxt}</span>${l.revoke_reason ? `<div style="font-size:0.71rem;color:#fca5a5;">${esc(l.revoke_reason)}</div>` : ''}</td>
      <td class="mono"><div>${esc(fmtYmd(l.expires_ymd))}</div>${expPill}<div class="exp-bar"><div class="exp-bar-in" style="width:${Math.max(4,expPct)}%;background:${expCol};"></div></div></td>
      <td>${tgCell}</td>
      <td><span class="bar-bg"><span class="bar-fill ${pct>=85?'high':''}" style="width:${pct}%"></span></span><span class="mono">${l.vlm_used_today||0}/${effLim}</span>${qTag}</td>
      <td><div class="actions">
        <button class="btn btn-sm btn-primary" onclick="openLicModal(${js(l.license_id)})">✏️ Yönet / Süre</button>
        <button class="btn btn-sm btn-green" onclick="quickExtendLic(${js(l.license_id)},30)">+30g</button>
        <button class="btn btn-sm btn-green" onclick="quickExtendLic(${js(l.license_id)},365)">+1 Yıl</button>
        <button class="btn btn-sm btn-cyan" onclick="openQrModal(${js(l.license_id)})">📱 QR</button>
        ${l.license_key ? `<button class="btn btn-sm" onclick="copyStr(${js(l.license_key)},'Anahtar kopyalandı')" title="Anahtarı Kopyala">📋</button>` : ''}
        <button class="btn btn-sm" onclick="copyHandover(${js(l.license_id)})" title="WhatsApp Teslim Mesajı">💬</button>
      </div></td>
    </tr>`;
  }).join('') : '<tr><td colspan="8" style="color:var(--muted);">Eşleşen lisans bulunamadı.</td></tr>';
}

function renderEvidence() {
  const all = STATE.data?.evidence || [];
  const storeSel = document.getElementById('fEvStore');
  const curStore = storeSel.value;
  const names = [...new Set(all.map(e => e.store_name).filter(Boolean))].sort();
  storeSel.innerHTML = '<option value="">Tüm Mağazalar</option>' + names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
  storeSel.value = names.includes(curStore) ? curStore : '';

  const q = (document.getElementById('qEv').value || '').trim().toLowerCase();
  const sortBy = document.getElementById('fEvSort').value;
  let evs = all.filter(e => {
    if (storeSel.value && e.store_name !== storeSel.value) return false;
    if (!q) return true;
    return [e.store_name, e.camera_name, e.reason, e.clip_id].some(v => String(v || '').toLowerCase().includes(q));
  });
  if (sortBy === 'conf') evs = [...evs].sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
  else if (sortBy === 'size') evs = [...evs].sort((a, b) => (b.size_bytes || 0) - (a.size_bytes || 0));

  const grid = document.getElementById('evGrid');
  grid.innerHTML = evs.length ? evs.map(e => `
    <div class="ev-card">
      ${e.thumb_file ? `<img class="ev-thumb" src="/admin/api/evidence/${esc(e.clip_id)}.jpg" onclick="openVideo(${js(e.clip_id)},${js(e.store_name + ' — ' + e.camera_name)},${js(e.reason)})" alt="Kanıt" />` : '<div class="ev-thumb" style="display:grid;place-items:center;color:var(--muted);">🎬 MP4 Klibi</div>'}
      <div class="ev-body">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <strong>${esc(e.store_name)} • ${esc(e.camera_name)}</strong>
          <span class="pill pill-off">%${Math.round((e.confidence||0)*100)}</span>
        </div>
        <div style="font-size:0.8rem;color:#cbd5e1;">${esc(e.reason)}</div>
        <div style="font-size:0.74rem;color:var(--muted);">${fmtTime(e.created_at)} • ${(Number(e.size_bytes||0)/1024/1024).toFixed(2)} MB</div>
        <div class="actions" style="margin-top:4px;">
          ${e.video_file ? `<button class="btn btn-sm btn-primary" onclick="openVideo(${js(e.clip_id)},${js(e.store_name + ' — ' + e.camera_name)},${js(e.reason)})">▶ İzle</button>` : ''}
          ${e.video_file ? `<a class="btn btn-sm btn-green" href="/admin/api/evidence/${esc(e.clip_id)}.mp4" download="${esc(e.clip_id)}.mp4" style="text-decoration:none;">⬇ MP4</a>` : ''}
          <button class="btn btn-sm btn-red" onclick="deleteEvidence(${js(e.clip_id)})">Sil</button>
        </div>
      </div>
    </div>`).join('') : '<div style="color:var(--muted);font-size:0.86rem;">Eşleşen yedeklenmiş alarm yok.</div>';
}

function renderAudit() {
  const q = (document.getElementById('qAudit').value || '').trim().toLowerCase();
  const aud = (STATE.data?.audit || []).filter(a => !q || [a.actor, a.action, a.target, a.detail].some(v => String(v || '').toLowerCase().includes(q)));
  document.getElementById('auditTbody').innerHTML = aud.length ? aud.map(a => `
    <tr><td class="mono">${fmtTime(a.ts)}</td><td>${esc(a.actor)}</td><td><strong>${esc(a.action)}</strong></td><td class="mono">${esc(a.target)}</td><td style="color:var(--muted);">${esc(a.detail)}</td></tr>`).join('')
    : '<tr><td colspan="5" style="color:var(--muted);">Kayıt yok.</td></tr>';
}

async function refreshAll(manual = false) {
  try {
    const { ok, data } = await api('/admin/api/overview');
    if (!ok || !data.ok) return;
    STATE.data = data;
    document.getElementById('loginView').style.display = 'none';
    document.getElementById('appView').style.display = 'block';
    document.getElementById('lastSyncLbl').textContent = 'Son güncelleme: ' + new Date().toLocaleTimeString('tr-TR');

    const stores = data.stores || [];
    const online = stores.filter(s => s.online).length;
    const offline = stores.length - online;
    document.getElementById('kOnline').textContent = `${online} / ${stores.length}`;
    document.getElementById('kOfflineSub').textContent = offline > 0 ? `⚠️ ${offline} mağaza çevrimdışı!` : 'Tüm mağazalar sağlıklı';

    const lics = data.licenses || [];
    const activeLics = lics.filter(l => l.status === 'active').length;
    const expiringSoon = lics.filter(l => l.status === 'active' && daysUntilYmd(l.expires_ymd) <= 14).length;
    document.getElementById('kLic').textContent = String(activeLics);
    document.getElementById('kLicSub').textContent = expiringSoon ? `⏳ ${expiringSoon} yakında doluyor • ${lics.length - activeLics} pasif` : `${lics.length - activeLics} askıda / iptal`;

    const vlm = data.vlm || {};
    document.getElementById('kVlm').textContent = String(vlm.total_calls || 0);
    document.getElementById('kVlmSub').textContent = `Onaylı: ${vlm.total_thefts || 0} • ₺${Number(vlm.est_cost_tl || 0).toFixed(2)}`;

    const tgCount = data.telegram_paired_count || 0;
    document.getElementById('kTg').textContent = `${tgCount} / ${lics.length}`;
    document.getElementById('kTgSub').textContent = data.telegram_bot_username ? `@${data.telegram_bot_username} QR hazır` : 'Bot Token ayarlanmalı';
    document.getElementById('botUserPill').textContent = data.telegram_bot_username ? `✓ @${data.telegram_bot_username}` : 'Bot Token girilmedi';

    const evSt = data.evidence_storage || {};
    document.getElementById('kEv').textContent = String(evSt.count || 0);
    document.getElementById('kEvSub').textContent = `${evSt.total_mb || 0} MB / ${evSt.max_gb || 40} GB`;
    document.getElementById('evQuotaLbl').textContent = `${evSt.total_mb || 0} MB / ${evSt.max_gb || 40} GB`;

    const sys = data.system || {};
    const db = data.db || {};
    const dbLbl = db.engine === 'postgresql'
      ? `🐘 PostgreSQL ${db.version || '17'} (Havuz: ${db.pool_in_use || 0}/${db.pool_max || 24}, ${db.db_size_mb || 0} MB)`
      : `SQLite WAL (${db.db_size_mb || 0} MB)`;
    const hdrDb = document.getElementById('hdrDbPill');
    if (hdrDb) {
      hdrDb.className = db.engine === 'postgresql' ? 'pill pill-ok' : 'pill pill-cyan';
      hdrDb.textContent = db.engine === 'postgresql' ? `🐘 PG ${db.version || '17'} MVCC` : `SQLite WAL`;
    }
    const dbTitle = document.getElementById('dbEngineTitle');
    const dbBadge = document.getElementById('dbEngineBadge');
    const dbInfo = document.getElementById('dbHealthInfo');
    if (dbInfo) {
      const r = db.rows || {};
      if (dbTitle) dbTitle.textContent = db.engine === 'postgresql' ? `🐘 PostgreSQL ${db.version || '17'} MVCC` : `SQLite ${db.version || ''} WAL`;
      if (dbBadge) {
        dbBadge.className = 'pill pill-ok';
        dbBadge.textContent = db.engine === 'postgresql' ? `Havuz ${db.pool_in_use || 0}/${db.pool_max || 24}` : 'Tek Dosya WAL';
      }
      dbInfo.innerHTML =
        `Boyut: <strong>${db.db_size_mb || 0} MB</strong> • Sürücü: <code>${esc(db.driver || db.mode || 'std')}</code><br/>`
        + `Mağaza: <strong>${r.stores ?? 0}</strong> • Lisans: <strong>${r.licenses ?? 0}</strong> • VLM: <strong>${r.vlm_usage ?? 0}</strong><br/>`
        + `Kanıt: <strong>${r.evidence_clips ?? 0}</strong> • Komut: <strong>${r.store_commands ?? 0}</strong> • Denetim: <strong>${r.audit_log ?? 0}</strong>`;
    }
    renderSummaryStrip(stores, lics, data.vlm_pool || {}, db);
    document.getElementById('kVds').textContent = `RAM %${sys.ram_pct ?? '—'}`;
    document.getElementById('kVdsSub').textContent = `Boş Disk: ${sys.disk_free_gb ?? '—'} GB • ${db.engine === 'postgresql' ? 'PG17 MVCC' : 'SQLite WAL'} • Load: ${sys.load_1m ?? '—'}`;
    document.getElementById('sysBanner').textContent =
      `DB: ${dbLbl} • ` +
      `VLM: ${data.vlm_ready ? 'AKTİF (' + data.vlm_model + ')' : 'Pasif'} • ` +
      `Telegram: ${data.telegram_bot_username ? '@' + data.telegram_bot_username : (data.telegram_ready ? 'AKTİF' : 'Ayarlanmadı')} • ` +
      `İmzalayıcı: ${data.can_issue_keys ? 'Ed25519 HAZIR' : 'Kayıt Modu'}`;

    const origin = location.origin;
    document.getElementById('uVlm').textContent = `${origin}/api/vlm/verify`;
    document.getElementById('uHb').textContent = `${origin}/api/heartbeat`;
    document.getElementById('uEv').textContent = `${origin}/api/evidence/upload`;
    document.getElementById('uSync').textContent = `${origin}/api/license/sync`;
    document.getElementById('uOta').textContent = `${origin}/api/ota/manifest`;

    const otaBox = document.getElementById('otaStatusBox');
    if (data.ota && data.ota.version) {
      const b = data.ota.bundle || {};
      otaBox.innerHTML = `<strong style="color:#6ee7b7;">✓ Yayında: v${esc(data.ota.version)}</strong> • ${data.ota.file_count || 0} dosya • ${(Number(b.size_bytes||0)/1024).toFixed(1)} KB • SHA-256: <code>${esc((b.sha256||'').slice(0,16))}...</code>`
        + (data.ota.release_notes ? `<div style="margin-top:4px;color:#cbd5e1;">📝 ${esc(data.ota.release_notes)}</div>` : '');
    } else {
      otaBox.textContent = 'Henüz yayınlanmış OTA güncelleme paketi yok.';
    }

    const bk = data.backup;
    const bkBadge = document.getElementById('bkBadge');
    const bkInfo = document.getElementById('bkInfo');
    if (bk && bk.ok) {
      bkBadge.className = 'pill pill-ok';
      bkBadge.textContent = '✓ Doğrulandı (OK)';
      bkInfo.innerHTML = `Dosya: <code>${esc(bk.file)}</code> (${bk.size_kb} KB)<br/>Zaman (UTC): <strong>${esc(bk.utc)}</strong> • Saklanan: ${bk.retained_count || 1} kopya • Hedef: ${esc(bk.offsite || 'yerel')}`;
    } else {
      bkBadge.className = 'pill pill-warn';
      bkBadge.textContent = 'Yedek alınmadı';
      bkInfo.textContent = 'Sağ üstten "Şimdi Şifreli Yedek Al" butonuna basarak ilk doğrulanmış yedeği alabilirsin.';
    }
    const domBadge = document.getElementById('domBadge');
    if (data.public_domain) {
      domBadge.className = 'pill pill-ok';
      domBadge.textContent = `✓ https://${data.public_domain}`;
    }

    if (!document.getElementById('sTgChat').value && data.telegram_chat_id) document.getElementById('sTgChat').value = data.telegram_chat_id;
    document.getElementById('sOffSec').value = data.offline_sec || 180;
    document.getElementById('sMaxGb').value = evSt.max_gb || 40;

    renderFleet();
    renderPilotTab();
    renderLicenses();
    renderEvidence();
    renderChart(data.vlm_7d || []);
    renderVlmSimulator();
    populateAllocTargets(lics, stores);
    const vp = data.vlm_pool || {};
    const pBadge = document.getElementById('poolBadge');
    const pBox = document.getElementById('poolStatsBox');
    if (pBadge && pBox) {
      if (document.activeElement?.id !== 'pGlobalLim') document.getElementById('pGlobalLim').value = vp.global_limit || 0;
      if (document.activeElement?.id !== 'pAutoSplit') document.getElementById('pAutoSplit').value = vp.enabled ? '1' : '0';
      if (document.activeElement?.id !== 'pPinned') document.getElementById('pPinned').value = (vp.pinned_ids || []).join(', ');
      if (vp.enabled) {
        pBadge.className = 'pill pill-ok';
        pBadge.textContent = `AKTİF • ${vp.used_today || 0}/${vp.global_limit}`;
        pBox.innerHTML = `<b>Toplam Havuz:</b> ${vp.global_limit} çağrı/gün • <b>Bugün Kullanılan:</b> ${vp.used_today || 0} • <b>Aktif Lisans:</b> ${vp.active_licenses || 0} (Sabit: ${vp.pinned_count || 0} / ${vp.pinned_total || 0} hak, Otomatik: ${vp.auto_licenses || 0}) • <b>Otomatik Lisans Başı Pay:</b> <span style="color:#6ee7b7;font-weight:700;">${vp.per_auto_license || 0} çağrı/gün</span>`;
      } else {
        pBadge.className = 'pill pill-warn';
        pBadge.textContent = 'Sabit Kota Modu';
        pBox.innerHTML = `Otomatik bölüştürme kapalı — her lisans kendi tanımlı kotasını kullanır. Açmak için toplam günlük limiti girip <b>Açık</b> seçin.`;
      }
    }
    if (STATE.pilotStoreId && document.getElementById('pilotModal').classList.contains('open')) {
      renderPilotModalBody(STATE.pilotStoreId);
    }

    const subjs = vlm.subjects || [];
    document.getElementById('vlmTbody').innerHTML = subjs.length ? subjs.map(u => `
      <tr><td class="mono"><strong>${esc(u.subject)}</strong></td><td>${esc(u.tier)}</td><td>${esc(u.store_name || '—')}</td>
      <td><strong>${u.calls_used}</strong></td><td style="color:#fda4af;font-weight:700;">${u.theft_count}</td>
      <td style="color:#6ee7b7;">${u.normal_count}</td><td>${u.escalated_count}</td>
      <td style="color:#7dd3fc;">₺${(Number(u.calls_used||0)*0.03).toFixed(2)}</td><td>${fmtTime(u.last_call_ts)}</td></tr>`).join('')
      : '<tr><td colspan="9" style="color:var(--muted);">Bugün henüz VLM çağrısı yok.</td></tr>';
    renderAudit();
    if (manual) toast('✓ Veriler yenilendi');
  } catch (_) {}
}

/* Video Player Controls */
function openVideo(clipId, title, sub) {
  document.getElementById('vidTitle').textContent = title;
  document.getElementById('vidSub').textContent = sub;
  const url = `/admin/api/evidence/${clipId}.mp4`;
  const v = document.getElementById('vidEl');
  v.src = url; v.playbackRate = 1.0;
  document.getElementById('vidDl').href = url;
  document.getElementById('vidDl').download = `${clipId}.mp4`;
  document.getElementById('vidModal').classList.add('open');
  v.play().catch(() => {});
}
function closeVideo() {
  const v = document.getElementById('vidEl');
  v.pause(); v.removeAttribute('src'); v.load();
  document.getElementById('vidModal').classList.remove('open');
}
function setVidRate(r) { document.getElementById('vidEl').playbackRate = r; toast(`Hız: ${r}x`); }
function stepVid(dt) { const v = document.getElementById('vidEl'); v.pause(); v.currentTime = Math.max(0, v.currentTime + dt); }

/* Store Remote Control Modal */
function openStoreModal(sid) {
  const st = (STATE.data?.stores || []).find(x => x.store_id === sid);
  if (!st) return;
  STATE.activeStore = st;
  const lic = (STATE.data?.licenses || []).find(l => (st.license_id && l.license_id === st.license_id) || (l.hwid && l.hwid === st.store_id));
  document.getElementById('smTitle').textContent = `⚙️ ${st.store_name} (${st.store_id})`;
  document.getElementById('smMeta').textContent = `Durum: ${st.online ? 'Çevrimiçi' : 'Çevrimdışı'} • Lisans: ${st.license_id || (lic ? lic.license_id : 'Deneme')} • Kamera: ${st.cameras_online}/${st.cameras_total} • Sürüm: ${st.app_version || '—'}`;
  const expPill = document.getElementById('smExpPill');
  if (expPill) {
    const exp = lic?.expires_ymd || st.pilot_report?.system_health?.license_expires_ymd || '';
    const cams = lic?.max_cameras || st.pilot_report?.system_health?.license_max_cameras || 0;
    expPill.textContent = exp ? `Bitiş: ${fmtYmd(exp)}${cams ? ' • ' + cams + ' kam' : ''}` : 'Deneme / Kayıt Yok';
  }
  const gLim = Number(STATE.data?.vlm_pool?.global_limit || 1500);
  if (document.getElementById('smVlmExact')) document.getElementById('smVlmExact').value = lic ? (lic.daily_vlm_limit ?? gLim) : gLim;
  document.getElementById('smNotes').value = st.notes || '';
  document.getElementById('storeModal').classList.add('open');
}
async function extendStoreTrial(days, maxCams = 0) {
  if (!STATE.activeStore) return;
  const sid = STATE.activeStore.store_id;
  const payload = { store_id: sid, days: Number(days || 30) };
  if (Number(maxCams) > 0) payload.max_cameras = Number(maxCams);
  const { ok, data } = await api('/admin/api/store/extend-trial', { method: 'POST', body: JSON.stringify(payload) });
  if (ok && data.ok) {
    toast(`✅ ${STATE.activeStore.store_name} deneme/lisans güncellendi -> ${fmtYmd(data.license?.expires_ymd)} (${data.license?.max_cameras} kam)`);
    refreshAll();
    closeStoreModal();
  } else {
    toast(data.error || 'Süre uzatılamadı');
  }
}
async function allocStoreVlm(mode, pct = 0) {
  if (!STATE.activeStore) return;
  const payload = { mode, store_id: STATE.activeStore.store_id, license_id: STATE.activeStore.license_id || '' };
  if (mode === 'percent') payload.percent = pct;
  if (mode === 'exact') payload.daily_limit = Number(document.getElementById('smVlmExact')?.value || 0);
  const { ok, data } = await api('/admin/api/vlm/allocate', { method: 'POST', body: JSON.stringify(payload) });
  if (ok && data.ok) {
    toast(`✅ ${STATE.activeStore.store_name} Gemini API kotası güncellendi!`);
    refreshAll();
  } else {
    toast(data.error || 'API kotası güncellenemedi');
  }
}
function populateAllocTargets(lics, stores) {
  const sel = document.getElementById('allocTarget');
  if (!sel) return;
  const prev = sel.value;
  const opts = ['<option value="">Hedef lisans veya mağaza seçin...</option>'];
  for (const l of (lics || [])) {
    opts.push(`<option value="LIC:${esc(l.license_id)}">🔑 ${esc(l.license_id)} — ${esc(l.store_name || 'Mağaza')} (${l.vlm_used_today||0}/${l.effective_vlm_limit ?? l.daily_vlm_limit})</option>`);
  }
  for (const s of (stores || [])) {
    opts.push(`<option value="STORE:${esc(s.store_id)}">🏪 ${esc(s.store_name)} (${esc(s.store_id)} • ${s.cameras_total} kam)</option>`);
  }
  sel.innerHTML = opts.join('');
  if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
  const gLim = Number(STATE.data?.vlm_pool?.global_limit || 1500);
  if (document.activeElement?.id !== 'allocExact' && document.getElementById('allocExact')) {
    document.getElementById('allocExact').value = gLim;
  }
}
async function allocateVlmQuick(mode, pct = 0) {
  const msg = document.getElementById('allocMsg') || document.getElementById('poolMsg');
  if (msg) msg.className = 'msg';
  const payload = { mode };
  if (mode !== 'reset_all_auto') {
    const val = document.getElementById('allocTarget')?.value || '';
    if (!val) { toast('Önce hedef lisans veya mağaza seçin.'); return; }
    if (val.startsWith('LIC:')) payload.license_id = val.slice(4);
    else if (val.startsWith('STORE:')) payload.store_id = val.slice(6);
  }
  if (mode === 'percent') payload.percent = pct;
  if (mode === 'exact') payload.daily_limit = Number(document.getElementById('allocExact')?.value || 0);
  const { ok, data } = await api('/admin/api/vlm/allocate', { method: 'POST', body: JSON.stringify(payload) });
  if (ok && data.ok) {
    if (msg) {
      msg.className = 'msg ok';
      const vp = data.vlm_pool || {};
      msg.textContent = mode === 'give_all'
        ? `🔥 Tüm Gemini havuzu (${vp.global_limit}/gün) %100 olarak ${data.license?.license_id || 'seçili mağazaya'} atandı!`
        : `✓ Gemini API dağılımı güncellendi! (Havuz: ${vp.global_limit}/gün • Oto Pay: ${vp.per_auto_license}/gün)`;
    }
    toast('✓ Uzaktan Gemini API kotası anında güncellendi!');
    refreshAll();
  } else {
    if (msg) { msg.className = 'msg err'; msg.textContent = data.error || 'İşlem başarısız.'; }
  }
}
async function giveAllVlmToEditLic() {
  if (!STATE.editLicId) return;
  const gLim = Number(STATE.data?.vlm_pool?.global_limit || 1500);
  const { ok, data } = await api('/admin/api/vlm/allocate', { method: 'POST', body: JSON.stringify({ mode: 'give_all', license_id: STATE.editLicId, global_limit: gLim }) });
  if (ok && data.ok) {
    document.getElementById('leQuota').value = gLim;
    document.getElementById('lePinned').checked = true;
    toast(`🔥 Tüm Gemini havuzu (${gLim}/gün) %100 olarak ${STATE.editLicId} lisansına verildi!`);
    refreshAll();
  } else {
    toast(data.error || 'Atanamadı');
  }
}
function closeStoreModal() { document.getElementById('storeModal').classList.remove('open'); }
async function sendModalCmd(cmd, payload) {
  if (!STATE.activeStore) return;
  const { ok, data } = await api('/admin/api/store/command', { method: 'POST', body: JSON.stringify({ store_id: STATE.activeStore.store_id, command: cmd, payload }) });
  toast(ok ? `✓ '${cmd}' komutu kuyruğa alındı` : (data.error || 'Hata'));
  refreshAll();
}
function sendModalSens() { sendModalCmd('set_sensitivity', { sensitivity: parseFloat(document.getElementById('smSens').value) }); }
async function saveModalNotes() {
  if (!STATE.activeStore) return;
  const notes = document.getElementById('smNotes').value.trim();
  const { ok } = await api('/admin/api/store/notes', { method: 'POST', body: JSON.stringify({ store_id: STATE.activeStore.store_id, notes }) });
  toast(ok ? '✓ Mağaza notu kaydedildi' : 'Kaydedilemedi');
  refreshAll();
}
async function bulkCmd(command, payload) {
  if (!confirm(`Tüm çevrimiçi mağazalara '${command}' komutu gönderilsin mi?`)) return;
  const { ok, data } = await api('/admin/api/store/command-bulk', { method: 'POST', body: JSON.stringify({ command, payload, online_only: true }) });
  toast(ok ? `✓ ${data.queued_count} çevrimiçi mağazaya gönderildi` : (data.error || 'Gönderilemedi'));
  refreshAll();
}

/* Per-License Telegram QR Modal */
async function openQrModal(licId, rotate = false) {
  clearInterval(STATE.qrTimer);
  const { ok, data } = await api('/admin/api/license/telegram-pair', { method: 'POST', body: JSON.stringify({ license_id: licId, rotate }) });
  if (!ok || !data.ok) { toast(data.error || 'QR hazırlanamadı'); return; }
  STATE.qrData = data;
  document.getElementById('qrTitle').textContent = `📱 ${data.store_name} (${data.license_id}) — Özel Telegram QR`;
  document.getElementById('qrSub').textContent = data.bot_username
    ? `Bu QR yalnızca ${data.license_id} lisansına özeldir. Müşteri telefonundan okutup Başlat'a (veya grubuna ekleyip onaylamaya) bastığında o lisansın ayrı sohbeti otomatik bağlanır.`
    : `⚠️ Önce "Bot, Gözcü & Denetim" sekmesinden Merkezi Telegram Bot Token girip kaydedin; ardından QR linki aktif olur.`;
  renderQrActiveMode();
  const stBox = document.getElementById('qrStatusBox');
  if (data.telegram_chat_id) {
    stBox.className = 'msg ok';
    stBox.textContent = `✓ Bağlı sohbet: ${data.telegram_chat_title || data.telegram_chat_id} (Chat ID: ${data.telegram_chat_id})`;
  } else {
    stBox.className = 'msg';
    stBox.style.display = 'block';
    stBox.style.background = 'rgba(56,189,248,0.12)';
    stBox.style.border = '1px solid rgba(56,189,248,0.35)';
    stBox.style.color = '#bae6fd';
    stBox.textContent = '⏳ QR okutulması bekleniyor... (Her 4 sn otomatik kontrol edilir)';
  }
  document.getElementById('qrModal').classList.add('open');
  if (data.bot_username) STATE.qrTimer = setInterval(() => pollQrPair(false), 4000);
}
function closeQrModal() { clearInterval(STATE.qrTimer); document.getElementById('qrModal').classList.remove('open'); }
function setQrMode(mode) {
  STATE.qrMode = mode;
  document.getElementById('qrModeGrp').classList.toggle('active', mode === 'group');
  document.getElementById('qrModePriv').classList.toggle('active', mode === 'private');
  renderQrActiveMode();
}
function renderQrActiveMode() {
  const d = STATE.qrData; if (!d) return;
  const url = STATE.qrMode === 'group' ? (d.group_url || d.private_url) : d.private_url;
  const wrap = document.getElementById('qrCanvasWrap');
  document.getElementById('qrUrlBox').textContent = url || `Token: ${d.pair_token} (Önce Bot Token kaydedin)`;
  if (url) renderQrSvg(wrap, url, 224);
  else wrap.innerHTML = '<div style="width:224px;height:224px;display:grid;place-items:center;color:#334155;font-size:0.85rem;padding:16px;">Bot Token kaydedince QR otomatik oluşur</div>';
}
function copyQrLink() {
  const d = STATE.qrData; if (!d) return;
  const url = STATE.qrMode === 'group' ? (d.group_url || d.private_url) : d.private_url;
  copyStr(url || d.pair_token, 'Telegram QR bağlantısı kopyalandı');
}
async function pollQrPair(manual) {
  const d = STATE.qrData; if (!d) return;
  const { ok, data } = await api('/admin/api/license/telegram-poll', { method: 'POST', body: JSON.stringify({ license_id: d.license_id }) });
  if (!ok) return;
  if (data.paired && data.chat_id) {
    clearInterval(STATE.qrTimer);
    const stBox = document.getElementById('qrStatusBox');
    stBox.className = 'msg ok';
    stBox.textContent = `✅ BAĞLANDI! Sohbet: ${data.chat_title || data.chat_id} (Chat ID: ${data.chat_id})`;
    toast(`✅ ${d.store_name} Telegram sohbeti eşleşti!`);
    refreshAll();
  } else if (manual) {
    toast('Henüz /start algılanmadı; QR okutup Başlat\'a basın.');
  }
}
function rotateQrToken() {
  if (!STATE.qrData || !confirm('Bu lisans için yeni QR eşleşme kodu üretilsin mi?')) return;
  openQrModal(STATE.qrData.license_id, true);
}

/* License Mutations & Export */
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
  const lic = data.license || {};
  msg.className = 'msg ok';
  msg.innerHTML = `✓ Lisans oluşturuldu (ID: <strong>${esc(lic.license_id)}</strong>) `
    + `<button class="btn btn-sm btn-cyan" style="margin-left:8px;" onclick="openQrModal(${js(lic.license_id)})">📱 Telegram QR Aç</button>`
    + (lic.license_key ? `<br/><code>${esc(lic.license_key)}</code>` : '');
  document.getElementById('fKey').value = '';
  toast('✓ Yeni lisans ve özel Telegram QR kodu hazır!');
  refreshAll();
}
async function copyHandover(licId) {
  const l = (STATE.data?.licenses || []).find(x => x.license_id === licId);
  if (!l) return;
  const bot = STATE.data?.telegram_bot_username || '';
  const tok = l.telegram_pair_token || '';
  const qrLink = (bot && tok) ? `https://t.me/${bot}?startgroup=${tok}` : '';
  const txt = [
    `🛡️ Ghost Detection Pro — ${l.store_name || l.license_id}`,
    `Paket: ${l.tier} (${l.max_cameras} kamera) • Bitiş: ${fmtYmd(l.expires_ymd)}`,
    l.license_key ? `Lisans Anahtarı:\n${l.license_key}` : `Lisans ID: ${l.license_id}`,
    qrLink ? `\n📱 Bu Lisansa Özel Telegram Kurulum Linki (1 Tıkla Grup/Sohbet Bağla):\n${qrLink}` : '',
  ].filter(Boolean).join('\n');
  copyStr(txt, 'Müşteri teslim mesajı kopyalandı');
}
/* Executive Summary Strip + VLM Cost Simulator + Full License Edit Modal */
function renderSummaryStrip(stores, lics, vp, db) {
  const tierCounts = {};
  let expSoon = 0, expired = 0;
  for (const l of lics) {
    if (l.status === 'active') tierCounts[l.tier] = (tierCounts[l.tier] || 0) + 1;
    const dl = daysUntilYmd(l.expires_ymd);
    if (l.status === 'active' && dl > 0 && dl <= 14) expSoon++;
    else if (dl <= 0) expired++;
  }
  const tHtml = Object.keys(tierCounts).length
    ? Object.entries(tierCounts).sort().map(([k, v]) => `<span class="pill pill-cyan">${esc(k)}: <strong>${v}</strong></span>`).join('')
    : '<span class="pill pill-warn">Aktif paket yok</span>';
  const poolHtml = vp.enabled
    ? `<span class="pill pill-ok">⚖️ Gemini Havuz: ${vp.used_today || 0}/${vp.global_limit} (Oto Pay: ${vp.per_auto_license || 0}/gün)</span>`
    : `<span class="pill pill-cyan">⚖️ Gemini: Sabit Kota Modu</span>`;
  document.getElementById('stripTiers').innerHTML = `<span style="color:var(--muted);font-weight:700;">Paketler:</span> ${tHtml} ${poolHtml}`;
  const alerts = [];
  if (expired > 0) alerts.push(`<button class="btn btn-sm btn-red" onclick="jumpLicFilter('expired')">⚠️ ${expired} Süresi Dolmuş</button>`);
  if (expSoon > 0) alerts.push(`<button class="btn btn-sm btn-amber" onclick="jumpLicFilter('expiring')">⏳ ${expSoon} Yakında Doluyor</button>`);
  const off = stores.filter(s => !s.online).length;
  if (off > 0) alerts.push(`<span class="pill pill-off">📡 ${off} Çevrimdışı Mağaza</span>`);
  if (!alerts.length) alerts.push(`<span class="pill pill-ok">✓ Tüm lisanslar &amp; filo sağlıklı</span>`);
  document.getElementById('stripAlerts').innerHTML = alerts.join('');
}
function jumpLicFilter(mode) {
  const tabBtn = document.querySelectorAll('.tab')[2];
  showTab('licenses', tabBtn);
  const segBtns = [...document.querySelectorAll('#licSeg button')];
  const map = { all: 0, active: 1, expiring: 2, expired: 3, suspended: 4, revoked: 5 };
  const btn = segBtns[map[mode] ?? 0];
  setLicFilter(mode, btn);
}
function renderVlmSimulator() {
  const out = document.getElementById('simOut');
  if (!out) return;
  const stores = Math.max(1, Number(document.getElementById('simStores')?.value || 10));
  const pool = Math.max(1, Number(document.getElementById('simPool')?.value || 1500));
  const avg = Math.max(1, Number(document.getElementById('simAvg')?.value || 45));
  const usdTl = Math.max(1, Number(document.getElementById('simUsd')?.value || 38.5));
  const perStoreShare = Math.floor(pool / stores);
  const dailyUsed = Math.min(pool, stores * avg);
  const monthlyCalls = dailyUsed * 30;
  // gemini-3.1-flash-lite paid rate: ~$0.25/1M input + $1.50/1M output -> avg 6-8 frames ≈ $0.0015 / check
  const costPerCallUsd = 0.0015;
  const monthlyUsd = monthlyCalls * costPerCallUsd;
  const monthlyTl = monthlyUsd * usdTl;
  const perStoreTl = monthlyTl / stores;
  const overload = (stores * avg) > pool;
  out.innerHTML = `
    <div class="sim-kpi"><div class="k">Mağaza Başı Günlük Pay</div><div class="v">${perStoreShare} çağrı</div><div style="font-size:0.73rem;color:${overload?'#fca5a5':'#6ee7b7'};">${overload ? '⚠️ Havuzu artır veya filtre sıkılaştır' : '✓ Havuz yeterli'}</div></div>
    <div class="sim-kpi"><div class="k">Aylık Toplam Çağrı</div><div class="v">${monthlyCalls.toLocaleString('tr-TR')}</div><div style="font-size:0.73rem;color:var(--muted);">Günlük: ${dailyUsed.toLocaleString('tr-TR')} / ${pool}</div></div>
    <div class="sim-kpi"><div class="k">Tahmini Aylık Gemini Maliyeti</div><div class="v">₺${Math.round(monthlyTl).toLocaleString('tr-TR')}</div><div style="font-size:0.73rem;color:var(--muted);">~$${monthlyUsd.toFixed(2)} USD (₺${(costPerCallUsd*usdTl).toFixed(3)}/çağrı)</div></div>
    <div class="sim-kpi"><div class="k">Mağaza Başı Aylık Maliyet</div><div class="v" style="color:#6ee7b7;">₺${perStoreTl.toFixed(1)}</div><div style="font-size:0.73rem;color:var(--muted);">Ücretsiz katmanda: ₺0</div></div>`;
}

function ymdToIso(ymd) {
  if (!ymd || ymd.length !== 8 || ymd === '20991231') return '';
  return `${ymd.slice(0,4)}-${ymd.slice(4,6)}-${ymd.slice(6,8)}`;
}
function isoToYmd(iso) { return String(iso || '').replace(/[^0-9]/g, '').slice(0, 8); }
function updateLicExpPreview() {
  const pill = document.getElementById('leExpPreview');
  if (!pill) return;
  if (STATE.editLicLifetime) {
    pill.className = 'pill pill-cyan';
    pill.textContent = '∞ Ömür Boyu (2099)';
    return;
  }
  const ymd = isoToYmd(document.getElementById('leExpDate').value);
  if (ymd.length !== 8) { pill.className = 'pill pill-warn'; pill.textContent = 'Tarih seçin'; return; }
  const dl = daysUntilYmd(ymd);
  pill.className = dl <= 0 ? 'pill pill-off' : dl <= 14 ? 'pill pill-warn' : 'pill pill-ok';
  pill.textContent = dl <= 0 ? `${fmtYmd(ymd)} (Dolmuş)` : `${fmtYmd(ymd)} (${dl} gün)`;
}
function onLicDatePicked() { STATE.editLicLifetime = false; updateLicExpPreview(); }
function onLeTierChange() {
  const m = { TRL: 4, STD: 4, PRO: 8, ENT: 64, LFT: 16 };
  const t = document.getElementById('leTier').value;
  if (m[t]) document.getElementById('leCams').value = m[t];
  if (t === 'LFT') setLicLifetime();
}
function quickAddLicDays(addDays) {
  STATE.editLicLifetime = false;
  const curYmd = isoToYmd(document.getElementById('leExpDate').value);
  let base = new Date();
  if (curYmd.length === 8 && curYmd !== '20991231') {
    const parsed = new Date(`${curYmd.slice(0,4)}-${curYmd.slice(4,6)}-${curYmd.slice(6,8)}T12:00:00Z`);
    if (!isNaN(parsed.getTime()) && parsed > base) base = parsed;
  }
  base.setUTCDate(base.getUTCDate() + Number(addDays));
  document.getElementById('leExpDate').value = base.toISOString().slice(0, 10);
  document.getElementById('leStatus').value = 'active';
  updateLicExpPreview();
  toast(`⏱️ +${addDays} gün eklendi — Kaydet'e basın`);
}
function setLicLifetime() {
  STATE.editLicLifetime = true;
  document.getElementById('leExpDate').value = '';
  document.getElementById('leStatus').value = 'active';
  updateLicExpPreview();
  toast('∞ Ömür boyu seçildi — Kaydet\'e basın');
}
function openLicModal(licId) {
  const l = (STATE.data?.licenses || []).find(x => x.license_id === licId);
  if (!l) return;
  STATE.editLicId = l.license_id;
  STATE.editLicLifetime = l.expires_ymd === '20991231';
  document.getElementById('leTitle').textContent = `🔑 ${l.license_id} — ${l.store_name || 'Mağaza'}`;
  document.getElementById('leSub').textContent = `Oluşturma: ${fmtTime(l.created_at)} • Son Güncelleme: ${fmtTime(l.updated_at)} • Bugün VLM: ${l.vlm_used_today || 0}`;
  document.getElementById('leStore').value = l.store_name || '';
  document.getElementById('leEmail').value = l.email || '';
  document.getElementById('leTier').value = l.tier || 'PRO';
  document.getElementById('leCams').value = l.max_cameras || 8;
  document.getElementById('leQuota').value = l.daily_vlm_limit ?? 250;
  document.getElementById('leHwid').value = l.hwid || '';
  document.getElementById('leStatus').value = l.status || 'active';
  document.getElementById('leReason').value = l.revoke_reason || '';
  document.getElementById('leExpDate').value = ymdToIso(l.expires_ymd);
  const pinnedIds = STATE.data?.vlm_pool?.pinned_ids || [];
  document.getElementById('lePinned').checked = pinnedIds.includes(l.license_id) || l.quota_mode === 'pinned';
  const kBox = document.getElementById('leKeyBox');
  if (l.license_key) {
    kBox.style.display = 'block';
    kBox.innerHTML = `<span style="color:var(--muted);">Anahtar:</span> <span style="color:#6ee7b7;">${esc(l.license_key)}</span>`;
  } else {
    kBox.style.display = 'none';
  }
  const msg = document.getElementById('leMsg');
  msg.className = 'msg';
  updateLicExpPreview();
  document.getElementById('licEditModal').classList.add('open');
}
function closeLicModal() { document.getElementById('licEditModal').classList.remove('open'); }
async function saveLicModal() {
  if (!STATE.editLicId) return;
  const msg = document.getElementById('leMsg');
  msg.className = 'msg';
  const expYmd = STATE.editLicLifetime ? '20991231' : isoToYmd(document.getElementById('leExpDate').value);
  if (expYmd.length !== 8) {
    msg.className = 'msg err'; msg.textContent = 'Geçerli bir bitiş tarihi seçin veya Ömür Boyu\'na basın.'; return;
  }
  const payload = {
    license_id: STATE.editLicId,
    store_name: document.getElementById('leStore').value.trim(),
    email: document.getElementById('leEmail').value.trim(),
    tier: document.getElementById('leTier').value,
    max_cameras: Number(document.getElementById('leCams').value || 8),
    daily_vlm_limit: Number(document.getElementById('leQuota').value || 0),
    hwid: document.getElementById('leHwid').value.trim(),
    status: document.getElementById('leStatus').value,
    revoke_reason: document.getElementById('leReason').value.trim(),
    expires_ymd: expYmd,
    pinned: document.getElementById('lePinned').checked,
  };
  const { ok, data } = await api('/admin/api/license/update', { method: 'POST', body: JSON.stringify(payload) });
  if (!ok || !data.ok) { msg.className = 'msg err'; msg.textContent = data.error || 'Güncellenemedi.'; return; }
  toast(`✅ ${STATE.editLicId} güncellendi • Yeni bitiş: ${fmtYmd(data.license?.expires_ymd)}`);
  closeLicModal();
  refreshAll();
}
async function deleteLicFromModal() {
  if (!STATE.editLicId) return;
  if (!confirm(`${STATE.editLicId} lisansı kalıcı olarak silinsin mi? Bu işlem geri alınamaz.`)) return;
  const { ok, data } = await api('/admin/api/license/delete', { method: 'POST', body: JSON.stringify({ license_id: STATE.editLicId }) });
  if (!ok || !data.ok) { toast(data.error || 'Silinemedi'); return; }
  STATE.selectedLics.delete(STATE.editLicId);
  toast(`🗑️ ${STATE.editLicId} silindi`);
  closeLicModal();
  refreshAll();
}
async function quickExtendLic(licId, days) {
  const { ok, data } = await api('/admin/api/license/extend', { method: 'POST', body: JSON.stringify({ license_id: licId, days }) });
  toast(ok ? `✓ ${licId} +${days}g uzatıldı -> ${fmtYmd(data.license?.expires_ymd)}` : 'Uzatılamadı');
  refreshAll();
}
async function bulkExtendSelected(days) {
  const ids = [...STATE.selectedLics];
  if (!ids.length) { toast('Önce tablodan en az 1 lisans seçin.'); return; }
  if (!confirm(`Seçili ${ids.length} lisansın süresi +${days} gün uzatılsın mı?`)) return;
  const { ok, data } = await api('/admin/api/license/bulk-extend', { method: 'POST', body: JSON.stringify({ days, license_ids: ids }) });
  toast(ok ? `✅ ${data.extended_count} lisans +${days}g uzatıldı!` : (data.error || 'Hata'));
  refreshAll();
}
async function bulkExtendAllActive(days) {
  if (!confirm(`Süresiz olmayan TÜM aktif lisansların süresi +${days} gün uzatılsın mı?`)) return;
  const { ok, data } = await api('/admin/api/license/bulk-extend', { method: 'POST', body: JSON.stringify({ days }) });
  toast(ok ? `✅ ${data.extended_count} aktif lisans +${days}g uzatıldı!` : (data.error || 'Hata'));
  refreshAll();
}
async function extendLic(licId, days) { openLicModal(licId); }
async function setLicStatus(licId, status) {
  let reason = status !== 'active' ? (prompt(`${licId} için sebep (isteğe bağlı):`, '') ?? '') : '';
  await api('/admin/api/license/status', { method: 'POST', body: JSON.stringify({ license_id: licId, status, reason }) });
  toast(`✓ ${licId} -> ${status}`);
  refreshAll();
}
async function editQuota(licId, current) { openLicModal(licId); }
async function saveVlmPool() {
  const msg = document.getElementById('poolMsg');
  msg.className = 'msg';
  const payload = {
    gemini_global_daily_limit: Number(document.getElementById('pGlobalLim').value || 0),
    gemini_auto_split: document.getElementById('pAutoSplit').value === '1',
    gemini_pinned_licenses: document.getElementById('pPinned').value.trim(),
  };
  const { ok, data } = await api('/admin/api/settings', { method: 'POST', body: JSON.stringify(payload) });
  if (ok && data.ok) {
    msg.className = 'msg ok';
    const vp = data.vlm_pool || {};
    msg.textContent = vp.enabled
      ? `✓ Kaydedildi! Havuz ${vp.global_limit}/gün • Aktif otomatik lisans başı pay: ${vp.per_auto_license}/gün`
      : '✓ Kaydedildi! Sabit kota moduna geçildi.';
    toast('✓ Gemini havuz bölüştürme güncellendi');
    refreshAll();
  } else {
    msg.className = 'msg err';
    msg.textContent = data.error || 'Kaydedilemedi.';
  }
}
async function deleteStore(sid) {
  if (!confirm(`${sid} ve sunucudaki bütün yedekleri kalıcı olarak silinsin mi?`)) return;
  await api('/admin/api/store/delete', { method: 'POST', body: JSON.stringify({ store_id: sid }) });
  toast('✓ Mağaza silindi');
  refreshAll();
}
async function deleteEvidence(cid) {
  if (!confirm('Bu yedek sunucudan kalıcı olarak silinsin mi?')) return;
  await api('/admin/api/evidence/delete', { method: 'POST', body: JSON.stringify({ clip_id: cid }) });
  toast('✓ Kanıt silindi');
  refreshAll();
}
function downloadCsv(filename, rows) {
  const csv = '\uFEFF' + rows.map(r => r.map(c => '"' + String(c ?? '').replace(/"/g, '""') + '"').join(',')).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = filename; a.click();
}

/* Instant Remote Pilot Market Reports */
function precBadge(p) {
  if (p === null || p === undefined) return '<span class="pill pill-cyan">Etiket yok</span>';
  const cls = p >= 80 ? 'pill-ok' : p >= 60 ? 'pill-warn' : 'pill-off';
  return `<span class="pill ${cls}">%${Number(p).toFixed(1)}</span>`;
}
function fmtTl(v) { return '₺' + Math.round(Number(v || 0)).toLocaleString('tr-TR'); }

function renderPilotTab() {
  const stores = STATE.data?.stores || [];
  const fp = STATE.data?.fleet_pilot || {};
  document.getElementById('pStores').textContent = `${fp.reporting_stores || 0} / ${stores.length}`;
  document.getElementById('pStoresSub').textContent = fp.reporting_stores ? '60 sn otomatik KVKK-uyumlu telemetri' : 'Pilot PC bağlandığında dolar';
  document.getElementById('pCaught').textContent = String(fp.confirmed_7d || 0);
  document.getElementById('pCaughtSub').textContent = `Toplam: ${fp.total_7d || 0} • Yanlış: ${fp.false_alarms_7d || 0} • Bekleyen: ${fp.pending_7d || 0}`;
  document.getElementById('pPrec').textContent = fp.precision_pct !== null && fp.precision_pct !== undefined ? `%${Number(fp.precision_pct).toFixed(1)}` : '—';
  document.getElementById('pPrecSub').textContent = (fp.confirmed_7d || 0) + (fp.false_alarms_7d || 0) > 0
    ? `${(fp.confirmed_7d || 0) + (fp.false_alarms_7d || 0)} etiketlenmiş alarmdan`
    : 'Kasiyer/patron geri bildirimi bekleniyor';
  const saved7 = Number(fp.est_saved_tl_7d || 0);
  document.getElementById('pSaved').textContent = fmtTl(saved7);
  document.getElementById('pSavedSub').textContent = `Aylık projeksiyon: ${fmtTl(saved7 * 30 / 7)}`;

  const q = (document.getElementById('qPilot')?.value || '').trim().toLowerCase();
  const rows = stores.filter(s => !q || [s.store_name, s.store_id, s.license_id, s.pilot_report?.system_health?.sector].some(v => String(v || '').toLowerCase().includes(q)));
  const tbody = document.getElementById('pilotTbody');
  tbody.innerHTML = rows.length ? rows.map(s => {
    const pr = s.pilot_report;
    const t = pr?.today || {};
    const w = pr?.last_7d || {};
    const sh = pr?.system_health || {};
    const motorHtml = pr
      ? `<span class="mono">${esc(sh.backend || 'cpu')}</span> • ${Number(sh.latency_ms||0).toFixed(0)}ms • ${Number(sh.analyze_fps||0).toFixed(1)} FPS${sh.too_slow ? ' <span class="pill pill-off">YAVAŞ</span>' : ''}`
      : '<span style="color:var(--muted);">Rapor bekleniyor</span>';
    return `<tr>
      <td><strong>${esc(s.store_name)}</strong> <span class="pill ${s.online ? 'pill-ok' : 'pill-off'}">${s.online ? '●' : '○'}</span>
        <div class="mono" style="color:var(--muted);font-size:0.72rem;">${esc(s.license_id || s.store_id)}${sh.sector ? ' • ' + esc(sh.sector) : ''}</div></td>
      <td>${pr ? `<strong>${t.total||0}</strong> / <span style="color:#6ee7b7;">${t.confirmed||0}</span> / <span style="color:#fca5a5;">${t.false_alarms||0}</span>` : '—'}</td>
      <td>${pr ? `<strong>${w.total||0}</strong> / <span style="color:#6ee7b7;">${w.confirmed||0}</span> / <span style="color:#fca5a5;">${w.false_alarms||0}</span>` : '—'}</td>
      <td>${pr ? precBadge(w.precision_pct) : '<span style="color:var(--muted);">—</span>'}</td>
      <td style="color:#6ee7b7;font-weight:700;">${pr ? fmtTl(w.est_saved_tl) : '—'}</td>
      <td class="mono">${pr ? esc(w.peak_window || '—') : '—'}</td>
      <td style="font-size:0.78rem;">${motorHtml}</td>
      <td><div class="actions">
        <button class="btn btn-sm btn-cyan" onclick="openPilotModal(${js(s.store_id)})">📊 Detay</button>
        <button class="btn btn-sm btn-primary" onclick="pullLivePilotReport(${js(s.store_id)})">📡 Çek</button>
        <button class="btn btn-sm btn-green" onclick="printPilotReport(${js(s.store_id)})">🖨️ PDF</button>
        <button class="btn btn-sm" onclick="copyPilotWhatsapp(${js(s.store_id)})">💬 WP</button>
      </div></td>
    </tr>`;
  }).join('') : '<tr><td colspan="8" style="color:var(--muted);">Eşleşen pilot mağaza yok.</td></tr>';

  const faList = fp.top_false_alarm_reasons || [];
  const faWrap = document.getElementById('pilotFaWrap');
  if (!faList.length) {
    faWrap.innerHTML = '<div style="color:var(--muted);font-size:0.84rem;">Son 7 günde etiketlenmiş yanlış alarm nedeni yok.</div>';
  } else {
    const maxC = Math.max(1, ...faList.map(x => x.count || 0));
    faWrap.innerHTML = faList.map(x => {
      const pct = Math.round(100 * (x.count || 0) / maxC);
      return `<div class="fa-row">
        <div style="min-width:190px;font-weight:700;">${esc(x.reason)}</div>
        <div style="flex:1;background:#1e293b;height:9px;border-radius:999px;overflow:hidden;"><div style="width:${pct}%;height:100%;background:linear-gradient(90deg,#f59e0b,#ef4444);"></div></div>
        <div class="mono" style="min-width:56px;text-align:right;color:#fcd34d;font-weight:700;">${x.count} kez</div>
      </div>`;
    }).join('');
  }
}

function getPilotStore(sid) {
  const id = sid || STATE.pilotStoreId;
  return (STATE.data?.stores || []).find(s => s.store_id === id) || null;
}

function openPilotModal(sid) {
  STATE.pilotStoreId = sid;
  renderPilotModalBody(sid);
  document.getElementById('pilotModal').classList.add('open');
}
function closePilotModal() { document.getElementById('pilotModal').classList.remove('open'); }

function renderPilotModalBody(sid) {
  const s = getPilotStore(sid);
  if (!s) return;
  const pr = s.pilot_report;
  document.getElementById('pmTitle').textContent = `📊 ${s.store_name} — Pilot Performans Raporu`;
  document.getElementById('pmSub').textContent =
    `Lisans: ${s.license_id || '—'} • ID: ${s.store_id} • Durum: ${s.online ? 'Çevrimiçi' : 'Çevrimdışı'}`
    + (pr?.generated_utc ? ` • Rapor UTC: ${pr.generated_utc}` : '');
  const body = document.getElementById('pmBody');
  if (!pr) {
    body.innerHTML = `<div class="metric-box" style="text-align:center;padding:24px;">
      <p style="color:var(--muted);margin-bottom:12px;">Bu mağaza henüz detaylı pilot telemetrisi göndermedi (eski sürüm veya henüz 60 sn dolmadı).</p>
      <button class="btn btn-primary" onclick="pullLivePilotReport(${js(s.store_id)})">📡 Mağazadan Şimdi Canlı Rapor İste</button>
    </div>`;
    return;
  }
  const t = pr.today || {}, w = pr.last_7d || {}, sh = pr.system_health || {};
  const hourly = Array.isArray(w.hourly) && w.hourly.length === 24 ? w.hourly : new Array(24).fill(0);
  const maxHr = Math.max(1, ...hourly);
  const hrHtml = hourly.map((v, h) => {
    const pct = Math.round(100 * v / maxHr);
    return `<div class="hr-col" title="${String(h).padStart(2,'0')}:00 — ${v} alarm">
      <div class="hr-bar" style="height:${Math.max(4, pct)}%;opacity:${v > 0 ? 1 : 0.22};"></div>
      <div class="hr-lbl">${h % 3 === 0 ? String(h).padStart(2,'0') : ''}</div>
    </div>`;
  }).join('');

  const trend = Array.isArray(w.daily_trend) ? w.daily_trend : [];
  const trendHtml = trend.length ? `<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:6px;margin-top:8px;">` + trend.map(d => `
    <div style="background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:7px 5px;text-align:center;font-size:0.74rem;">
      <div style="color:var(--muted);">${esc(d.day)}</div>
      <div style="font-weight:800;font-size:0.95rem;margin:2px 0;">${d.total||0}</div>
      <div style="font-size:0.69rem;"><span style="color:#6ee7b7;">✓${d.confirmed||0}</span> <span style="color:#fca5a5;">✕${d.false_alarms||0}</span></div>
    </div>`).join('') + `</div>` : '';

  const cams = Array.isArray(pr.by_camera) ? pr.by_camera : [];
  const camRows = cams.length ? cams.map(c => `<tr>
    <td><strong>${esc(c.name)}</strong></td>
    <td><span class="pill ${c.connected ? 'pill-ok' : 'pill-off'}">${c.connected ? 'Bağlı' : 'Kopuk'}</span></td>
    <td>${Number(c.fps||0).toFixed(1)}</td>
    <td>${c.reconnects||0} (${Math.round(c.downtime_sec||0)} sn)</td>
    <td><strong>${c.alerts_7d||0}</strong> / <span style="color:#6ee7b7;">${c.confirmed_7d||0}</span> / <span style="color:#fca5a5;">${c.false_7d||0}</span></td>
  </tr>`).join('') : '<tr><td colspan="5" style="color:var(--muted);">Kamera detayı yok.</td></tr>';

  const fas = Array.isArray(pr.false_alarm_causes) ? pr.false_alarm_causes : (Array.isArray(pr.false_alarm_reasons) ? pr.false_alarm_reasons : []);
  const faHtml = fas.length ? fas.map(x => `<div class="metric-row"><span>${esc(x.cause || x.reason)}</span><strong style="color:#fcd34d;">${x.count} kez</strong></div>`).join('')
    : '<div style="color:var(--muted);font-size:0.8rem;">Son 7 günde yanlış alarm nedeni yok.</div>';

  const pills = [
    [`Motor: ${sh.backend || '—'}`, 'pill-cyan'],
    [`Gecikme: ${Number(sh.latency_ms||0).toFixed(0)} ms`, sh.too_slow ? 'pill-off' : 'pill-ok'],
    [`Analiz: ${Number(sh.analyze_fps||0).toFixed(1)} FPS`, 'pill-cyan'],
    [`ClipAI: ${sh.clip_ai || 'off'}`, sh.clip_ai && sh.clip_ai !== 'off' ? 'pill-ok' : 'pill-warn'],
    [`Bulut VLM: ${sh.vlm_enabled ? 'Aktif' : 'Kapalı'}`, sh.vlm_enabled ? 'pill-ok' : 'pill-warn'],
    [`KVKK Yüz Sansür: ${sh.kvkk_blur ? 'AÇIK' : 'KAPALI'}`, sh.kvkk_blur ? 'pill-ok' : 'pill-off'],
    [`Telegram: ${sh.telegram_ok ? 'Bağlı' : 'Eksik'}`, sh.telegram_ok ? 'pill-ok' : 'pill-warn'],
    [`Hassasiyet: ${sh.sensitivity ?? '—'} (Kalib: ${sh.cal_offset >= 0 ? '+' : ''}${sh.cal_offset ?? 0})`, 'pill-cyan'],
    [`Çalışma Süresi: ${Number(sh.uptime_hours||0).toFixed(1)} sa`, 'pill-cyan'],
  ].map(([txt, cls]) => `<span class="pill ${cls}">${esc(txt)}</span>`).join('');

  body.innerHTML = `
    <div class="pilot-grid">
      <div class="metric-box">
        <h3><span>📅 Bugün (${esc(t.date || '—')})</span>${precBadge(t.precision_pct)}</h3>
        <div class="metric-row"><span>Toplam Uyarı</span><strong>${t.total||0}</strong></div>
        <div class="metric-row"><span>Onaylanan Hırsızlık</span><strong style="color:#6ee7b7;">${t.confirmed||0}</strong></div>
        <div class="metric-row"><span>Yanlış Alarm / Bekleyen</span><span><strong style="color:#fca5a5;">${t.false_alarms||0}</strong> / ${t.pending||0}</span></div>
        <div class="metric-row"><span>Tahmini Kurtarılan</span><strong style="color:#6ee7b7;">${fmtTl(t.est_saved_tl)}</strong></div>
        <div class="metric-row"><span>En Riskli 2 Saat</span><strong class="mono">${esc(t.peak_window || '—')}</strong></div>
      </div>
      <div class="metric-box">
        <h3><span>📈 Son 7 Gün Özeti</span>${precBadge(w.precision_pct)}</h3>
        <div class="metric-row"><span>Toplam Uyarı (Ort. Güven %${Number(w.avg_conf_pct||0).toFixed(0)})</span><strong>${w.total||0}</strong></div>
        <div class="metric-row"><span>Yakalanan Hırsızlık</span><strong style="color:#6ee7b7;">${w.confirmed||0}</strong></div>
        <div class="metric-row"><span>Yanlış Alarm / Bekleyen</span><span><strong style="color:#fca5a5;">${w.false_alarms||0}</strong> / ${w.pending||0}</span></div>
        <div class="metric-row"><span>7g Kurtarılan (Birim: ${fmtTl(sh.avg_item_tl || 350)})</span><strong style="color:#6ee7b7;">${fmtTl(w.est_saved_tl)}</strong></div>
        <div class="metric-row"><span>En Yoğun Saat Aralığı</span><strong class="mono">${esc(w.peak_window || '—')}</strong></div>
      </div>
    </div>

    <div class="metric-box" style="margin-bottom:12px;">
      <h3><span>🕒 24 Saatlik Risk Dağılımı &amp; 7 Günlük Trend</span><span style="font-size:0.74rem;color:var(--muted);">Sıfır yüz / KVKK uyumlu</span></h3>
      <div class="hr-bars">${hrHtml}</div>
      ${trendHtml}
    </div>

    <div class="pilot-grid">
      <div class="metric-box" style="overflow-x:auto;">
        <h3><span>🎥 Kamera Sağlığı &amp; Tespit (7 Gün)</span><span>${s.cameras_online}/${s.cameras_total} aktif</span></h3>
        <table style="min-width:420px;font-size:0.78rem;">
          <thead><tr><th>Kamera</th><th>Durum</th><th>FPS</th><th>Kopma</th><th>Top/D/Y</th></tr></thead>
          <tbody>${camRows}</tbody>
        </table>
      </div>
      <div class="metric-box">
        <h3><span>🎯 Yanlış Alarm Nedenleri &amp; Sistem Sağlığı</span></h3>
        ${faHtml}
        <div class="health-pills">${pills}</div>
      </div>
    </div>`;
}

async function pullLivePilotReport(sid) {
  const target = sid || STATE.pilotStoreId;
  if (!target) return;
  const { ok, data } = await api('/admin/api/store/command', {
    method: 'POST',
    body: JSON.stringify({ store_id: target, command: 'push_pilot_report', payload: {} }),
  });
  if (ok) {
    toast('📡 Canlı rapor isteği gönderildi; 5 sn içinde otomatik yenilenecek...');
    setTimeout(() => refreshAll(false), 5000);
  } else {
    toast(data.error || 'Komut gönderilemedi');
  }
}

function buildPilotWhatsappText(s) {
  const pr = s.pilot_report;
  if (!pr) return `🛡️ Ghost Detection Pro — ${s.store_name}\nDurum: ${s.online ? 'Çevrimiçi' : 'Çevrimdışı'} (${s.cameras_online}/${s.cameras_total} kamera aktif)`;
  const t = pr.today || {}, w = pr.last_7d || {}, sh = pr.system_health || {};
  const prec = w.precision_pct !== null && w.precision_pct !== undefined ? `%${Number(w.precision_pct).toFixed(1)}` : 'Henüz etiketlenmedi';
  const topFa = (pr.false_alarm_causes || pr.false_alarm_reasons || []).slice(0, 3).map(x => `${x.cause || x.reason} (${x.count})`).join(', ') || 'Yok';
  return [
    `🛡️ *Ghost Detection Pro — Haftalık Pilot Raporu*`,
    `🏪 Mağaza: *${s.store_name}* (${s.cameras_online}/${s.cameras_total} kamera aktif)`,
    `📅 Bugün (${t.date || '—'}): ${t.total||0} uyarı • ${t.confirmed||0} onaylı • ${t.false_alarms||0} yanlış`,
    `📈 Son 7 Gün: *${w.confirmed||0} yakalanan olay* / ${w.total||0} toplam uyarı`,
    `🎯 Sistem Doğruluğu: *${prec}*`,
    `💰 7 Gün Tahmini Kurtarılan Tutar: *${fmtTl(w.est_saved_tl)}*`,
    `⏰ En Riskli Saat Aralığı: *${w.peak_window || 'Veri yok'}*`,
    `⚙️ Sağlık: ${sh.backend || 'AI'} • ${Number(sh.latency_ms||0).toFixed(0)}ms • KVKK Yüz Sansür ${sh.kvkk_blur ? 'AÇIK' : 'KAPALI'}`,
    `🔎 Öne Çıkan Yanlış Alarm Nedenleri: ${topFa}`,
  ].join('\n');
}

function copyPilotWhatsapp(sid) {
  const s = getPilotStore(sid);
  if (!s) return;
  copyStr(buildPilotWhatsappText(s), `${s.store_name} WhatsApp pilot özeti kopyalandı`);
}

function downloadPilotJson(sid) {
  const s = getPilotStore(sid);
  if (!s) return;
  const blob = new Blob([JSON.stringify({ store_id: s.store_id, store_name: s.store_name, license_id: s.license_id, pilot_report: s.pilot_report }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `pilot_rapor_${String(s.store_id || 'magaza').toLowerCase()}_${new Date().toISOString().slice(0,10)}.json`;
  a.click();
  toast('⬇ Pilot raporu JSON indirildi');
}

function printPilotReport(sid) {
  const s = getPilotStore(sid);
  if (!s) return;
  const pr = s.pilot_report;
  if (!pr) { toast('Önce mağazadan canlı rapor çekin.'); return; }
  const t = pr.today || {}, w = pr.last_7d || {}, sh = pr.system_health || {};
  const prec = w.precision_pct !== null && w.precision_pct !== undefined ? `%${Number(w.precision_pct).toFixed(1)}` : 'Belirlenmedi';
  const camHtml = (pr.by_camera || []).map(c =>
    `<tr><td>${esc(c.name)}</td><td>${c.connected ? 'Aktif' : 'Kopuk'}</td><td>${Number(c.fps||0).toFixed(1)}</td><td>${c.reconnects||0}</td><td>${c.alerts_7d||0}</td><td>${c.confirmed_7d||0}</td><td>${c.false_7d||0}</td></tr>`
  ).join('') || '<tr><td colspan="7">Kamera kaydı yok</td></tr>';
  const faHtml = (pr.false_alarm_causes || pr.false_alarm_reasons || []).map(x => `<li><strong>${esc(x.cause || x.reason)}</strong>: ${x.count} kez</li>`).join('') || '<li>Son 7 günde yanlış alarm nedeni kaydedilmedi.</li>';
  const html = `<!doctype html><html lang="tr"><head><meta charset="utf-8"/><title>Ghost Detection Pilot Raporu — ${esc(s.store_name)}</title>
  <style>body{font-family:Segoe UI,Arial,sans-serif;color:#0f172a;margin:28px;line-height:1.45;}
  h1{font-size:20px;margin:0 0 4px;} .sub{color:#475569;font-size:12px;margin-bottom:18px;}
  .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:18px;}
  .box{border:1px solid #cbd5e1;border-radius:10px;padding:12px;background:#f8fafc;}
  .box .k{font-size:11px;text-transform:uppercase;color:#64748b;font-weight:700;} .box .v{font-size:22px;font-weight:800;margin-top:4px;}
  h2{font-size:14px;margin:16px 0 8px;border-bottom:1px solid #e2e8f0;padding-bottom:4px;}
  table{width:100%;border-collapse:collapse;font-size:12px;} th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left;} th{background:#f1f5f9;}
  .foot{margin-top:22px;font-size:11px;color:#64748b;border-top:1px solid #e2e8f0;padding-top:8px;}</style></head><body>
  <h1>Ghost Detection Pro — Yönetici Pilot Performans Raporu</h1>
  <div class="sub">Mağaza: <strong>${esc(s.store_name)}</strong> • Lisans: ${esc(s.license_id || '—')} • Rapor Tarihi: ${new Date().toLocaleString('tr-TR')} • KVKK Yüz Sansürü: ${sh.kvkk_blur ? 'AÇIK' : 'KAPALI'}</div>
  <div class="grid">
    <div class="box"><div class="k">7 Gün Yakalanan</div><div class="v">${w.confirmed||0}</div></div>
    <div class="box"><div class="k">Doğruluk Oranı</div><div class="v">${prec}</div></div>
    <div class="box"><div class="k">Tahmini Kurtarılan (7g)</div><div class="v">${fmtTl(w.est_saved_tl)}</div></div>
    <div class="box"><div class="k">En Riskli 2 Saat</div><div class="v" style="font-size:17px;">${esc(w.peak_window || '—')}</div></div>
  </div>
  <h2>Bugün (${esc(t.date || '—')}) &amp; Son 7 Gün Karşılaştırması</h2>
  <table><thead><tr><th>Dönem</th><th>Toplam Uyarı</th><th>Onaylı Hırsızlık</th><th>Yanlış Alarm</th><th>Bekleyen</th><th>Tahmini Kurtarılan</th></tr></thead>
  <tbody>
    <tr><td>Bugün</td><td>${t.total||0}</td><td>${t.confirmed||0}</td><td>${t.false_alarms||0}</td><td>${t.pending||0}</td><td>${fmtTl(t.est_saved_tl)}</td></tr>
    <tr><td>Son 7 Gün</td><td>${w.total||0}</td><td>${w.confirmed||0}</td><td>${w.false_alarms||0}</td><td>${w.pending||0}</td><td>${fmtTl(w.est_saved_tl)}</td></tr>
  </tbody></table>
  <h2>Kamera Bazlı Sağlık &amp; Tespit Dağılımı (7 Gün)</h2>
  <table><thead><tr><th>Kamera</th><th>Durum</th><th>FPS</th><th>Kopma</th><th>Toplam</th><th>Onaylı</th><th>Yanlış</th></tr></thead><tbody>${camHtml}</tbody></table>
  <h2>İnce Ayar &amp; Yanlış Alarm Notları</h2><ul>${faHtml}</ul>
  <div class="foot">Bu rapor 6698 sayılı KVKK'ya tam uyumlu olarak yalnızca anonim sayısal istatistiklerden üretilmiştir; kişisel veri veya yüz görüntüsü içermez. Motor: ${esc(sh.backend||'AI')} (${Number(sh.latency_ms||0).toFixed(0)} ms, ${Number(sh.analyze_fps||0).toFixed(1)} FPS).</div>
  </body></html>`;
  const win = window.open('', '_blank', 'width=900,height=760');
  if (!win) { toast('Tarayıcı açılır pencereyi engelledi.'); return; }
  win.document.open(); win.document.write(html); win.document.close();
  setTimeout(() => { win.focus(); win.print(); }, 250);
}

function exportPilotCsv() {
  const rows = [['Mağaza','Lisans','Çevrimiçi','Bugün Toplam','Bugün Doğru','7g Toplam','7g Doğru','7g Yanlış','Doğruluk %','7g Kurtarılan TL','En Riskli Saat','Motor','Gecikme ms']];
  for (const s of (STATE.data?.stores || [])) {
    const pr = s.pilot_report || {}, t = pr.today || {}, w = pr.last_7d || {}, sh = pr.system_health || {};
    rows.push([s.store_name, s.license_id, s.online ? 'Evet' : 'Hayır', t.total??'', t.confirmed??'', w.total??'', w.confirmed??'', w.false_alarms??'', w.precision_pct??'', w.est_saved_tl??'', w.peak_window??'', sh.backend??'', sh.latency_ms??'']);
  }
  downloadCsv(`ghost_pilot_raporlari_${new Date().toISOString().slice(0,10)}.csv`, rows);
}
function exportLicensesCsv() {
  const rows = [['Lisans ID','Mağaza','E-posta','Paket','Durum','Bitiş','HWID','Telegram Chat','VLM Bugün','VLM Kota']];
  for (const l of (STATE.data?.licenses || [])) {
    rows.push([l.license_id, l.store_name, l.email, l.tier, l.status, l.expires_ymd, l.hwid, l.telegram_chat_title || l.telegram_chat_id, l.vlm_used_today, l.daily_vlm_limit]);
  }
  downloadCsv(`ghost_lisanslar_${new Date().toISOString().slice(0,10)}.csv`, rows);
}
function exportVlmCsv() {
  const rows = [['Kimlik','Paket','Mağaza','Çağrı','Hırsızlık','Normal','Stage-2','Tahmini TL']];
  for (const u of (STATE.data?.vlm?.subjects || [])) {
    rows.push([u.subject, u.tier, u.store_name, u.calls_used, u.theft_count, u.normal_count, u.escalated_count, (Number(u.calls_used||0)*0.03).toFixed(2)]);
  }
  downloadCsv(`ghost_vlm_${new Date().toISOString().slice(0,10)}.csv`, rows);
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
  msg.textContent = ok ? '✓ Ayarlar SQLite veritabanına şifreli olarak kaydedildi.' : 'Kaydedilemedi.';
  document.getElementById('sTgTok').value = '';
  refreshAll();
}
async function testTelegram() {
  const msg = document.getElementById('setMsg');
  const { ok, data } = await api('/admin/api/telegram/test', { method: 'POST', body: '{}' });
  msg.className = ok ? 'msg ok' : 'msg err';
  msg.textContent = ok ? '✓ Telegram test mesajı başarıyla gönderildi!' : `Hata: ${data.detail || 'Token ve Chat ID girip önce kaydedin.'}`;
}

/* Remote Diagnostic Logs Modal */
async function openLogsModal(sid) {
  STATE.logsStoreId = sid;
  const st = (STATE.data?.stores || []).find(s => s.store_id === sid);
  document.getElementById('lmTitle').textContent = `🩺 ${st ? st.store_name : sid} — Uzaktan Tanı Logları`;
  document.getElementById('lmSub').textContent = `Mağaza ID: ${sid} • Şifreli & gizli anahtarları temizlenmiş teknik log`;
  document.getElementById('lmPre').textContent = 'Loglar yükleniyor...';
  document.getElementById('logsModal').classList.add('open');
  await fetchStoreLogs(sid);
}
function closeLogsModal() { document.getElementById('logsModal').classList.remove('open'); }
async function fetchStoreLogs(sid) {
  const { ok, data } = await api(`/admin/api/store/logs?store_id=${encodeURIComponent(sid)}`);
  if (!ok || !data.ok) { document.getElementById('lmPre').textContent = 'Loglar alınamadı.'; return; }
  STATE.logsData = data.logs || null;
  renderLogsView();
}
function setLogFilter(mode, btn) {
  STATE.logFilter = mode;
  document.querySelectorAll('#logSeg button').forEach(b => b.classList.toggle('active', b === btn));
  renderLogsLines();
}
function renderLogsView() {
  const d = STATE.logsData;
  const st = (STATE.data?.stores || []).find(s => s.store_id === STATE.logsStoreId);
  const probWrap = document.getElementById('lmProblems');
  const probs = d?.problems || st?.pilot_report?.problems || { count: 0, items: [] };
  if (probWrap) {
    const items = probs.items || [];
    if (items.length) {
      probWrap.innerHTML = `<div class="metric-box" style="border-color:rgba(239,68,68,0.45);">
        <h3><span>🚨 Tespit Edilen Pilot Market Sorunları (${items.length})</span><span class="pill pill-off">Kritik: ${probs.critical||0} • Uyarı: ${probs.warning||0}</span></h3>`
        + items.map(it => `<div class="metric-row" style="gap:10px;align-items:flex-start;">
          <span><span class="pill ${it.severity==='critical'?'pill-off':'pill-warn'}" style="margin-right:6px;">${it.severity==='critical'?'KRİTİK':'UYARI'}</span><strong>${esc(it.title)}</strong></span>
          <span style="color:var(--muted);text-align:right;max-width:48%;">${esc(it.detail)}</span>
        </div>`).join('') + `</div>`;
    } else {
      probWrap.innerHTML = `<div class="metric-box" style="border-color:rgba(16,185,129,0.4);padding:10px 14px;font-size:0.83rem;color:#6ee7b7;">✅ Aktif kritik sorun tespit edilmedi (kameralar, RAM, CPU, disk ve AI motoru sağlıklı).</div>`;
    }
  }
  const meta = document.getElementById('lmMeta');
  if (!d) {
    meta.innerHTML = '<div class="metric-box" style="font-size:0.82rem;color:var(--muted);">Bu mağazadan henüz canlı teknik log çekilmedi. Yukarıdaki <b>🚨 Tüm Sorunları &amp; 300 Logu Çek</b> butonuna basın.</div>';
    document.getElementById('lmPre').textContent = '—';
    return;
  }
  const cams = (d.cameras || []).map(c =>
    `<span class="pill ${c.connected ? 'pill-ok' : 'pill-off'}">${esc(c.name)}: ${c.connected ? c.fps + ' FPS' : 'KOPUK'}${c.dual_stream ? ' • SUB' : ''}${c.hw_decode ? ' • HW' : ''}${c.error ? ' (' + esc(c.error.slice(0,36)) + ')' : ''}</span>`
  ).join('');
  meta.innerHTML = `<div class="health-pills">
    <span class="pill pill-cyan">Sürüm: ${esc(d.app_version || '—')}</span>
    <span class="pill pill-cyan">Motor: ${esc(d.backend || '—')} (${d.latency_ms||0} ms • ${d.analyze_fps||0} FPS)</span>
    <span class="pill pill-cyan">Kamera: ${(d.cameras||[]).filter(c=>c.connected).length}/${(d.cameras||[]).length} • Tampon: ${d.ring_buffer_mb||0} MB • Takip: ${d.active_tracks||0}</span>
    <span class="pill ${(d.error_count||0) > 0 ? 'pill-off' : 'pill-ok'}">Log Hata: ${d.error_count||0} • Uyarı: ${d.warn_count||0}</span>
    <span class="pill pill-cyan">Lisans: ${esc(fmtYmd(d.license_expires_ymd))} (${d.license_max_cameras||0} kam)</span>
    <span class="pill pill-cyan">UTC: ${esc(d.collected_utc || '—')}</span>
  </div><div class="health-pills" style="max-height:110px;overflow-y:auto;margin-top:6px;">${cams}</div>`;
  renderLogsLines();
}
function renderLogsLines() {
  const d = STATE.logsData;
  if (!d || !Array.isArray(d.lines)) return;
  const q = (document.getElementById('qLogs').value || '').trim().toLowerCase();
  const lines = d.lines.filter(ln => {
    const up = ln.toUpperCase();
    if (STATE.logFilter === 'err' && !(up.includes('ERROR') || up.includes('CRITICAL') || up.includes('TRACEBACK'))) return false;
    if (STATE.logFilter === 'warn' && !(up.includes('WARN') || up.includes('ERROR') || up.includes('CRITICAL'))) return false;
    if (q && !ln.toLowerCase().includes(q)) return false;
    return true;
  });
  document.getElementById('lmPre').textContent = lines.length ? lines.join('\n') : '(Eşleşen log satırı yok)';
}
async function pullLiveLogs() {
  if (!STATE.logsStoreId) return;
  const { ok, data } = await api('/admin/api/store/command', {
    method: 'POST',
    body: JSON.stringify({ store_id: STATE.logsStoreId, command: 'pull_logs', payload: { max_lines: 300, include_problems: true } }),
  });
  if (ok) {
    toast('🚨 Canlı sorun taraması + 300 log satırı istendi; 6 sn içinde yenilenecek...');
    setTimeout(async () => { await refreshAll(false); await fetchStoreLogs(STATE.logsStoreId); }, 6000);
  } else {
    toast(data.error || 'Komut gönderilemedi');
  }
}
function downloadProblemBundle() {
  const st = (STATE.data?.stores || []).find(s => s.store_id === STATE.logsStoreId);
  const dump = {
    exported_utc: new Date().toISOString(),
    store: st || { store_id: STATE.logsStoreId },
    diagnostics: STATE.logsData || null,
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(dump, null, 2)], { type: 'application/json' }));
  a.download = `ghost_sorun_paketi_${String(STATE.logsStoreId || 'store').toLowerCase()}_${new Date().toISOString().slice(0,10)}.json`;
  a.click();
  toast('📦 Tam pilot sorun paketi (.json) indirildi');
}
function copyStoreLogs() {
  const txt = (STATE.logsData?.lines || []).join('\n');
  if (!txt) { toast('Kopyalanacak log yok'); return; }
  copyStr(txt, 'Tanı logları kopyalandı');
}
function downloadStoreLogs() {
  const txt = (STATE.logsData?.lines || []).join('\n');
  if (!txt) { toast('İndirilecek log yok'); return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([txt], { type: 'text/plain;charset=utf-8' }));
  a.download = `ghost_logs_${String(STATE.logsStoreId || 'store').toLowerCase()}_${new Date().toISOString().slice(0,10)}.log`;
  a.click();
}

/* Signed OTA Publish & VDS Backup */
async function publishOtaBundle() {
  const msg = document.getElementById('otaMsg');
  msg.className = 'msg';
  const ver = document.getElementById('otaVer').value.trim();
  const notes = document.getElementById('otaNotes').value.trim();
  const fileEl = document.getElementById('otaFile');
  if (!ver || !fileEl.files || !fileEl.files[0]) {
    msg.className = 'msg err'; msg.textContent = 'Lütfen sürüm etiketi ve .zip paketi seçin.'; return;
  }
  const buf = await fileEl.files[0].arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  const b64 = btoa(bin);
  const { ok, data } = await api('/admin/api/ota/publish', {
    method: 'POST',
    body: JSON.stringify({ version: ver, release_notes: notes, bundle_b64: b64 }),
  });
  if (!ok || !data.ok) { msg.className = 'msg err'; msg.textContent = `Yayınlanamadı: ${data.error || 'hata'}`; return; }
  msg.className = 'msg ok';
  msg.textContent = `✓ v${ver} Ed25519 ile imzalandı ve yayına alındı! "Tüm Filoyu Şimdi Güncelle" butonuyla dağıtabilirsin.`;
  fileEl.value = '';
  refreshAll();
}
async function runHubBackupNow() {
  const msg = document.getElementById('bkMsg');
  msg.className = 'msg';
  const { ok, data } = await api('/admin/api/backup/run', { method: 'POST', body: '{}' });
  if (!ok || !data.ok) { msg.className = 'msg err'; msg.textContent = `Yedek hatası: ${data.error || 'hata'}`; return; }
  msg.className = 'msg ok';
  msg.textContent = `✓ Şifreli yedek alındı ve doğrulandı: ${data.backup.file} (${data.backup.size_kb} KB)`;
  refreshAll();
}

function setAutoRefresh(ms) {
  clearInterval(STATE.refTimer);
  const v = Number(ms || 0);
  if (v > 0) STATE.refTimer = setInterval(() => { if (document.getElementById('appView').style.display !== 'none') refreshAll(); }, v);
}
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeVideo(); closeStoreModal(); closeLogsModal(); closePilotModal(); closeQrModal(); closeLicModal();
    return;
  }
  const tag = (document.activeElement?.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if (e.key === '/') {
    const active = document.querySelector('.panel.active input[id^="q"]');
    if (active) { e.preventDefault(); active.focus(); }
  } else if (e.key === 'r' || e.key === 'R') {
    if (document.getElementById('appView').style.display !== 'none') refreshAll(true);
  }
});

refreshAll();
setAutoRefresh(15000);
</script>
</body>
</html>
"""
