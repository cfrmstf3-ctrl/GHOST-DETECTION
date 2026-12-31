import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const BASE_URL = __ENV.HUB_URL || 'https://127.0.0.1:18443';
const ADMIN_PASSWORD = __ENV.HUB_ADMIN_PASSWORD || 'GhostK6LoadTestPass!2026';

const hbLatency = new Trend('ghost_heartbeat_ms');
const adminLatency = new Trend('ghost_admin_overview_ms');
const failRate = new Rate('ghost_failed_requests');

export const options = {
  insecureSkipTLSVerify: true,
  summaryTrendStats: ['avg', 'min', 'med', 'max', 'p(90)', 'p(95)', 'p(99)'],
  scenarios: {
    store_fleet_heartbeats: {
      executor: 'constant-vus',
      exec: 'storeFleetFlow',
      vus: 15,
      duration: '20s',
    },
    admin_command_plane: {
      executor: 'constant-vus',
      exec: 'adminDashboardFlow',
      vus: 5,
      duration: '20s',
      startTime: '2s',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    http_req_duration: ['p(95)<350', 'p(99)<700'],
    ghost_heartbeat_ms: ['p(95)<300'],
    ghost_admin_overview_ms: ['p(95)<400'],
    checks: ['rate>0.99'],
  },
};

export function setup() {
  const health = http.get(`${BASE_URL}/health`);
  check(health, { 'setup health 200': (r) => r.status === 200 });

  const loginRes = http.post(
    `${BASE_URL}/admin/login`,
    JSON.stringify({ password: ADMIN_PASSWORD }),
    { headers: { 'Content-Type': 'application/json' } }
  );
  check(loginRes, { 'setup admin login 200': (r) => r.status === 200 });

  const jar = http.cookieJar();
  const cookies = jar.cookiesForURL(BASE_URL);
  const sess = cookies.ghost_hub_sess ? cookies.ghost_hub_sess[0] : '';
  return { sessionCookie: sess };
}

export function storeFleetFlow() {
  const storeIdx = __VU;
  const storeId = `K6STORE${String(storeIdx).padStart(3, '0')}`;
  const payload = JSON.stringify({
    store_id: storeId,
    payload: {
      hwid: storeId,
      store_name: `Pilot Market ${storeIdx}`,
      license_id: `K6L${String(storeIdx).padStart(3, '0')}`,
      tier: 'PRO',
      app_version: '2.7.0',
      cameras_total: 8,
      cameras_online: 8,
      fps: 12.4,
      cpu_pct: 28.5,
      ram_pct: 41.2,
      disk_free_gb: 112.0,
      alerts_today: 2,
      visitors_today: 185,
      pilot_report: {
        generated_utc: new Date().toISOString(),
        today: {
          date: '31.12.2026',
          total: 2,
          confirmed: 2,
          false_alarms: 0,
          pending: 0,
          precision_pct: 100.0,
          peak_window: '17:00-19:00',
          est_saved_tl: 700,
          hourly: new Array(24).fill(0),
        },
        last_7d: {
          total: 10,
          confirmed: 9,
          false_alarms: 1,
          pending: 0,
          precision_pct: 90.0,
          peak_window: '17:00-19:00',
          est_saved_tl: 3150,
          avg_conf_pct: 87.5,
          hourly: new Array(24).fill(0),
          daily_trend: [],
        },
        false_alarm_causes: [{ cause: 'Kendi Telefonu', count: 1 }],
        by_camera: [{ name: 'Reyon 1', connected: true, fps: 12.4, reconnects: 0, downtime_sec: 0, alerts_7d: 5, confirmed_7d: 5, false_7d: 0 }],
        system_health: { backend: 'openvino-int8', latency_ms: 14.2, fps: 12.4, analyze_fps: 12.0, kvkk_blur: true, vlm_enabled: true },
      },
    },
  });

  const hb = http.post(`${BASE_URL}/api/heartbeat`, payload, {
    headers: { 'Content-Type': 'application/json' },
    tags: { endpoint: 'heartbeat' },
  });
  hbLatency.add(hb.timings.duration);
  const okHb = check(hb, {
    'heartbeat status 200': (r) => r.status === 200,
    'heartbeat ok true': (r) => {
      try { return JSON.parse(r.body).ok === true; } catch { return false; }
    },
  });
  failRate.add(!okHb);

  const sync = http.get(`${BASE_URL}/api/license/sync?license_id=K6L001&hwid=${storeId}`, {
    tags: { endpoint: 'license_sync' },
  });
  const okSync = check(sync, { 'license sync 200': (r) => r.status === 200 });
  failRate.add(!okSync);

  sleep(0.15);
}

export function adminDashboardFlow(data) {
  const headers = { Cookie: `ghost_hub_sess=${data.sessionCookie}` };

  const h = http.get(`${BASE_URL}/health`, { tags: { endpoint: 'health' } });
  const okH = check(h, { 'health 200': (r) => r.status === 200 });
  failRate.add(!okH);

  const ov = http.get(`${BASE_URL}/admin/api/overview`, { headers, tags: { endpoint: 'admin_overview' } });
  adminLatency.add(ov.timings.duration);
  const okOv = check(ov, {
    'overview 200': (r) => r.status === 200,
    'overview has fleet_pilot': (r) => {
      try { return Boolean(JSON.parse(r.body).fleet_pilot); } catch { return false; }
    },
  });
  failRate.add(!okOv);

  const pr = http.get(`${BASE_URL}/admin/api/store/pilot-report`, { headers, tags: { endpoint: 'pilot_report' } });
  const okPr = check(pr, { 'pilot-report 200': (r) => r.status === 200 });
  failRate.add(!okPr);

  sleep(0.25);
}

export function handleSummary(data) {
  return {
    'k6_summary.json': JSON.stringify(data, null, 2),
  };
}
