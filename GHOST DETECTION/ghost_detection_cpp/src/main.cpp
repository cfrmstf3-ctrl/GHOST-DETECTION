#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <bcrypt.h>
#include <shellapi.h>
#include <objidl.h>
#include <gdiplus.h>
#include <commctrl.h>
#include <shlwapi.h>
#include <commdlg.h>
#include <wincrypt.h>
#ifdef small
#undef small
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "alert_sound.h"
#include "http_client.h"
#include "json.hpp"

#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "crypt32.lib")

using namespace Gdiplus;
using json = nlohmann::json;

static constexpr const wchar_t* kAppVersionW = L"2.3.0";
// License acceptance stays bound to the 2.1.0 legal text (Section 4 unchanged).
static constexpr const char* kAppVersionA = "2.1.0";
static constexpr UINT WM_PROBE_RESULT = WM_APP + 11;

struct CameraStatusItem {
    std::string name;
    bool connected = false;
    std::string status = "Gelmiyor";
    std::string error;
};

// ---------------------------------------------------------------------------
// Data Models
// ---------------------------------------------------------------------------
struct AlertItem {
    std::string id;
    std::wstring timestamp;
    std::wstring camera_name;
    std::wstring reason;
    std::wstring body_image_path;
    std::wstring face_image_path;
    std::wstring video_path;
    std::wstring video_status = L"recording";
    double video_duration_sec = 0.0;
    double confidence = 0.0;
    int track_id = 0;
    std::wstring status = L"pending";
    std::string body_b64; // inline body JPEG (live alerts only)
};

struct EngineStats {
    bool connected = false;
    bool camera_connected = false;
    bool model_loaded = false;
    bool save_face_crops = false;
    bool shelf_ready = false;
    double fps = 0.0;
    double analyze_fps = 0.0;
    double latency_ms = 0.0;
    int person_count = 0;
    int recording_clips = 0;
    int clip_queue_pending = 0;
    int camera_count = 1;
    int total_alerts = 0;
    int dropped_frames = 0;
    int watchdog_reconnects = 0;
    bool blur_warning = false;
    bool running = false;
    bool stgcn_loaded = false;
    bool temporal_loaded = false;
    bool multimodal_loaded = false;
    bool focus_zoom_enabled = true;
    bool fall_detection_enabled = true;
    bool heatmap_enabled = false;
    std::wstring performance_profile = L"balanced";
    std::wstring tracker = L"iou";
    std::map<std::string, double> stage_ms;
    std::vector<std::string> camera_names;
    std::vector<CameraStatusItem> camera_statuses;
    std::wstring model_name = L"yolov8n-pose.onnx";
    std::wstring infer_backend = L"openvino-320";
    std::wstring alerts_dir;
    std::wstring health_error;
};

struct AppConfig {
    bool first_run_done = true;
    std::string source = "0";
    std::string camera_name = "Kamera 1";
    std::string sensitivity_tier = "medium"; // "low" | "medium" | "high"
    bool sound_enabled = true;
    bool save_face_crops = false;
    bool draw_skeleton = true;
    std::string performance_profile = "balanced"; // "eco" | "balanced" | "pro"
    bool focus_zoom_enabled = true;
    bool fall_detection_enabled = true;
    bool heatmap_enabled = false;
    std::string extra_cameras;
    std::string telegram_chat_id;
    bool telegram_configured = false;
    std::string email_sender;
    std::string email_receiver;
    bool email_configured = false;
};

// ---------------------------------------------------------------------------
// Helpers: UTF-8 <-> UTF-16 & ProgramData Paths + UI Log
// ---------------------------------------------------------------------------
static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring out(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n);
    return out;
}

static std::string wide_to_utf8(const std::wstring& s) {
    if (s.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string out(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n, nullptr, nullptr);
    return out;
}

static std::wstring get_program_data_root() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"GHOST_DATA_DIR", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::wstring(buf);
    n = GetEnvironmentVariableW(L"PROGRAMDATA", buf, MAX_PATH);
    std::wstring base = (n > 0 && n < MAX_PATH) ? std::wstring(buf) : L"C:\\ProgramData";
    std::wstring pd = base + L"\\Ghost Detection";
    if (GetFileAttributesW((pd + L"\\config\\api_token.dpapi").c_str()) != INVALID_FILE_ATTRIBUTES) {
        return pd;
    }
    wchar_t local_buf[MAX_PATH] = {};
    DWORD ln = GetEnvironmentVariableW(L"LOCALAPPDATA", local_buf, MAX_PATH);
    if (ln > 0 && ln < MAX_PATH) {
        std::wstring ld = std::wstring(local_buf) + L"\\Ghost Detection";
        if (GetFileAttributesW((ld + L"\\config\\api_token.dpapi").c_str()) != INVALID_FILE_ATTRIBUTES) {
            return ld;
        }
    }
    return pd;
}

static void log_ui_event(const std::string& msg) {
    std::wstring root = get_program_data_root();
    std::wstring log_dir = root + L"\\logs";
    CreateDirectoryW(root.c_str(), nullptr);
    CreateDirectoryW(log_dir.c_str(), nullptr);
    std::wstring log_path = log_dir + L"\\ui.log";
    std::ofstream ofs(log_path.c_str(), std::ios::app);
    if (!ofs.is_open()) return;
    std::time_t now = std::time(nullptr);
    std::tm tm_val = {};
    localtime_s(&tm_val, &now);
    char ts[32];
    std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_val);
    ofs << ts << " [UI] " << msg << "\n";
}

static bool load_local_api_token() {
    std::wstring tok_path = get_program_data_root() + L"\\config\\api_token.dpapi";
    std::wstring tok = ghost::read_dpapi_token_file(tok_path);
    if (!tok.empty()) {
        ghost::set_api_token(tok);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Global Application State
// ---------------------------------------------------------------------------
static HWND g_hwnd = nullptr;
static std::atomic<bool> g_running{true};
static std::atomic<bool> g_mjpeg_active{false};
static std::atomic<bool> g_mjpeg_restart{false};
static std::atomic<bool> g_config_loaded{false};
static HANDLE g_ai_process = nullptr;
static std::mutex g_proc_mutex;

static std::mutex g_state_mutex;
static std::vector<uint8_t> g_latest_jpeg;
static EngineStats g_stats;
static AppConfig g_config;
static std::string g_selected_camera; // "" = all/composite
static std::vector<AlertItem> g_alerts;
static std::string g_last_seen_alert_id;
static std::string g_banner_alert_id;      // newest unseen alert shown as banner on every page
static ULONGLONG g_banner_since = 0;
static uint64_t g_frame_seq = 0;           // bumps for every received JPEG
static std::atomic<ULONGLONG> g_ws_last_msg{0};
static std::atomic<int> g_page_atomic{0};  // mirrored UI page (worker threads read it)
static std::atomic<bool> g_zones_dirty{true};
static std::atomic<bool> g_tel_dirty{false};
static uint32_t g_anim_tick = 0;

struct Telemetry {
    bool valid = false;
    double cpu_pct = 0.0;
    double ram_pct = 0.0;
    double gpu_temp_c = -1.0;
    std::wstring load_level = L"normal";
    int clip_active = 0;
    int clip_pending = 0;
    int total_reconnects = 0;
    bool native_dll = false;
    std::wstring event_bus;
};
static Telemetry g_tel;
// Normalized (0..1) zone polygons per camera, fetched from /shelf and /zones
static std::map<std::string, std::vector<std::vector<Gdiplus::PointF>>> g_shelf_polys;
static std::map<std::string, std::vector<std::vector<Gdiplus::PointF>>> g_cashier_polys;
static std::map<std::string, std::vector<std::vector<Gdiplus::PointF>>> g_exclude_polys;
// Draw modes 4..6: alert and privacy zones. Several may be drawn per camera.
struct ExtraZone { const char* kind; const wchar_t* name; const wchar_t* tag; const wchar_t* hint; };
static const ExtraZone kExtraZones[3] = {
    {"restricted", L"Yasak Bölge", L"YASAK", L"YASAK BÖLGE: Buraya giren veya elini uzatan olursa uyarılırsınız. Sağ tık / Enter: kaydet, Esc: iptal"},
    {"loitering", L"Bekleme Bölgesi", L"BEKLEME", L"BEKLEME BÖLGESİ: Burada 1 dakikadan uzun kalan olursa uyarılırsınız. Sağ tık / Enter: kaydet, Esc: iptal"},
    {"privacy", L"Gizlilik (Karart)", L"GİZLİ", L"GİZLİLİK: Bu alan görüntü ve kayıtlarda karartılır, burada tespit YAPILMAZ. Sağ tık / Enter: kaydet, Esc: iptal"},
};
static std::map<std::string, std::vector<std::vector<Gdiplus::PointF>>> g_extra_polys[3];
static std::wstring g_runtime_launch_error;
static std::unordered_map<std::wstring, std::shared_ptr<Image>> g_img_cache;

static Image* get_cached_image(const std::wstring& path) {
    if (path.empty()) return nullptr;
    auto it = g_img_cache.find(path);
    if (it != g_img_cache.end()) return it->second.get();
    if (g_img_cache.size() > 120) g_img_cache.clear();
    auto img = std::shared_ptr<Image>(new Image(path.c_str()));
    if (img->GetLastStatus() != Ok) return nullptr;
    Image* raw = img.get();
    g_img_cache[path] = std::move(img);
    return raw;
}


// ---------------------------------------------------------------------------
// Start / Stop Embedded Python AI Engine (Zero System PATH Dependency)
// ---------------------------------------------------------------------------
static bool start_ai_engine(bool show_error_box = false) {
    auto resp = ghost::http_get(L"127.0.0.1", 8765, L"/health", 450);
    if (resp.ok) {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_runtime_launch_error.clear();
        return true;
    }

    wchar_t exe_dir_buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe_dir_buf, MAX_PATH);
    PathRemoveFileSpecW(exe_dir_buf);
    std::wstring exe_dir(exe_dir_buf);

    // Search relative to GhostDetection.exe ONLY (no hardcoded developer paths, no system PATH python)
    std::vector<std::wstring> engine_candidates = {
        exe_dir + L"\\ai_engine",
        exe_dir + L"\\..\\ai_engine",
        exe_dir + L"\\..\\..\\ai_engine"
    };

    std::wstring engine_dir;
    for (const auto& dir : engine_candidates) {
        if (GetFileAttributesW((dir + L"\\server.py").c_str()) != INVALID_FILE_ATTRIBUTES) {
            engine_dir = dir;
            break;
        }
    }
    if (engine_dir.empty()) {
        std::wstring err = L"ai_engine\\server.py kurulum klasorunde bulunamadi.";
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_runtime_launch_error = err;
        }
        log_ui_event("Hata: ai_engine/server.py bulunamadi.");
        if (show_error_box) {
            MessageBoxW(g_hwnd, (err + L"\n\nUygulamayi kurulum paketiyle yeniden kurun.").c_str(), L"Ghost Detection - Motor Hatasi", MB_OK | MB_ICONERROR);
        }
        return false;
    }

    // Prefer shipped standalone embedded CPython runtime next to exe; dev .venv as development fallback
    std::vector<std::wstring> py_candidates = {
        exe_dir + L"\\runtime\\python.exe",
        engine_dir + L"\\runtime\\python.exe",
        engine_dir + L"\\..\\runtime\\python.exe",
        engine_dir + L"\\.venv\\Scripts\\python.exe"
    };
    std::wstring python_exe;
    for (const auto& p : py_candidates) {
        if (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) {
            python_exe = p;
            break;
        }
    }
    if (python_exe.empty()) {
        std::wstring err = L"Gomulu Python calisma zamani (runtime\\python.exe) bulunamadi.";
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_runtime_launch_error = err;
        }
        log_ui_event("Hata: gomulu runtime/python.exe bulunamadi.");
        if (show_error_box) {
            MessageBoxW(g_hwnd, (err + L"\n\nLutfen GhostDetection_Setup.exe ile temiz kurulum yapin.").c_str(), L"Ghost Detection - Calisma Zamani Eksik", MB_OK | MB_ICONERROR);
        }
        return false;
    }

    std::lock_guard<std::mutex> plock(g_proc_mutex);
    if (g_ai_process) {
        DWORD code = 0;
        if (GetExitCodeProcess(g_ai_process, &code) && code == STILL_ACTIVE) {
            return true;
        }
        CloseHandle(g_ai_process);
        g_ai_process = nullptr;
    }

    std::wstring cmd = L"\"" + python_exe + L"\" -I \"" + engine_dir + L"\\server.py\" 8765";
    // Note: embedded runtime uses ._pth; dev .venv ignores -I site-packages if isolated, so use -I only for embedded runtime
    if (python_exe.find(L".venv") != std::wstring::npos) {
        cmd = L"\"" + python_exe + L"\" \"" + engine_dir + L"\\server.py\" 8765";
    }

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi = {};
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');

    if (CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, engine_dir.c_str(), &si, &pi)) {
        g_ai_process = pi.hProcess;
        CloseHandle(pi.hThread);
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_runtime_launch_error.clear();
        log_ui_event("Yapay zeka motoru baslatildi.");
        return true;
    }

    std::wstring err = L"Yapay zeka motor sureci baslatilamadi (CreateProcess hatasi).";
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_runtime_launch_error = err;
    }
    log_ui_event("Hata: CreateProcessW basarisiz.");
    if (show_error_box) {
        MessageBoxW(g_hwnd, err.c_str(), L"Ghost Detection - Motor Hatasi", MB_OK | MB_ICONERROR);
    }
    return false;
}

static void stop_ai_engine() {
    // Graceful token-authenticated /shutdown first; wait up to 3s before TerminateProcess fallback
    load_local_api_token();
    auto resp = ghost::http_post_json(L"127.0.0.1", 8765, L"/shutdown", "{}", 1500);
    if (resp.ok) {
        log_ui_event("Motora duzgun kapatma (/shutdown) gonderildi.");
    }

    std::lock_guard<std::mutex> plock(g_proc_mutex);
    if (g_ai_process) {
        DWORD wait_res = WaitForSingleObject(g_ai_process, 3000);
        if (wait_res != WAIT_OBJECT_0) {
            log_ui_event("Motor 3 sn icinde kapanmadi; son care TerminateProcess cagrildi.");
            TerminateProcess(g_ai_process, 0);
            WaitForSingleObject(g_ai_process, 1000);
        } else {
            log_ui_event("Motor 3 sn icinde duzgun kapandi.");
        }
        CloseHandle(g_ai_process);
        g_ai_process = nullptr;
    }
}

// ---------------------------------------------------------------------------
// Real JSON Parsing (nlohmann::json)
// ---------------------------------------------------------------------------
static AlertItem alert_from_json(const json& j) {
    AlertItem item;
    item.id = j.value("id", "");
    item.timestamp = utf8_to_wide(j.value("timestamp", ""));
    item.camera_name = utf8_to_wide(j.value("camera_name", ""));
    item.reason = utf8_to_wide(j.value("reason", ""));
    item.body_image_path = utf8_to_wide(j.value("suspect_image_path", ""));
    item.face_image_path = utf8_to_wide(j.value("face_image_path", ""));
    item.video_path = utf8_to_wide(j.value("video_path", ""));
    item.video_status = utf8_to_wide(j.value("video_status", "recording"));
    if (item.video_status.empty()) item.video_status = L"recording";
    item.status = utf8_to_wide(j.value("status", "pending"));
    if (item.status.empty()) item.status = L"pending";
    item.video_duration_sec = j.value("video_duration_sec", 0.0);
    item.confidence = j.value("confidence", 0.0);
    item.track_id = j.value("track_id", 0);
    if (j.contains("suspect_image_base64") && j["suspect_image_base64"].is_string())
        item.body_b64 = j["suspect_image_base64"].get<std::string>();
    return item;
}

static void apply_stats_json(const json& s) {
    if (!s.is_object()) return;
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_stats.connected = true;
    g_stats.camera_connected = s.value("camera_connected", g_stats.camera_connected);
    g_stats.model_loaded = s.value("model_loaded", g_stats.model_loaded);
    g_stats.save_face_crops = s.value("save_face_crops", g_stats.save_face_crops);
    g_stats.shelf_ready = s.value("shelf_ready", g_stats.shelf_ready);
    g_stats.fps = s.value("fps", g_stats.fps);
    g_stats.analyze_fps = s.value("analyze_fps", g_stats.analyze_fps);
    g_stats.latency_ms = s.value("latency_ms", g_stats.latency_ms);
    g_stats.person_count = s.value("person_count", g_stats.person_count);
    g_stats.recording_clips = s.value("recording_clips", g_stats.recording_clips);
    g_stats.clip_queue_pending = s.value("clip_queue_pending", g_stats.clip_queue_pending);
    g_stats.camera_count = s.value("camera_count", g_stats.camera_count);
    g_stats.total_alerts = s.value("total_alerts", g_stats.total_alerts);
    g_stats.dropped_frames = s.value("dropped_frames", g_stats.dropped_frames);
    g_stats.watchdog_reconnects = s.value("watchdog_reconnects", g_stats.watchdog_reconnects);
    g_stats.blur_warning = s.value("blur_warning", g_stats.blur_warning);
    g_stats.running = s.value("running", g_stats.running);
    g_stats.stgcn_loaded = s.value("stgcn_loaded", g_stats.stgcn_loaded);
    g_stats.temporal_loaded = s.value("temporal_loaded", g_stats.temporal_loaded);
    g_stats.multimodal_loaded = s.value("multimodal_loaded", g_stats.multimodal_loaded);
    g_stats.focus_zoom_enabled = s.value("focus_zoom_enabled", g_stats.focus_zoom_enabled);
    g_stats.fall_detection_enabled = s.value("fall_detection_enabled", g_stats.fall_detection_enabled);
    g_stats.heatmap_enabled = s.value("heatmap_enabled", g_stats.heatmap_enabled);
    if (s.contains("performance_profile") && s["performance_profile"].is_string())
        g_stats.performance_profile = utf8_to_wide(s["performance_profile"].get<std::string>());
    if (s.contains("tracker") && s["tracker"].is_string())
        g_stats.tracker = utf8_to_wide(s["tracker"].get<std::string>());
    if (s.contains("stage_ms") && s["stage_ms"].is_object()) {
        g_stats.stage_ms.clear();
        for (auto it = s["stage_ms"].begin(); it != s["stage_ms"].end(); ++it) {
            if (it.value().is_number()) g_stats.stage_ms[it.key()] = it.value().get<double>();
        }
    }
    if (s.contains("hardware_telemetry") && s["hardware_telemetry"].is_object()) {
        const auto& hw = s["hardware_telemetry"];
        g_tel.cpu_pct = hw.value("cpu_pct", g_tel.cpu_pct);
        g_tel.ram_pct = hw.value("ram_pct", g_tel.ram_pct);
        if (hw.contains("load_level") && hw["load_level"].is_string())
            g_tel.load_level = utf8_to_wide(hw["load_level"].get<std::string>());
        g_tel.valid = true;
    }
    if (s.contains("camera_names") && s["camera_names"].is_array()) {
        g_stats.camera_names.clear();
        for (const auto& cn : s["camera_names"]) {
            if (cn.is_string()) g_stats.camera_names.push_back(cn.get<std::string>());
        }
    }
    if (s.contains("camera_statuses") && s["camera_statuses"].is_array()) {
        g_stats.camera_statuses.clear();
        for (const auto& cs : s["camera_statuses"]) {
            if (!cs.is_object()) continue;
            CameraStatusItem item;
            item.name = cs.value("name", "");
            item.connected = cs.value("connected", false);
            item.status = cs.value("status", item.connected ? "Bagli" : "Gelmiyor");
            item.error = cs.value("error", "");
            if (!item.name.empty()) g_stats.camera_statuses.push_back(std::move(item));
        }
    }
    if (s.contains("model_name") && s["model_name"].is_string())
        g_stats.model_name = utf8_to_wide(s["model_name"].get<std::string>());
    if (s.contains("infer_backend") && s["infer_backend"].is_string())
        g_stats.infer_backend = utf8_to_wide(s["infer_backend"].get<std::string>());
    if (s.contains("alerts_dir") && s["alerts_dir"].is_string())
        g_stats.alerts_dir = utf8_to_wide(s["alerts_dir"].get<std::string>());
    if (s.contains("error") && s["error"].is_string())
        g_stats.health_error = utf8_to_wide(s["error"].get<std::string>());
    else if (s.contains("error") && s["error"].is_null())
        g_stats.health_error.clear();
}

static void apply_alerts_list_json(const json& arr, bool allow_sound) {
    if (!arr.is_array()) return;
    std::vector<AlertItem> parsed;
    for (const auto& el : arr) {
        if (!el.is_object()) continue;
        AlertItem item = alert_from_json(el);
        if (!item.id.empty()) parsed.push_back(std::move(item));
    }
    bool trigger_alarm = false;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        if (!parsed.empty()) {
            if (g_last_seen_alert_id.empty()) {
                // Initial load on startup: do not ring siren for old historical alerts
                g_last_seen_alert_id = parsed[0].id;
            } else if (parsed[0].id != g_last_seen_alert_id) {
                g_last_seen_alert_id = parsed[0].id;
                g_banner_alert_id = parsed[0].id;
                g_banner_since = GetTickCount64();
                trigger_alarm = allow_sound && g_config.sound_enabled;
            }
            // Keep inline JPEGs of live alerts when the list is refreshed from HTTP history
            for (auto& p : parsed) {
                if (!p.body_b64.empty()) continue;
                for (const auto& old : g_alerts) {
                    if (old.id == p.id) { p.body_b64 = old.body_b64; break; }
                }
            }
        }
        g_alerts = std::move(parsed);
    }
    if (trigger_alarm) ghost_play_alarm_async();
}

static void handle_ws_message(const std::string& raw) {
    try {
        json msg = json::parse(raw);
        g_ws_last_msg.store(GetTickCount64());
        std::string typ = msg.value("type", "");
        if (typ == "init") {
            if (msg.contains("alerts")) apply_alerts_list_json(msg["alerts"], false);
            if (msg.contains("stats")) apply_stats_json(msg["stats"]);
        } else if (typ == "stats") {
            if (msg.contains("data")) apply_stats_json(msg["data"]);
        } else if (typ == "alert" && msg.contains("data") && msg["data"].is_object()) {
            AlertItem item = alert_from_json(msg["data"]);
            if (!item.id.empty()) {
                bool trigger_alarm = false;
                {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    auto it = std::find_if(g_alerts.begin(), g_alerts.end(), [&](const AlertItem& a) { return a.id == item.id; });
                    if (it != g_alerts.end()) {
                        *it = item;
                    } else {
                        g_alerts.insert(g_alerts.begin(), item);
                        if (g_alerts.size() > 100) g_alerts.pop_back();
                    }
                    if (item.id != g_last_seen_alert_id) {
                        g_last_seen_alert_id = item.id;
                        g_banner_alert_id = item.id;
                        g_banner_since = GetTickCount64();
                        trigger_alarm = g_config.sound_enabled;
                    }
                }
                if (trigger_alarm) ghost_play_alarm_async();
            }
        }
        if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
    } catch (...) {
    }
}

static void fetch_server_config_once() {
    auto resp = ghost::http_get(L"127.0.0.1", 8765, L"/config", 1000);
    if (!resp.ok) return;
    try {
        json j = json::parse(resp.text());
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_config.first_run_done = j.value("first_run_done", true);
            g_config.source = j.value("source", "0");
            g_config.camera_name = j.value("camera_name", "Kamera 1");
            g_config.sensitivity_tier = j.value("sensitivity_tier", "medium");
            g_config.sound_enabled = j.value("sound_enabled", true);
            g_config.save_face_crops = j.value("save_face_crops", false);
            g_config.draw_skeleton = j.value("draw_skeleton", true);
            g_config.performance_profile = j.value("performance_profile", "balanced");
            g_config.focus_zoom_enabled = j.value("focus_zoom_enabled", true);
            g_config.fall_detection_enabled = j.value("fall_detection_enabled", true);
            g_config.heatmap_enabled = j.value("heatmap_enabled", false);
            g_config.extra_cameras = j.value("extra_cameras", "");
            g_config.telegram_chat_id = j.value("telegram_chat_id", "");
            g_config.telegram_configured = j.value("telegram_configured", false);
            g_config.email_sender = j.value("email_sender", "");
            g_config.email_receiver = j.value("email_receiver", "");
            g_config.email_configured = j.value("email_configured", false);
            g_stats.save_face_crops = g_config.save_face_crops;
        }
        g_config_loaded.store(true);
    } catch (...) {
    }
}

// ---------------------------------------------------------------------------
// Background Workers: Health+Fallback, WebSocket Alerts, MJPEG Video
// ---------------------------------------------------------------------------
static void ws_worker_loop() {
    while (g_running.load()) {
        if (ghost::get_api_token().empty()) {
            load_local_api_token();
        }
        if (ghost::get_api_token().empty()) {
            Sleep(300);
            continue;
        }
        ghost::ws_listen(L"127.0.0.1", 8765, L"/ws/alerts", g_running, handle_ws_message);
        if (g_running.load()) {
            Sleep(600);
        }
    }
}

static void mjpeg_worker_loop() {
    while (g_running.load()) {
        if (ghost::get_api_token().empty()) {
            load_local_api_token();
        }
        if (ghost::get_api_token().empty()) {
            Sleep(250);
            continue;
        }
        std::string cam;
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            cam = g_selected_camera;
        }
        std::wstring path = L"/video_feed";
        if (!cam.empty()) {
            path += L"?camera=" + ghost::url_encode_utf8(cam);
        }
        g_mjpeg_restart.store(false);
        g_mjpeg_active.store(true);
        ghost::stream_mjpeg(
            L"127.0.0.1",
            8765,
            path,
            g_running,
            g_mjpeg_restart,
            [](std::vector<uint8_t>&& frame) {
                ++g_anim_tick;
                {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    g_latest_jpeg = std::move(frame);
                    ++g_frame_seq;
                    g_stats.connected = true;
                }
                if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
            }
        );
        g_mjpeg_active.store(false);
        if (g_running.load() && !g_mjpeg_restart.load()) {
            Sleep(400);
        }
    }
}

static std::vector<std::vector<Gdiplus::PointF>> parse_polys_json(const json& v) {
    std::vector<std::vector<Gdiplus::PointF>> out;
    if (!v.is_array() || v.empty()) return out;
    // Rect form [x1, y1, x2, y2]
    if (v.size() == 4 && v[0].is_number()) {
        float x1 = v[0].get<float>(), y1 = v[1].get<float>(), x2 = v[2].get<float>(), y2 = v[3].get<float>();
        out.push_back({{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}});
        return out;
    }
    // Single polygon [[x, y], ...]
    if (v[0].is_array() && !v[0].empty() && v[0][0].is_number()) {
        std::vector<Gdiplus::PointF> poly;
        for (const auto& p : v) {
            if (p.is_array() && p.size() >= 2) poly.push_back({p[0].get<float>(), p[1].get<float>()});
        }
        if (poly.size() >= 3) out.push_back(std::move(poly));
        return out;
    }
    // List of polygons [[[x, y], ...], ...]
    for (const auto& poly_j : v) {
        auto sub = parse_polys_json(poly_j);
        for (auto& s : sub) out.push_back(std::move(s));
    }
    return out;
}

static void fetch_zones_once() {
    auto sh = ghost::http_get(L"127.0.0.1", 8765, L"/shelf", 800);
    auto zn = ghost::http_get(L"127.0.0.1", 8765, L"/zones", 800);
    std::map<std::string, std::vector<std::vector<Gdiplus::PointF>>> shelves, cashiers, excludes, extras[3];
    try {
        if (sh.ok) {
            json j = json::parse(sh.text());
            if (j.contains("cameras") && j["cameras"].is_object()) {
                for (auto it = j["cameras"].begin(); it != j["cameras"].end(); ++it) shelves[it.key()] = parse_polys_json(it.value());
            }
        }
        if (zn.ok) {
            json j = json::parse(zn.text());
            if (j.contains("cameras") && j["cameras"].is_object()) {
                for (auto it = j["cameras"].begin(); it != j["cameras"].end(); ++it) {
                    if (it.value().is_object()) {
                        if (it.value().contains("cashier"))
                            cashiers[it.key()] = parse_polys_json(it.value()["cashier"]);
                        if (it.value().contains("exclude"))
                            excludes[it.key()] = parse_polys_json(it.value()["exclude"]);
                        for (int z = 0; z < 3; ++z)
                            if (it.value().contains(kExtraZones[z].kind))
                                extras[z][it.key()] = parse_polys_json(it.value()[kExtraZones[z].kind]);
                    }
                }
            }
        }
    } catch (...) {
    }
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (sh.ok) g_shelf_polys = std::move(shelves);
    if (zn.ok) {
        g_cashier_polys = std::move(cashiers);
        g_exclude_polys = std::move(excludes);
        for (int z = 0; z < 3; ++z) g_extra_polys[z] = std::move(extras[z]);
    }
}

static void fetch_telemetry_once() {
    auto r = ghost::http_get(L"127.0.0.1", 8765, L"/telemetry", 900);
    if (!r.ok) return;
    try {
        json j = json::parse(r.text());
        std::lock_guard<std::mutex> lock(g_state_mutex);
        if (j.contains("hardware") && j["hardware"].is_object()) {
            const auto& hw = j["hardware"];
            g_tel.cpu_pct = hw.value("cpu_pct", 0.0);
            g_tel.ram_pct = hw.value("ram_pct", 0.0);
            g_tel.gpu_temp_c = (hw.contains("gpu_temp_c") && hw["gpu_temp_c"].is_number()) ? hw["gpu_temp_c"].get<double>() : -1.0;
            if (hw.contains("load_level") && hw["load_level"].is_string())
                g_tel.load_level = utf8_to_wide(hw["load_level"].get<std::string>());
        }
        if (j.contains("clip_queue") && j["clip_queue"].is_object()) {
            g_tel.clip_active = j["clip_queue"].value("active", 0);
            g_tel.clip_pending = j["clip_queue"].value("pending", 0);
        }
        if (j.contains("watchdog") && j["watchdog"].is_object())
            g_tel.total_reconnects = j["watchdog"].value("total_reconnects", 0);
        g_tel.native_dll = j.value("native_cpp_dll", false);
        if (j.contains("event_bus") && j["event_bus"].is_object() && j["event_bus"].contains("backend") && j["event_bus"]["backend"].is_string())
            g_tel.event_bus = utf8_to_wide(j["event_bus"]["backend"].get<std::string>());
        g_tel.valid = true;
    } catch (...) {
    }
}

static void health_worker_loop() {
    start_ai_engine(true);

    // Fast startup handshake (< 150 ms polling)
    for (int i = 0; i < 60 && g_running.load(); ++i) {
        auto h = ghost::http_get(L"127.0.0.1", 8765, L"/health", 250);
        if (h.ok) {
            load_local_api_token();
            fetch_server_config_once();
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_stats.connected = true;
            break;
        }
        Sleep(120);
    }

    int tick = 0;
    while (g_running.load()) {
        ++g_anim_tick;

        // Periodic /health check (every ~1.2s)
        if (tick % 4 == 0) {
            auto h = ghost::http_get(L"127.0.0.1", 8765, L"/health", 450);
            if (h.ok) {
                if (ghost::get_api_token().empty()) load_local_api_token();
                if (!g_config_loaded.load() && !ghost::get_api_token().empty()) {
                    fetch_server_config_once();
                }
                try {
                    json hj = json::parse(h.text());
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    g_stats.connected = true;
                    g_stats.model_loaded = hj.value("model_loaded", g_stats.model_loaded);
                    g_stats.camera_connected = hj.value("camera_connected", g_stats.camera_connected);
                    if (hj.contains("error") && hj["error"].is_string()) {
                        g_stats.health_error = utf8_to_wide(hj["error"].get<std::string>());
                    } else if (hj.contains("error") && hj["error"].is_null()) {
                        g_stats.health_error.clear();
                    }
                } catch (...) {
                }
            } else {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                g_stats.connected = false;
                if (g_stats.health_error.empty()) {
                    g_stats.health_error = g_runtime_launch_error.empty()
                        ? L"127.0.0.1:8765 baglantisi koptu."
                        : g_runtime_launch_error;
                }
            }
        }

        // Snapshot HTTP fallback ONLY when MJPEG stream is down
        if (!g_mjpeg_active.load() && !ghost::get_api_token().empty()) {
            std::string cam;
            {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                cam = g_selected_camera;
            }
            std::wstring spath = L"/snapshot.jpg";
            if (!cam.empty()) spath += L"?camera=" + ghost::url_encode_utf8(cam);
            auto snap = ghost::http_get(L"127.0.0.1", 8765, spath, 350);
            if (snap.ok && !snap.body.empty()) {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                g_latest_jpeg = std::move(snap.body);
                ++g_frame_seq;
            }
        }

        bool have_token = !ghost::get_api_token().empty();
        // HTTP polling fallback whenever the WebSocket channel is silent (>3 s)
        if (have_token && GetTickCount64() - g_ws_last_msg.load() > 3000) {
            auto st = ghost::http_get(L"127.0.0.1", 8765, L"/stats", 600);
            if (st.ok) {
                try { apply_stats_json(json::parse(st.text())); } catch (...) {}
            }
            if (tick % 3 == 0) {
                auto al = ghost::http_get(L"127.0.0.1", 8765, L"/alerts", 900);
                if (al.ok) {
                    try {
                        json aj = json::parse(al.text());
                        if (aj.contains("alerts")) apply_alerts_list_json(aj["alerts"], true);
                    } catch (...) {}
                }
            }
        }
        // System page telemetry (~1.5 s or immediate on tab switch)
        if (have_token && (g_tel_dirty.exchange(false) || (g_page_atomic.load() == 6 && tick % 5 == 0))) {
            fetch_telemetry_once();
        }
        if (have_token && g_zones_dirty.exchange(false)) {
            fetch_zones_once();
        }

        if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
        ++tick;
        Sleep(300);
    }
}

// ---------------------------------------------------------------------------
// GDI+ Helpers
// ---------------------------------------------------------------------------
static std::unique_ptr<Image> image_from_bytes(const std::vector<uint8_t>& bytes) {
    if (bytes.empty()) return nullptr;
    HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, bytes.size());
    if (!hMem) return nullptr;
    void* ptr = GlobalLock(hMem);
    if (!ptr) {
        GlobalFree(hMem);
        return nullptr;
    }
    memcpy(ptr, bytes.data(), bytes.size());
    GlobalUnlock(hMem);

    IStream* stream = nullptr;
    if (CreateStreamOnHGlobal(hMem, TRUE, &stream) != S_OK) {
        GlobalFree(hMem);
        return nullptr;
    }
    auto img = std::unique_ptr<Image>(Image::FromStream(stream));
    stream->Release();
    if (!img || img->GetLastStatus() != Ok) return nullptr;
    return img;
}

static void draw_rounded_rect(Graphics& g, Brush* fill, Pen* border, float x, float y, float w, float h, float r) {
    if (w <= 1 || h <= 1) return;
    float d = (std::min)(r * 2.0f, (std::min)(w, h));
    GraphicsPath path;
    path.AddArc(x, y, d, d, 180, 90);
    path.AddArc(x + w - d, y, d, d, 270, 90);
    path.AddArc(x + w - d, y + h - d, d, d, 0, 90);
    path.AddArc(x, y + h - d, d, d, 90, 90);
    path.CloseFigure();
    if (fill) g.FillPath(fill, &path);
    if (border) g.DrawPath(border, &path);
}

static void draw_image_fit(Graphics& g, Image* img, float x, float y, float w, float h, RECT* out_fit = nullptr) {
    if (!img || img->GetLastStatus() != Ok || w <= 1 || h <= 1) return;
    float iw = (float)img->GetWidth();
    float ih = (float)img->GetHeight();
    if (iw <= 0 || ih <= 0) return;
    float sc = (std::min)(w / iw, h / ih);
    float dw = iw * sc;
    float dh = ih * sc;
    float ox = x + (w - dw) * 0.5f;
    float oy = y + (h - dh) * 0.5f;
    if (out_fit) {
        *out_fit = {(LONG)ox, (LONG)oy, (LONG)(ox + dw), (LONG)(oy + dh)};
    }
    g.DrawImage(img, ox, oy, dw, dh);
}

// ===========================================================================
//  TEK PANEL MASAÜSTÜ ARAYÜZÜ (v2.2)
//  Tüm işlevler tek pencerede: canlı izleme, olaylar & kanıtlar, kameralar,
//  raf/kasa bölgeleri, video dosyası analizi, ayarlar ve sistem sağlığı.
//  Açılır pencere (pop-up) yoktur; tüm formlar panelin içine gömülüdür.
// ===========================================================================

enum Page { P_LIVE = 0, P_EVENTS, P_CAMERAS, P_ZONES, P_VIDEO, P_SETTINGS, P_SYSTEM, P_COUNT };
enum IconId { IC_EYE, IC_BELL, IC_CAMERA, IC_ZONE, IC_FILM, IC_GEAR, IC_PULSE, IC_SHIELD };
enum BtnKind { BK_PRIMARY, BK_DANGER, BK_SUCCESS, BK_GHOST, BK_SUBTLE, BK_WARN };
enum EditId { ED_CAM_ADDR = 0, ED_CAM_NAME, ED_TG_TOKEN, ED_TG_CHAT, ED_MAIL_FROM, ED_MAIL_PASS, ED_MAIL_TO, ED_VIDEO_NAME, ED_COUNT };
static constexpr UINT WM_UI_TOAST = WM_APP + 21;
static constexpr UINT_PTR kUiTimer = 77;
static const char* kVideoPrefix = "Video - ";

// ---------------------------------------------------------------- Theme ----
namespace th {
static const Color bg(255, 7, 10, 18);
static const Color rail(255, 11, 15, 26);
static const Color card(255, 16, 21, 34);
static const Color card2(255, 21, 28, 44);
static const Color field(255, 10, 14, 24);
static const Color border(255, 32, 41, 60);
static const Color border2(255, 46, 58, 82);
static const Color text(255, 241, 245, 249);
static const Color muted(255, 148, 163, 184);
static const Color dim(255, 94, 108, 132);
static const Color accent(255, 99, 102, 241);
static const Color accentHi(255, 129, 140, 248);
static const Color sky(255, 56, 189, 248);
static const Color green(255, 34, 197, 94);
static const Color amber(255, 245, 158, 11);
static const Color red(255, 239, 68, 68);
static const Color rose(255, 225, 29, 72);
static const Color violet(255, 168, 85, 247);
static Color alpha(const Color& c, BYTE a) { return Color(a, c.GetR(), c.GetG(), c.GetB()); }
}  // namespace th

struct UiFonts {
    std::unique_ptr<FontFamily> fam;
    std::unique_ptr<Font> brand, h1, h2, title, body, bodyB, small, smallB, tiny, kpi, huge;
};
static UiFonts F;

static void ui_create_fonts() {
    const wchar_t* names[] = {L"Segoe UI", L"Segoe UI Variable Text", L"Tahoma", L"Arial", L"DejaVu Sans"};
    for (const wchar_t* n : names) {
        auto fam = std::make_unique<FontFamily>(n);
        if (fam->GetLastStatus() == Ok && fam->IsAvailable()) { F.fam = std::move(fam); break; }
    }
    if (!F.fam) F.fam.reset(FontFamily::GenericSansSerif()->Clone());
    auto mk = [](float px, int style) { return std::make_unique<Font>(F.fam.get(), px, style, UnitPixel); };
    F.brand = mk(13.5f, FontStyleBold);
    F.h1 = mk(21.0f, FontStyleBold);
    F.h2 = mk(16.0f, FontStyleBold);
    F.title = mk(14.0f, FontStyleBold);
    F.body = mk(13.0f, FontStyleRegular);
    F.bodyB = mk(13.0f, FontStyleBold);
    F.small = mk(11.5f, FontStyleRegular);
    F.smallB = mk(11.5f, FontStyleBold);
    F.tiny = mk(10.0f, FontStyleBold);
    F.kpi = mk(26.0f, FontStyleBold);
    F.huge = mk(34.0f, FontStyleBold);
}

static void ui_destroy_fonts() {
    F.brand.reset(); F.h1.reset(); F.h2.reset(); F.title.reset(); F.body.reset(); F.bodyB.reset();
    F.small.reset(); F.smallB.reset(); F.tiny.reset(); F.kpi.reset(); F.huge.reset(); F.fam.reset();
}

// ------------------------------------------------------------- UI state ----
static float g_scale = 1.0f;
static int g_page = P_LIVE;
static PointF g_mouse(-1000.f, -1000.f);
struct Hit { RectF r; std::function<void()> fn; };
static std::vector<Hit> g_hits, g_hits_build;

static HWND g_edits[ED_COUNT] = {};
static int g_edit_page[ED_COUNT] = {P_CAMERAS, P_CAMERAS, P_SETTINGS, P_SETTINGS, P_VIDEO};
static RectF g_edit_want[ED_COUNT];
static bool g_edit_show[ED_COUNT] = {};
static RECT g_edit_applied[ED_COUNT] = {};
static bool g_edit_visible[ED_COUNT] = {};
static HFONT g_edit_font = nullptr;
static HBRUSH g_edit_brush = nullptr;

// Live frame (decoded once per received JPEG; reused for every repaint)
static std::unique_ptr<Bitmap> g_frame_bmp;
static uint64_t g_frame_bmp_seq = 0;
static RectF g_live_fit;  // logical rect where the current frame was drawn

// Zone drawing
static int g_draw_mode = 0;  // 0 = off, 1 = shelf, 2 = cashier, 3 = exclude (mask), 4.. = kExtraZones
static bool g_dragging = false;
static PointF g_drag_a, g_drag_b;
static std::vector<PointF> g_poly_pts;

// Events
static int g_ev_filter = 0;  // 0 all, 1 pending, 2 caught, 3 false alarm
static std::string g_sel_alert_id;
static float g_ev_scroll = 0.f;
static RectF g_ev_list_rect;
static float g_ev_list_content_h = 0.f;
static std::unordered_map<std::string, std::shared_ptr<Bitmap>> g_alert_img_cache;

// Cameras / video analysis
static std::wstring g_probe_msg;
static int g_probe_state = 0;  // 0 idle, 1 running, 2 ok, 3 fail
static std::wstring g_video_path;
static std::wstring g_video_msg;
static int g_video_state = 0;
static std::atomic<bool> g_busy_discover{false};

// Settings draft
struct SettingsDraft {
    bool loaded = false;
    std::string tier = "medium";
    std::string profile = "balanced";
    bool sound = true;
    bool face = false;
    bool skeleton = true;
    bool focus_zoom = true;
    bool fall_detect = true;
    bool heatmap = false;
};
static SettingsDraft g_draft;

// Toasts
struct Toast { std::wstring text; int kind; ULONGLONG until; };
static std::mutex g_toast_mutex;
static std::vector<Toast> g_toasts;

static void push_toast(const std::wstring& text, int kind = 0) {  // 0 info, 1 ok, 2 error
    {
        std::lock_guard<std::mutex> lock(g_toast_mutex);
        g_toasts.push_back({text, kind, GetTickCount64() + 3800});
        if (g_toasts.size() > 4) g_toasts.erase(g_toasts.begin());
    }
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

// ------------------------------------------------------------ Utilities ----
static std::wstring wfmt(const wchar_t* fmt, ...) {
    wchar_t buf[512];
    va_list ap;
    va_start(ap, fmt);
    _vsnwprintf(buf, 511, fmt, ap);
    va_end(ap);
    buf[511] = 0;
    return buf;
}

static std::shared_ptr<Bitmap> bitmap_from_bytes(const std::vector<uint8_t>& bytes) {
    auto img = image_from_bytes(bytes);
    if (!img) return nullptr;
    UINT w = img->GetWidth(), h = img->GetHeight();
    if (w == 0 || h == 0) return nullptr;
    auto bmp = std::make_shared<Bitmap>((INT)w, (INT)h, PixelFormat32bppPARGB);
    if (bmp->GetLastStatus() != Ok) return nullptr;
    Graphics gg(bmp.get());
    gg.DrawImage(img.get(), 0, 0, (INT)w, (INT)h);
    return bmp;
}

static std::vector<uint8_t> read_file_bytes(const std::wstring& path) {
    std::vector<uint8_t> out;
    if (path.empty()) return out;
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return out;
    LARGE_INTEGER sz = {};
    if (GetFileSizeEx(f, &sz) && sz.QuadPart > 0 && sz.QuadPart < 64 * 1024 * 1024) {
        out.resize((size_t)sz.QuadPart);
        DWORD rd = 0;
        if (!ReadFile(f, out.data(), (DWORD)out.size(), &rd, nullptr) || rd != out.size()) out.clear();
    }
    CloseHandle(f);
    return out;
}

static std::vector<uint8_t> base64_decode(const std::string& b64) {
    std::vector<uint8_t> out;
    if (b64.empty()) return out;
    DWORD n = 0;
    if (!CryptStringToBinaryA(b64.c_str(), (DWORD)b64.size(), CRYPT_STRING_BASE64, nullptr, &n, nullptr, nullptr)) return out;
    out.resize(n);
    if (!CryptStringToBinaryA(b64.c_str(), (DWORD)b64.size(), CRYPT_STRING_BASE64, out.data(), &n, nullptr, nullptr)) out.clear();
    return out;
}

// Body photo of an alert: inline JPEG first (no disk IO), evidence file second. File handles are never kept open.
static Bitmap* alert_body_bitmap(const AlertItem& a) {
    auto it = g_alert_img_cache.find(a.id);
    if (it != g_alert_img_cache.end()) return it->second.get();
    std::shared_ptr<Bitmap> bmp;
    if (!a.body_b64.empty()) bmp = bitmap_from_bytes(base64_decode(a.body_b64));
    if (!bmp) bmp = bitmap_from_bytes(read_file_bytes(a.body_image_path));
    if (!bmp) return nullptr;  // retried on later frames (file may still be writing)
    if (g_alert_img_cache.size() > 160) g_alert_img_cache.clear();
    g_alert_img_cache[a.id] = bmp;
    return bmp.get();
}

static Bitmap* face_bitmap(const AlertItem& a) {
    if (a.face_image_path.empty()) return nullptr;
    std::string key = "face:" + a.id;
    auto it = g_alert_img_cache.find(key);
    if (it != g_alert_img_cache.end()) return it->second.get();
    auto bmp = bitmap_from_bytes(read_file_bytes(a.face_image_path));
    if (!bmp) return nullptr;
    g_alert_img_cache[key] = bmp;
    return bmp.get();
}

static void update_frame_bitmap() {
    std::vector<uint8_t> jpg;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        if (g_frame_seq == g_frame_bmp_seq || g_latest_jpeg.empty()) return;
        jpg = g_latest_jpeg;
        seq = g_frame_seq;
    }
    auto bmp = bitmap_from_bytes(jpg);
    g_frame_bmp_seq = seq;
    if (!bmp) return;
    g_frame_bmp.reset(new Bitmap(bmp->GetWidth(), bmp->GetHeight(), PixelFormat32bppPARGB));
    Graphics gg(g_frame_bmp.get());
    gg.DrawImage(bmp.get(), 0, 0, (INT)bmp->GetWidth(), (INT)bmp->GetHeight());
}

static void open_folder(const std::wstring& dir) {
    CreateDirectoryW(dir.c_str(), nullptr);
    ShellExecuteW(nullptr, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

static std::wstring alerts_dir_path() {
    std::wstring dir;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        dir = g_stats.alerts_dir;
    }
    return dir.empty() ? get_program_data_root() + L"\\alerts" : dir;
}

static void set_selected_camera(const std::string& cam) {
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        if (g_selected_camera == cam) return;
        g_selected_camera = cam;
    }
    g_mjpeg_restart.store(true);
}

static std::wstring get_edit_text(EditId id) {
    if (!g_edits[id]) return L"";
    int n = GetWindowTextLengthW(g_edits[id]);
    std::wstring s(n, L'\0');
    if (n > 0) GetWindowTextW(g_edits[id], &s[0], n + 1);
    return s;
}

static std::wstring trim_w(const std::wstring& s) {
    size_t a = s.find_first_not_of(L" \t\r\n\"");
    if (a == std::wstring::npos) return L"";
    size_t b = s.find_last_not_of(L" \t\r\n\"");
    return s.substr(a, b - a + 1);
}

// ------------------------------------------------------ Draw primitives ----
static void make_round_path(GraphicsPath& path, const RectF& r, float rad) {
    float d = (std::min)(rad * 2.0f, (std::min)(r.Width, r.Height));
    if (d < 1.0f) { path.AddRectangle(r); return; }
    path.AddArc(r.X, r.Y, d, d, 180, 90);
    path.AddArc(r.X + r.Width - d, r.Y, d, d, 270, 90);
    path.AddArc(r.X + r.Width - d, r.Y + r.Height - d, d, d, 0, 90);
    path.AddArc(r.X, r.Y + r.Height - d, d, d, 90, 90);
    path.CloseFigure();
}

static void fill_round(Graphics& g, const RectF& r, float rad, const Color& c) {
    if (r.Width <= 0 || r.Height <= 0) return;
    GraphicsPath p;
    make_round_path(p, r, rad);
    SolidBrush b(c);
    g.FillPath(&b, &p);
}

static void stroke_round(Graphics& g, const RectF& r, float rad, const Color& c, float w = 1.0f) {
    if (r.Width <= 0 || r.Height <= 0) return;
    GraphicsPath p;
    make_round_path(p, r, rad);
    Pen pen(c, w);
    g.DrawPath(&pen, &p);
}

static void draw_card(Graphics& g, const RectF& r, float rad = 14.f) {
    fill_round(g, r, rad, th::card);
    stroke_round(g, r, rad, th::border);
}

static void draw_text(Graphics& g, const std::wstring& s, Font* f, const Color& c, const RectF& r,
                      int ha = 0, int va = 1, bool wrap = false) {
    if (s.empty() || !f) return;
    StringFormat fmt;
    fmt.SetAlignment(ha == 0 ? StringAlignmentNear : (ha == 1 ? StringAlignmentCenter : StringAlignmentFar));
    fmt.SetLineAlignment(va == 0 ? StringAlignmentNear : (va == 1 ? StringAlignmentCenter : StringAlignmentFar));
    fmt.SetTrimming(wrap ? StringTrimmingWord : StringTrimmingEllipsisCharacter);
    if (!wrap) fmt.SetFormatFlags(StringFormatFlagsNoWrap);
    SolidBrush b(c);
    g.DrawString(s.c_str(), (INT)s.size(), f, r, &fmt, &b);
}

static float text_w(Graphics& g, const std::wstring& s, Font* f) {
    if (s.empty()) return 0.f;
    RectF out;
    StringFormat fmt(StringFormat::GenericTypographic());
    fmt.SetFormatFlags(StringFormatFlagsMeasureTrailingSpaces | StringFormatFlagsNoWrap);
    g.MeasureString(s.c_str(), (INT)s.size(), f, PointF(0, 0), &fmt, &out);
    return out.Width;
}

static bool hovered(const RectF& r) { return r.Contains(g_mouse); }
static void add_hit(const RectF& r, std::function<void()> fn) { g_hits_build.push_back({r, std::move(fn)}); }

static void draw_icon(Graphics& g, int ic, float cx, float cy, float s, const Color& c, float pw = 1.7f) {
    Pen p(c, pw);
    p.SetLineJoin(LineJoinRound);
    p.SetStartCap(LineCapRound);
    p.SetEndCap(LineCapRound);
    SolidBrush b(c);
    float h = s * 0.5f;
    switch (ic) {
        case IC_EYE: {
            GraphicsPath path;
            path.AddBezier(cx - h, cy, cx - h * 0.45f, cy - h * 0.95f, cx + h * 0.45f, cy - h * 0.95f, cx + h, cy);
            path.AddBezier(cx + h, cy, cx + h * 0.45f, cy + h * 0.95f, cx - h * 0.45f, cy + h * 0.95f, cx - h, cy);
            g.DrawPath(&p, &path);
            g.FillEllipse(&b, cx - h * 0.32f, cy - h * 0.32f, h * 0.64f, h * 0.64f);
            break;
        }
        case IC_BELL: {
            GraphicsPath path;
            path.AddArc(cx - h * 0.62f, cy - h * 0.9f, h * 1.24f, h * 1.24f, 180, 180);
            path.AddLine(cx + h * 0.62f, cy - h * 0.28f, cx + h * 0.8f, cy + h * 0.5f);
            path.AddLine(cx + h * 0.8f, cy + h * 0.5f, cx - h * 0.8f, cy + h * 0.5f);
            path.CloseFigure();
            g.DrawPath(&p, &path);
            g.DrawLine(&p, cx - h * 0.22f, cy + h * 0.85f, cx + h * 0.22f, cy + h * 0.85f);
            break;
        }
        case IC_CAMERA: {
            GraphicsPath path;
            make_round_path(path, RectF(cx - h, cy - h * 0.55f, s, h * 1.35f), h * 0.25f);
            g.DrawPath(&p, &path);
            g.DrawEllipse(&p, cx - h * 0.38f, cy - h * 0.25f, h * 0.76f, h * 0.76f);
            g.DrawLine(&p, cx - h * 0.45f, cy - h * 0.55f, cx - h * 0.25f, cy - h * 0.85f);
            g.DrawLine(&p, cx - h * 0.25f, cy - h * 0.85f, cx + h * 0.25f, cy - h * 0.85f);
            g.DrawLine(&p, cx + h * 0.25f, cy - h * 0.85f, cx + h * 0.45f, cy - h * 0.55f);
            break;
        }
        case IC_ZONE: {
            PointF pts[5] = {{cx, cy - h}, {cx + h, cy - h * 0.25f}, {cx + h * 0.6f, cy + h}, {cx - h * 0.6f, cy + h}, {cx - h, cy - h * 0.25f}};
            Pen dash(c, pw);
            dash.SetDashStyle(DashStyleDash);
            g.DrawPolygon(&dash, pts, 5);
            for (auto& pt : pts) g.FillEllipse(&b, pt.X - 2.2f, pt.Y - 2.2f, 4.4f, 4.4f);
            break;
        }
        case IC_FILM: {
            GraphicsPath path;
            make_round_path(path, RectF(cx - h, cy - h * 0.75f, s, h * 1.5f), h * 0.25f);
            g.DrawPath(&p, &path);
            PointF tri[3] = {{cx - h * 0.3f, cy - h * 0.38f}, {cx + h * 0.42f, cy}, {cx - h * 0.3f, cy + h * 0.38f}};
            g.FillPolygon(&b, tri, 3);
            break;
        }
        case IC_GEAR: {
            for (int i = 0; i < 8; ++i) {
                double a = i * 3.14159265 / 4.0;
                g.DrawLine(&p, cx + (float)cos(a) * h * 0.62f, cy + (float)sin(a) * h * 0.62f, cx + (float)cos(a) * h * 0.98f, cy + (float)sin(a) * h * 0.98f);
            }
            g.DrawEllipse(&p, cx - h * 0.62f, cy - h * 0.62f, h * 1.24f, h * 1.24f);
            g.DrawEllipse(&p, cx - h * 0.24f, cy - h * 0.24f, h * 0.48f, h * 0.48f);
            break;
        }
        case IC_PULSE: {
            PointF pts[6] = {{cx - h, cy}, {cx - h * 0.45f, cy}, {cx - h * 0.18f, cy - h * 0.75f}, {cx + h * 0.18f, cy + h * 0.75f}, {cx + h * 0.42f, cy}, {cx + h, cy}};
            g.DrawLines(&p, pts, 6);
            break;
        }
        case IC_SHIELD: {
            GraphicsPath path;
            path.AddLine(cx, cy - h, cx + h * 0.85f, cy - h * 0.62f);
            path.AddBezier(cx + h * 0.85f, cy - h * 0.62f, cx + h * 0.85f, cy + h * 0.3f, cx + h * 0.4f, cy + h * 0.72f, cx, cy + h);
            path.AddBezier(cx, cy + h, cx - h * 0.4f, cy + h * 0.72f, cx - h * 0.85f, cy + h * 0.3f, cx - h * 0.85f, cy - h * 0.62f);
            path.CloseFigure();
            g.FillPath(&b, &path);
            break;
        }
    }
}

static void button(Graphics& g, const RectF& r, const std::wstring& label, BtnKind k, std::function<void()> fn,
                   bool enabled = true, bool active = false) {
    bool hov = enabled && hovered(r);
    Color fill, line, txt = th::text;
    switch (k) {
        case BK_PRIMARY: fill = hov ? th::accentHi : th::accent; line = fill; break;
        case BK_DANGER: fill = hov ? Color(255, 248, 85, 85) : th::red; line = fill; break;
        case BK_SUCCESS: fill = hov ? Color(255, 52, 211, 120) : Color(255, 22, 163, 74); line = fill; break;
        case BK_WARN: fill = hov ? Color(255, 251, 176, 36) : Color(255, 217, 119, 6); line = fill; break;
        case BK_GHOST:
            fill = active ? th::alpha(th::accent, 60) : (hov ? th::card2 : th::alpha(th::card2, 0));
            line = active ? th::accent : th::border2;
            break;
        default:
            fill = active ? th::alpha(th::accent, 70) : (hov ? th::border2 : th::card2);
            line = active ? th::accent : fill;
            break;
    }
    if (!enabled) { fill = th::card2; line = th::border; txt = th::dim; }
    fill_round(g, r, 9.f, fill);
    stroke_round(g, r, 9.f, line);
    draw_text(g, label, F.bodyB.get(), txt, r, 1, 1);
    if (enabled && fn) add_hit(r, std::move(fn));
}

static void pill(Graphics& g, float x, float y, const std::wstring& label, const Color& c, float* out_w = nullptr, bool dot = true) {
    float tw = text_w(g, label, F.smallB.get());
    float w = tw + (dot ? 30.f : 20.f);
    RectF r(x, y, w, 24.f);
    fill_round(g, r, 12.f, th::alpha(c, 34));
    stroke_round(g, r, 12.f, th::alpha(c, 90));
    if (dot) {
        SolidBrush b(c);
        g.FillEllipse(&b, x + 10.f, y + 8.5f, 7.f, 7.f);
    }
    draw_text(g, label, F.smallB.get(), c, RectF(x + (dot ? 22.f : 10.f), y, tw + 6.f, 24.f), 0, 1);
    if (out_w) *out_w = w;
}

static void toggle(Graphics& g, float x, float y, float w, const std::wstring& label, const std::wstring& sub, bool on,
                   std::function<void()> fn) {
    RectF row(x, y, w, sub.empty() ? 36.f : 50.f);
    if (hovered(row)) fill_round(g, row, 10.f, th::alpha(th::card2, 200));
    draw_text(g, label, F.bodyB.get(), th::text, RectF(x + 12, y + 4, w - 90, 20), 0, 1);
    if (!sub.empty()) draw_text(g, sub, F.small.get(), th::muted, RectF(x + 12, y + 25, w - 90, 18), 0, 1);
    RectF sw(x + w - 62, y + (row.Height - 24) / 2, 46, 24);
    fill_round(g, sw, 12.f, on ? th::accent : th::border2);
    SolidBrush knob(Color(255, 255, 255, 255));
    float kx = on ? sw.X + sw.Width - 21 : sw.X + 3;
    g.FillEllipse(&knob, kx, sw.Y + 3, 18.f, 18.f);
    add_hit(row, std::move(fn));
}

static void card_header(Graphics& g, const RectF& card, const std::wstring& title, const std::wstring& sub = L"") {
    draw_text(g, title, F.title.get(), th::text, RectF(card.X + 18, card.Y + 14, card.Width - 36, 20), 0, 1);
    if (!sub.empty()) draw_text(g, sub, F.small.get(), th::muted, RectF(card.X + 18, card.Y + 35, card.Width - 36, 18), 0, 1);
}

// Text field = styled box + native EDIT child positioned inside it after painting.
static void text_field(Graphics& g, EditId id, const RectF& r, const std::wstring& label) {
    draw_text(g, label, F.smallB.get(), th::muted, RectF(r.X, r.Y, r.Width, 18), 0, 1);
    RectF box(r.X, r.Y + 22, r.Width, 38);
    bool focused = g_edits[id] && GetFocus() == g_edits[id];
    fill_round(g, box, 9.f, th::field);
    stroke_round(g, box, 9.f, focused ? th::accent : th::border2, focused ? 1.6f : 1.0f);
    g_edit_want[id] = RectF(box.X + 12, box.Y + 10, box.Width - 24, 19);
    g_edit_show[id] = true;
    HWND e = g_edits[id];
    add_hit(box, [e]() { if (e) { SetFocus(e); SendMessageW(e, EM_SETSEL, 0, -1); } });
}

static void draw_bitmap_fit(Graphics& g, Bitmap* bmp, const RectF& r, RectF* out_fit = nullptr, bool cover = false) {
    if (!bmp || r.Width < 2 || r.Height < 2) return;
    float iw = (float)bmp->GetWidth(), ih = (float)bmp->GetHeight();
    if (iw <= 0 || ih <= 0) return;
    float sc = cover ? (std::max)(r.Width / iw, r.Height / ih) : (std::min)(r.Width / iw, r.Height / ih);
    float dw = iw * sc, dh = ih * sc;
    RectF dst(r.X + (r.Width - dw) * 0.5f, r.Y + (r.Height - dh) * 0.5f, dw, dh);
    if (cover) {
        Region old;
        g.GetClip(&old);
        g.SetClip(r);
        g.DrawImage(bmp, dst);
        g.SetClip(&old);
    } else {
        g.DrawImage(bmp, dst);
    }
    if (out_fit) *out_fit = dst;
}

static void bar(Graphics& g, const RectF& r, double frac, const Color& c) {
    frac = (std::max)(0.0, (std::min)(1.0, frac));
    fill_round(g, r, r.Height / 2, th::border);
    if (frac > 0.005) fill_round(g, RectF(r.X, r.Y, (std::max)(r.Height, (float)(r.Width * frac)), r.Height), r.Height / 2, c);
}

// --------------------------------------------------------- Status texts ----
static Color status_color(const std::wstring& st) {
    if (st == L"caught" || st == L"confirmed") return th::green;
    if (st == L"false_alarm") return th::dim;
    return th::amber;
}
static std::wstring status_label(const std::wstring& st) {
    if (st == L"caught" || st == L"confirmed") return L"Doğrulandı";
    if (st == L"false_alarm") return L"Yanlış alarm";
    return L"Bekliyor";
}
static std::wstring video_label(const AlertItem& a) {
    if (a.video_status == L"ready") return wfmt(L"Kanıt videosu hazır (%.0f sn)", a.video_duration_sec);
    if (a.video_status == L"failed") return L"Video kaydı başarısız";
    if (a.video_status == L"queued_drop") return L"Kayıt kuyruğu dolu";
    return L"30 sn kanıt videosu kaydediliyor…";
}

// ------------------------------------------------------------- Actions ----
static void post_alert_feedback(const std::string& alert_id, const std::string& verdict) {
    if (alert_id.empty()) return;
    std::wstring path = L"/alerts/" + utf8_to_wide(alert_id) + L"/feedback";
    json body = {{"verdict", verdict}};
    ghost::http_post_json(L"127.0.0.1", 8765, path, body.dump());
}

static void set_alert_status(const std::string& id, const wchar_t* local_status, const char* verdict) {
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        for (auto& a : g_alerts) if (a.id == id) a.status = local_status;
        if (g_banner_alert_id == id) g_banner_alert_id.clear();
    }
    std::string v = verdict;
    std::thread([id, v]() { post_alert_feedback(id, v); }).detach();
    push_toast(std::string(verdict) == "false_alarm" ? L"Yanlış alarm olarak işaretlendi (model geri bildirimi kaydedildi)" : L"Olay doğrulandı ve kayda geçti", 1);
}

static std::string current_zone_camera() {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (!g_selected_camera.empty()) return g_selected_camera;
    if (!g_stats.camera_names.empty()) return g_stats.camera_names[0];
    return g_config.camera_name;
}

static void post_zone_points(std::vector<PointF> pts_norm, int mode, const std::string& cam) {
    json jpts = json::array();
    for (const auto& p : pts_norm) jpts.push_back({p.X, p.Y});
    ghost::HttpResponse r;
    if (mode >= 4) {
        json body = {{"camera_name", cam}, {"kind", kExtraZones[mode - 4].kind}, {"polygons", json::array({jpts})}, {"append", true}};
        r = ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
    } else if (mode == 2 || mode == 3) {
        const char* kind = (mode == 3) ? "exclude" : "cashier";
        json body = {{"camera_name", cam}, {"kind", kind}, {"polygons", json::array({jpts})}};
        r = ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
    } else {
        json body = {{"camera_name", cam}, {"points", jpts}};
        r = ghost::http_post_json(L"127.0.0.1", 8765, L"/shelf", body.dump());
    }
    g_zones_dirty.store(true);
    const wchar_t* ok_msg = (mode == 3) ? L"Maskeleme (Hariç Tut) bölgesi kaydedildi: "
                                        : (mode == 2 ? L"Kasa bölgesi kaydedildi: " : L"Raf bölgesi kaydedildi: ");
    push_toast(r.ok ? (mode >= 4 ? std::wstring(kExtraZones[mode - 4].name) + L" kaydedildi: " : std::wstring(ok_msg)) + utf8_to_wide(cam)
                    : std::wstring(L"Bölge kaydedilemedi (motor bağlantısı yok)"), r.ok ? 1 : 2);
}

static PointF to_norm(const PointF& p) {
    auto c01 = [](float v) { return (std::max)(0.f, (std::min)(1.f, v)); };
    return PointF(c01((p.X - g_live_fit.X) / (std::max)(1.f, g_live_fit.Width)), c01((p.Y - g_live_fit.Y) / (std::max)(1.f, g_live_fit.Height)));
}

static void finish_polygon() {
    if (g_poly_pts.size() >= 3) {
        std::vector<PointF> pts;
        for (auto& p : g_poly_pts) pts.push_back(to_norm(p));
        int mode = g_draw_mode;
        std::string cam = current_zone_camera();
        std::thread([pts, mode, cam]() { post_zone_points(pts, mode, cam); }).detach();
    }
    g_poly_pts.clear();
    g_draw_mode = 0;
}

static void cancel_drawing() {
    g_poly_pts.clear();
    g_dragging = false;
    g_draw_mode = 0;
}

static void restart_engine_async() {
    push_toast(L"Yapay zekâ motoru başlatılıyor…");
    std::thread([]() {
        start_ai_engine(true);
        load_local_api_token();
        fetch_server_config_once();
        g_mjpeg_restart.store(true);
    }).detach();
}

static void send_test_alert() {
    std::thread([]() {
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/test-alert", "{}");
        if (!r.ok) push_toast(L"Test uyarısı gönderilemedi: motor bağlı değil", 2);
    }).detach();
}

static void probe_camera_async(const std::wstring& addr, const std::wstring& name, bool is_video) {
    std::string src = wide_to_utf8(addr), nm = wide_to_utf8(name);
    if (is_video) { g_video_state = 1; g_video_msg = L"Video açılıyor ve analiz hattına ekleniyor…"; }
    else { g_probe_state = 1; g_probe_msg = L"Bağlanılıyor… (en fazla 3 sn)"; }
    std::thread([src, nm, is_video]() {
        json body = {{"source", src}, {"camera_name", nm}, {"save_if_ok", true}};
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/probe", body.dump(), 6500);
        bool ok = false;
        try { ok = r.ok && json::parse(r.text()).value("ok", false); } catch (...) {}
        if (g_hwnd) PostMessageW(g_hwnd, WM_PROBE_RESULT, (WPARAM)(ok ? 1 : 0), (LPARAM)(is_video ? 1 : 0));
        if (ok && is_video) set_selected_camera(nm);
    }).detach();
}

static void remove_camera_async(const std::string& name) {
    std::thread([name]() {
        json body = {{"camera_name", name}};
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/remove", body.dump(), 4000);
        std::wstring err;
        bool ok = false;
        try {
            json j = json::parse(r.text());
            ok = j.value("ok", false);
            err = utf8_to_wide(j.value("error", ""));
        } catch (...) {}
        if (ok) {
            {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                if (g_selected_camera == name) g_selected_camera.clear();
            }
            g_mjpeg_restart.store(true);
            push_toast(L"Kaldırıldı: " + utf8_to_wide(name), 1);
        } else {
            push_toast(L"Kaldırılamadı" + (err.empty() ? std::wstring() : L": " + err), 2);
        }
    }).detach();
}

static void discover_cameras_async() {
    if (g_busy_discover.exchange(true)) return;
    push_toast(L"USB / dahili kameralar taranıyor…");
    std::thread([]() {
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/discover", "{}", 15000);
        int n = 0;
        try { n = (int)json::parse(r.text()).value("found", json::array()).size(); } catch (...) {}
        g_busy_discover.store(false);
        push_toast(r.ok ? wfmt(L"Tarama tamamlandı: %d kamera bulundu", n) : std::wstring(L"Tarama başarısız: motor bağlı değil"), r.ok ? 1 : 2);
        g_mjpeg_restart.store(true);
    }).detach();
}

static void choose_video_file() {
    wchar_t buf[MAX_PATH * 2] = {};
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_hwnd;
    ofn.lpstrFilter = L"Video dosyaları (*.mp4;*.avi;*.mkv;*.mov;*.wmv)\0*.mp4;*.avi;*.mkv;*.mov;*.wmv;*.m4v\0Tüm dosyalar\0*.*\0";
    ofn.lpstrFile = buf;
    ofn.nMaxFile = MAX_PATH * 2;
    ofn.lpstrTitle = L"Analiz edilecek video dosyasını seçin";
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_EXPLORER | OFN_HIDEREADONLY;
    if (!GetOpenFileNameW(&ofn)) return;
    g_video_path = buf;
    std::wstring fname = PathFindFileNameW(buf);
    size_t dot = fname.find_last_of(L'.');
    if (dot != std::wstring::npos) fname = fname.substr(0, dot);
    if (fname.size() > 28) fname = fname.substr(0, 28);
    if (g_edits[ED_VIDEO_NAME]) SetWindowTextW(g_edits[ED_VIDEO_NAME], fname.c_str());
    g_video_state = 0;
    g_video_msg = L"Dosya seçildi. “Analizi Başlat” ile aynı canlı karar hattında işlenir.";
}

static void save_settings() {
    std::string tok = wide_to_utf8(trim_w(get_edit_text(ED_TG_TOKEN)));
    std::string chat = wide_to_utf8(trim_w(get_edit_text(ED_TG_CHAT)));
    std::string mfrom = wide_to_utf8(trim_w(get_edit_text(ED_MAIL_FROM)));
    std::string mpass = wide_to_utf8(trim_w(get_edit_text(ED_MAIL_PASS)));
    std::string mto = wide_to_utf8(trim_w(get_edit_text(ED_MAIL_TO)));
    json patch = {
        {"first_run_done", true},
        {"sensitivity_tier", g_draft.tier},
        {"performance_profile", g_draft.profile},
        {"sound_enabled", g_draft.sound},
        {"save_face_crops", g_draft.face},
        {"draw_skeleton", g_draft.skeleton},
        {"focus_zoom_enabled", g_draft.focus_zoom},
        {"fall_detection_enabled", g_draft.fall_detect},
        {"heatmap_enabled", g_draft.heatmap},
        {"telegram_chat_id", chat},
        {"email_sender", mfrom},
        {"email_receiver", mto},
    };
    if (!mpass.empty()) patch["email_password"] = mpass;
    if (!tok.empty()) patch["telegram_bot_token"] = tok;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_config.sensitivity_tier = g_draft.tier;
        g_config.performance_profile = g_draft.profile;
        g_config.sound_enabled = g_draft.sound;
        g_config.save_face_crops = g_draft.face;
        g_config.draw_skeleton = g_draft.skeleton;
        g_config.focus_zoom_enabled = g_draft.focus_zoom;
        g_config.fall_detection_enabled = g_draft.fall_detect;
        g_config.heatmap_enabled = g_draft.heatmap;
        g_config.telegram_chat_id = chat;
        if (!tok.empty()) g_config.telegram_configured = !chat.empty();
        g_config.email_configured = (!mpass.empty() || g_config.email_configured) && !mfrom.empty() && !mto.empty();
        g_config.email_sender = mfrom;
        g_config.email_receiver = mto;
        g_stats.save_face_crops = g_draft.face;
        g_stats.focus_zoom_enabled = g_draft.focus_zoom;
        g_stats.fall_detection_enabled = g_draft.fall_detect;
        g_stats.heatmap_enabled = g_draft.heatmap;
        g_stats.performance_profile = utf8_to_wide(g_draft.profile);
    }
    if (g_edits[ED_TG_TOKEN]) SetWindowTextW(g_edits[ED_TG_TOKEN], L"");
    if (g_edits[ED_MAIL_PASS]) SetWindowTextW(g_edits[ED_MAIL_PASS], L"");
    std::string body = patch.dump();
    std::thread([body]() {
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/config", body, 4000);
        push_toast(r.ok ? L"Ayarlar kaydedildi ve motora uygulandı" : L"Ayarlar kaydedilemedi: motor bağlı değil", r.ok ? 1 : 2);
    }).detach();
}

static void send_test_email() {
    push_toast(L"Deneme e-postası gönderiliyor…");
    std::thread([]() {
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/config/test-email", "{}", 35000);
        std::wstring err = L"E-posta gönderilemedi: motor bağlı değil";
        bool ok = false;
        try {
            json j = json::parse(r.text());
            ok = j.value("ok", false);
            if (j.contains("error")) err = utf8_to_wide(j.value("error", ""));
        } catch (...) {
        }
        push_toast(ok ? std::wstring(L"Deneme e-postası gönderildi. Gelen kutunuzu kontrol edin.") : err, ok ? 1 : 2);
    }).detach();
}

static void toggle_heatmap_live(bool enable) {
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_config.heatmap_enabled = enable;
        g_stats.heatmap_enabled = enable;
    }
    g_draft.heatmap = enable;
    std::string body = json({{"heatmap_enabled", enable}}).dump();
    std::thread([body, enable]() {
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/config", body, 2500);
        if (r.ok) push_toast(enable ? L"Isı haritası açıldı" : L"Isı haritası kapatıldı", 1);
    }).detach();
}

static void reset_heatmap_live() {
    std::string cam = current_zone_camera();
    std::thread([cam]() {
        json body = {{"camera_name", cam}};
        auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/heatmap/reset", body.dump(), 2500);
        push_toast(r.ok ? L"Isı haritası sıfırlandı" : L"Isı haritası sıfırlanamadı", r.ok ? 1 : 2);
    }).detach();
}

static void go_page(int p) {
    if (p == g_page) return;
    if (g_page == P_ZONES) cancel_drawing();
    g_page = p;
    g_page_atomic.store(p);
    if (p == P_ZONES) g_zones_dirty.store(true);
    if (p == P_SYSTEM) g_tel_dirty.store(true);
    if (p == P_SETTINGS) g_draft.loaded = false;
    if (p == P_EVENTS) g_ev_scroll = 0.f;
    SetFocus(g_hwnd);
    InvalidateRect(g_hwnd, nullptr, FALSE);
}

// ------------------------------------------------------ Shared widgets ----
struct Snapshot {
    EngineStats st;
    AppConfig cfg;
    std::vector<AlertItem> alerts;
    std::string sel_cam;
    std::wstring launch_err;
    std::string banner_id;
    Telemetry tel;
    std::map<std::string, std::vector<std::vector<PointF>>> shelves, cashiers, excludes, extras[3];
};
static Color extra_zone_color(int z) { return z == 0 ? th::red : (z == 1 ? th::violet : th::muted); }

static void camera_chips(Graphics& g, const Snapshot& s, float right, float y, bool include_all, float min_x) {
    std::vector<std::pair<std::string, std::wstring>> chips;
    if (include_all) chips.push_back({"", L"Tümü"});
    for (const auto& n : s.st.camera_names) chips.push_back({n, utf8_to_wide(n)});
    float x = right;
    for (int i = (int)chips.size() - 1; i >= 0; --i) {
        float w = (std::min)(170.f, text_w(g, chips[i].second, F.smallB.get()) + 34.f);
        x -= w;
        if (x < min_x) break;
        RectF r(x, y, w, 28);
        bool active = (s.sel_cam == chips[i].first);
        bool online = true;
        for (const auto& cs : s.st.camera_statuses) if (cs.name == chips[i].first) online = cs.connected;
        fill_round(g, r, 14.f, active ? th::alpha(th::accent, 80) : (hovered(r) ? th::border2 : th::card2));
        stroke_round(g, r, 14.f, active ? th::accent : th::border);
        if (!chips[i].first.empty()) {
            SolidBrush d(online ? th::green : th::red);
            g.FillEllipse(&d, r.X + 11, r.Y + 11, 6.f, 6.f);
        }
        draw_text(g, chips[i].second, F.smallB.get(), active ? th::text : th::muted,
                  RectF(r.X + (chips[i].first.empty() ? 12 : 22), r.Y, r.Width - (chips[i].first.empty() ? 24 : 30), r.Height), chips[i].first.empty() ? 1 : 0, 1);
        std::string key = chips[i].first;
        add_hit(r, [key]() { set_selected_camera(key); });
        x -= 6;
    }
}

static void draw_zone_overlays(Graphics& g, const Snapshot& s, const std::string& cam) {
    if (g_live_fit.Width < 4) return;
    auto draw_set = [&](const std::map<std::string, std::vector<std::vector<PointF>>>& m, const Color& c, const wchar_t* tag) {
        auto it = m.find(cam);
        if (it == m.end()) return;
        for (const auto& poly : it->second) {
            if (poly.size() < 3) continue;
            std::vector<PointF> pts;
            for (const auto& p : poly) pts.push_back(PointF(g_live_fit.X + p.X * g_live_fit.Width, g_live_fit.Y + p.Y * g_live_fit.Height));
            SolidBrush fill(th::alpha(c, 40));
            Pen pen(c, 2.0f);
            g.FillPolygon(&fill, pts.data(), (INT)pts.size());
            g.DrawPolygon(&pen, pts.data(), (INT)pts.size());
            float tw = text_w(g, tag, F.tiny.get()) + 14;
            RectF lab(pts[0].X, pts[0].Y - 20, tw, 18);
            fill_round(g, lab, 5.f, c);
            draw_text(g, tag, F.tiny.get(), Color(255, 10, 10, 16), lab, 1, 1);
        }
    };
    draw_set(s.shelves, th::amber, L"RAF");
    draw_set(s.cashiers, th::green, L"KASA");
    draw_set(s.excludes, th::rose, L"MASKE (HARİÇ)");
    for (int z = 0; z < 3; ++z) draw_set(s.extras[z], extra_zone_color(z), kExtraZones[z].tag);
}

// Video surface used by the live, zone and video-analysis pages.
static void video_surface(Graphics& g, const Snapshot& s, const RectF& r, bool zones_overlay, bool hud = true) {
    fill_round(g, r, 12.f, Color(255, 3, 5, 10));
    g_live_fit = RectF(0, 0, 0, 0);
    bool alive = s.st.connected;
    if (g_frame_bmp && alive) {
        GraphicsPath clip;
        make_round_path(clip, r, 12.f);
        Region old;
        g.GetClip(&old);
        g.SetClip(&clip);
        draw_bitmap_fit(g, g_frame_bmp.get(), r, &g_live_fit);
        g.SetClip(&old);
        if (zones_overlay) draw_zone_overlays(g, s, s.sel_cam.empty() ? (s.st.camera_names.empty() ? s.cfg.camera_name : s.st.camera_names[0]) : s.sel_cam);
    } else {
        float cy = r.Y + r.Height / 2;
        draw_icon(g, IC_SHIELD, r.X + r.Width / 2, cy - 54, 44, th::alpha(th::accent, 160));
        std::wstring msg = !alive ? L"Yapay zekâ motoru bağlı değil" : L"Kameralar taranıyor, model hazırlanıyor…";
        draw_text(g, msg, F.h2.get(), th::text, RectF(r.X, cy - 18, r.Width, 26), 1, 1);
        std::wstring sub = !alive ? (s.launch_err.empty() ? s.st.health_error : s.launch_err) : s.st.health_error;
        if (sub.empty()) sub = alive ? L"İlk açılışta model yüklemesi birkaç saniye sürebilir." : L"127.0.0.1:8765 yerel motor yanıt vermiyor.";
        draw_text(g, sub, F.body.get(), th::muted, RectF(r.X + 30, cy + 12, r.Width - 60, 22), 1, 1);
        if (!alive) button(g, RectF(r.X + r.Width / 2 - 100, cy + 48, 200, 38), L"Motoru Yeniden Başlat", BK_PRIMARY, restart_engine_async);
    }
    if (hud && alive && g_frame_bmp) {
        bool pulse = (GetTickCount64() / 600) % 2 == 0;
        RectF tag(r.X + 14, r.Y + 14, 74, 24);
        fill_round(g, tag, 6.f, Color(200, 0, 0, 0));
        SolidBrush red(pulse ? th::red : th::alpha(th::red, 110));
        g.FillEllipse(&red, tag.X + 10, tag.Y + 8, 8.f, 8.f);
        draw_text(g, L"CANLI", F.tiny.get(), th::text, RectF(tag.X + 24, tag.Y, 46, 24), 0, 1);
        std::wstring cam = s.sel_cam.empty() ? (s.st.camera_count > 1 ? wfmt(L"Tüm kameralar (%d)", s.st.camera_count) : utf8_to_wide(s.st.camera_names.empty() ? s.cfg.camera_name : s.st.camera_names[0])) : utf8_to_wide(s.sel_cam);
        float cw = text_w(g, cam, F.smallB.get()) + 24;
        RectF ctag(tag.X + tag.Width + 8, tag.Y, cw, 24);
        fill_round(g, ctag, 6.f, Color(200, 0, 0, 0));
        draw_text(g, cam, F.smallB.get(), th::text, ctag, 1, 1);
        std::wstring hud_txt = wfmt(L"Önizleme %.1f fps   •   Analiz %.1f fps / %.0f ms   •   %s", s.st.fps, s.st.analyze_fps, s.st.latency_ms,
                                    g_mjpeg_active.load() ? L"MJPEG" : L"HTTP yedek");
        float hw = text_w(g, hud_txt, F.small.get()) + 24;
        RectF htag(r.X + r.Width - hw - 14, r.Y + r.Height - 38, hw, 24);
        fill_round(g, htag, 6.f, Color(190, 0, 0, 0));
        draw_text(g, hud_txt, F.small.get(), th::sky, htag, 1, 1);
        if (s.st.blur_warning) {
            float pw = 0;
            pill(g, r.X + 14, r.Y + r.Height - 38, L"Görüntü bulanık / lens kirli olabilir", th::amber, &pw);
        }
    }
    if (!s.banner_id.empty() && (GetTickCount64() / 500) % 2 == 0) stroke_round(g, r, 12.f, th::red, 3.f);
    else stroke_round(g, r, 12.f, th::border);
}

static void alert_row(Graphics& g, const AlertItem& a, const RectF& r, bool selected, std::function<void()> fn) {
    bool hov = hovered(r);
    fill_round(g, r, 11.f, selected ? th::alpha(th::accent, 52) : (hov ? th::card2 : th::alpha(th::card2, 120)));
    stroke_round(g, r, 11.f, selected ? th::accent : th::border);
    RectF thumb(r.X + 8, r.Y + 8, 56, r.Height - 16);
    fill_round(g, thumb, 8.f, th::field);
    if (Bitmap* b = alert_body_bitmap(a)) {
        GraphicsPath clip;
        make_round_path(clip, thumb, 8.f);
        Region old;
        g.GetClip(&old);
        g.SetClip(&clip);
        draw_bitmap_fit(g, b, thumb, nullptr, true);
        g.SetClip(&old);
    }
    Color sc = status_color(a.status);
    SolidBrush sb(sc);
    g.FillRectangle(&sb, r.X + 1, r.Y + 12, 3.f, r.Height - 24);
    float tx = thumb.X + thumb.Width + 12, tw = r.Width - (tx - r.X) - 12;
    draw_text(g, a.camera_name.empty() ? L"Kamera" : a.camera_name, F.bodyB.get(), th::text, RectF(tx, r.Y + 9, tw - 70, 18), 0, 1);
    draw_text(g, wfmt(L"%%%.0f", a.confidence), F.bodyB.get(), a.confidence >= 80 ? th::red : th::amber, RectF(r.X + r.Width - 74, r.Y + 9, 62, 18), 2, 1);
    draw_text(g, a.timestamp, F.small.get(), th::muted, RectF(tx, r.Y + 29, tw, 16), 0, 1);
    draw_text(g, status_label(a.status), F.smallB.get(), sc, RectF(tx, r.Y + 47, tw / 2, 16), 0, 1);
    draw_text(g, a.video_status == L"ready" ? L"▶ Video hazır" : (a.video_status == L"recording" ? L"● Kayıt" : L""), F.small.get(), th::dim,
              RectF(tx + tw / 2, r.Y + 47, tw / 2, 16), 2, 1);
    add_hit(r, std::move(fn));
}

// ================================================================ PAGES ====
static void page_live(Graphics& g, const Snapshot& s, const RectF& a) {
    int pending = 0, caught = 0;
    for (const auto& al : s.alerts) {
        if (al.status == L"pending") ++pending;
        else if (al.status == L"caught" || al.status == L"confirmed") ++caught;
    }
    int online = 0;
    for (const auto& c : s.st.camera_statuses) if (c.connected) ++online;
    struct Kpi { const wchar_t* label; std::wstring value; std::wstring sub; Color c; int icon; };
    Kpi k[4] = {
        {L"SAHNEDEKİ KİŞİ", wfmt(L"%d", s.st.person_count), s.st.shelf_ready ? L"Raf bölgesi tanımlı" : L"Beden mesafesi modu", th::violet, IC_EYE},
        {L"BEKLEYEN UYARI", wfmt(L"%d", pending), pending ? L"Çıkışta kontrol edin" : L"Sistem hazır", th::rose, IC_BELL},
        {L"DOĞRULANAN OLAY", wfmt(L"%d", caught), wfmt(L"Toplam kayıt: %d", (int)s.alerts.size()), th::green, IC_SHIELD},
        {L"KAMERA DURUMU", wfmt(L"%d / %d", online, (int)(std::max)((size_t)s.st.camera_count, s.st.camera_statuses.size())), wfmt(L"Analiz %.1f fps • %.0f ms", s.st.analyze_fps, s.st.latency_ms), th::sky, IC_CAMERA},
    };
    float gap = 16, kh = 96, kw = (a.Width - gap * 3) / 4;
    for (int i = 0; i < 4; ++i) {
        RectF r(a.X + i * (kw + gap), a.Y, kw, kh);
        draw_card(g, r);
        RectF ic(r.X + r.Width - 54, r.Y + 18, 38, 38);
        fill_round(g, ic, 10.f, th::alpha(k[i].c, 38));
        draw_icon(g, k[i].icon, ic.X + 19, ic.Y + 19, 18, k[i].c);
        draw_text(g, k[i].label, F.tiny.get(), th::muted, RectF(r.X + 18, r.Y + 14, r.Width - 80, 16), 0, 1);
        draw_text(g, k[i].value, F.kpi.get(), th::text, RectF(r.X + 16, r.Y + 30, r.Width - 80, 36), 0, 1);
        draw_text(g, k[i].sub, F.small.get(), k[i].c, RectF(r.X + 18, r.Y + 68, r.Width - 30, 18), 0, 1);
    }

    float top = a.Y + kh + gap;
    float sideW = (std::min)(360.f, a.Width * 0.30f);
    RectF vc(a.X, top, a.Width - sideW - gap, a.Y + a.Height - top);
    draw_card(g, vc);
    draw_text(g, L"Canlı Görüntü", F.title.get(), th::text, RectF(vc.X + 18, vc.Y + 12, 130, 28), 0, 1);
    bool hm_on = s.st.heatmap_enabled;
    button(g, RectF(vc.X + 150, vc.Y + 12, 118, 28), hm_on ? L"Isı Haritası ●" : L"Isı Haritası", BK_GHOST,
           [hm_on]() { toggle_heatmap_live(!hm_on); }, s.st.connected, hm_on);
    if (hm_on) {
        button(g, RectF(vc.X + 274, vc.Y + 12, 68, 28), L"Sıfırla", BK_SUBTLE, reset_heatmap_live, s.st.connected);
    }
    camera_chips(g, s, vc.X + vc.Width - 14, vc.Y + 12, s.st.camera_names.size() > 1, vc.X + (hm_on ? 350.f : 276.f));
    video_surface(g, s, RectF(vc.X + 14, vc.Y + 52, vc.Width - 28, vc.Height - 66), true);

    RectF sc(vc.X + vc.Width + gap, top, sideW, vc.Height);
    draw_card(g, sc);
    card_header(g, sc, L"Son Olaylar", L"Ürün bedene alındı uyarıları");
    button(g, RectF(sc.X + sc.Width - 96, sc.Y + 16, 80, 30), L"Tümü →", BK_GHOST, []() { go_page(P_EVENTS); });
    float y = sc.Y + 66;
    int shown = 0;
    for (const auto& al : s.alerts) {
        if (y + 72 > sc.Y + sc.Height - 60) break;
        std::string id = al.id;
        alert_row(g, al, RectF(sc.X + 12, y, sc.Width - 24, 68), false, [id]() { g_sel_alert_id = id; go_page(P_EVENTS); });
        y += 76;
        ++shown;
    }
    if (shown == 0) {
        draw_icon(g, IC_BELL, sc.X + sc.Width / 2, sc.Y + sc.Height / 2 - 30, 34, th::dim);
        draw_text(g, L"Henüz uyarı yok", F.bodyB.get(), th::muted, RectF(sc.X, sc.Y + sc.Height / 2, sc.Width, 22), 1, 1);
        draw_text(g, L"Şüpheli beden alımı olduğunda burada görünür.", F.small.get(), th::dim, RectF(sc.X + 20, sc.Y + sc.Height / 2 + 22, sc.Width - 40, 20), 1, 1);
    }
    button(g, RectF(sc.X + 12, sc.Y + sc.Height - 50, (sc.Width - 32) / 2, 38), L"Test Uyarısı", BK_SUBTLE, send_test_alert);
    button(g, RectF(sc.X + 20 + (sc.Width - 32) / 2, sc.Y + sc.Height - 50, (sc.Width - 32) / 2, 38), L"Kanıt Klasörü", BK_SUBTLE, []() { open_folder(alerts_dir_path()); });
}

static void page_events(Graphics& g, const Snapshot& s, const RectF& a) {
    float gap = 16, listW = (std::min)(420.f, a.Width * 0.38f);
    RectF lc(a.X, a.Y, listW, a.Height);
    draw_card(g, lc);
    int counts[4] = {(int)s.alerts.size(), 0, 0, 0};
    for (const auto& al : s.alerts) {
        if (al.status == L"pending") ++counts[1];
        else if (al.status == L"caught" || al.status == L"confirmed") ++counts[2];
        else if (al.status == L"false_alarm") ++counts[3];
    }
    const wchar_t* tabs[4] = {L"Tümü", L"Bekleyen", L"Doğrulanan", L"Yanlış"};
    float tw = (lc.Width - 24 - 18) / 4, tx = lc.X + 12;
    for (int i = 0; i < 4; ++i) {
        RectF r(tx + i * (tw + 6), lc.Y + 14, tw, 34);
        bool act = g_ev_filter == i;
        fill_round(g, r, 9.f, act ? th::alpha(th::accent, 80) : (hovered(r) ? th::border2 : th::card2));
        if (act) stroke_round(g, r, 9.f, th::accent);
        draw_text(g, wfmt(L"%s  %d", tabs[i], counts[i]), F.smallB.get(), act ? th::text : th::muted, r, 1, 1);
        add_hit(r, [i]() { g_ev_filter = i; g_ev_scroll = 0; });
    }
    std::vector<const AlertItem*> rows;
    for (const auto& al : s.alerts) {
        bool pend = al.status == L"pending", ok = al.status == L"caught" || al.status == L"confirmed", fa = al.status == L"false_alarm";
        if (g_ev_filter == 0 || (g_ev_filter == 1 && pend) || (g_ev_filter == 2 && ok) || (g_ev_filter == 3 && fa)) rows.push_back(&al);
    }
    g_ev_list_rect = RectF(lc.X + 10, lc.Y + 60, lc.Width - 20, lc.Height - 70);
    float rowH = 76, rowGap = 8;
    g_ev_list_content_h = rows.size() * (rowH + rowGap);
    float maxScroll = (std::max)(0.f, g_ev_list_content_h - g_ev_list_rect.Height);
    g_ev_scroll = (std::max)(0.f, (std::min)(g_ev_scroll, maxScroll));
    Region old;
    g.GetClip(&old);
    g.SetClip(g_ev_list_rect);
    const AlertItem* sel = nullptr;
    for (const auto* al : rows) if (al->id == g_sel_alert_id) sel = al;
    if (!sel && !rows.empty()) { sel = rows[0]; g_sel_alert_id = sel->id; }
    float y = g_ev_list_rect.Y - g_ev_scroll;
    for (const auto* al : rows) {
        RectF r(g_ev_list_rect.X + 2, y, g_ev_list_rect.Width - 10, rowH);
        if (r.Y + r.Height >= g_ev_list_rect.Y && r.Y <= g_ev_list_rect.Y + g_ev_list_rect.Height) {
            std::string id = al->id;
            RectF hitR = r;
            hitR.Intersect(g_ev_list_rect);
            alert_row(g, *al, r, sel == al, [id]() { g_sel_alert_id = id; });
            g_hits_build.back().r = hitR;
        }
        y += rowH + rowGap;
    }
    g.SetClip(&old);
    if (maxScroll > 0) {
        float th_h = g_ev_list_rect.Height * g_ev_list_rect.Height / g_ev_list_content_h;
        float th_y = g_ev_list_rect.Y + (g_ev_list_rect.Height - th_h) * (g_ev_scroll / maxScroll);
        fill_round(g, RectF(g_ev_list_rect.X + g_ev_list_rect.Width - 4, th_y, 4, th_h), 2.f, th::border2);
    }
    if (rows.empty()) {
        draw_text(g, L"Bu filtrede kayıt yok", F.bodyB.get(), th::muted, RectF(lc.X, lc.Y + lc.Height / 2 - 10, lc.Width, 22), 1, 1);
    }

    RectF dc(lc.X + lc.Width + gap, a.Y, a.Width - listW - gap, a.Height);
    draw_card(g, dc);
    if (!sel) {
        draw_icon(g, IC_SHIELD, dc.X + dc.Width / 2, dc.Y + dc.Height / 2 - 40, 48, th::alpha(th::accent, 140));
        draw_text(g, L"Kayıtlı olay bulunmuyor", F.h2.get(), th::text, RectF(dc.X, dc.Y + dc.Height / 2, dc.Width, 26), 1, 1);
        draw_text(g, L"Sistem yarı otomatik çalışır: kimseyi hırsız ilan etmez, yalnızca çıkışta kontrol uyarısı üretir.", F.body.get(), th::muted,
                  RectF(dc.X + 40, dc.Y + dc.Height / 2 + 30, dc.Width - 80, 40), 1, 0, true);
        return;
    }
    const AlertItem& al = *sel;
    Color sc = status_color(al.status);
    draw_text(g, L"Ürün bedene alındı. Çıkışta kontrol edin.", F.h2.get(), th::text, RectF(dc.X + 22, dc.Y + 16, dc.Width - 200, 26), 0, 1);
    draw_text(g, al.reason.empty() ? L"Beden / cep / çanta alım kuralı tetiklendi" : al.reason, F.small.get(), th::muted, RectF(dc.X + 22, dc.Y + 42, dc.Width - 200, 18), 0, 1);
    float pw = 0;
    std::wstring sl = status_label(al.status);
    float plw = text_w(g, sl, F.smallB.get()) + 30;
    pill(g, dc.X + dc.Width - plw - 22, dc.Y + 22, sl, sc, &pw);

    float bodyTop = dc.Y + 74, btnH = 42, bottom = dc.Y + dc.Height - 18 - btnH - 14;
    float infoW = (std::min)(300.f, dc.Width * 0.36f);
    RectF photo(dc.X + 18, bodyTop, dc.Width - infoW - 18 - 16 - 18, bottom - bodyTop);
    fill_round(g, photo, 12.f, th::field);
    if (Bitmap* b = alert_body_bitmap(al)) draw_bitmap_fit(g, b, RectF(photo.X + 6, photo.Y + 6, photo.Width - 12, photo.Height - 12));
    else draw_text(g, L"Gövde fotoğrafı yükleniyor…", F.body.get(), th::dim, photo, 1, 1);
    RectF ptag(photo.X + 10, photo.Y + 10, 150, 22);
    fill_round(g, ptag, 6.f, Color(190, 0, 0, 0));
    draw_text(g, L"GÖVDE FOTOĞRAFI", F.tiny.get(), th::sky, ptag, 1, 1);

    float ix = photo.X + photo.Width + 16;
    RectF face(ix, bodyTop, infoW, (std::min)(170.f, (bottom - bodyTop) * 0.38f));
    fill_round(g, face, 12.f, th::field);
    stroke_round(g, face, 12.f, th::border);
    Bitmap* fb = s.st.save_face_crops ? face_bitmap(al) : nullptr;
    if (fb) draw_bitmap_fit(g, fb, RectF(face.X + 6, face.Y + 6, face.Width - 12, face.Height - 12));
    else {
        draw_text(g, L"YÜZ YAKIN ÇEKİMİ", F.tiny.get(), th::amber, RectF(face.X, face.Y + face.Height / 2 - 26, face.Width, 16), 1, 1);
        draw_text(g, s.st.save_face_crops ? L"Bu olayda yüz bulunamadı" : L"KVKK varsayılanı gereği kapalı", F.small.get(), th::muted,
                  RectF(face.X + 10, face.Y + face.Height / 2 - 6, face.Width - 20, 18), 1, 1);
    }
    float iy = face.Y + face.Height + 16;
    auto kv = [&](const wchar_t* k, const std::wstring& v, const Color& c) {
        if (iy + 40 > bottom) return;
        draw_text(g, k, F.tiny.get(), th::dim, RectF(ix, iy, infoW, 14), 0, 1);
        draw_text(g, v, F.bodyB.get(), c, RectF(ix, iy + 15, infoW, 20), 0, 1);
        iy += 44;
    };
    kv(L"KAMERA", al.camera_name, th::text);
    kv(L"ZAMAN", al.timestamp, th::text);
    kv(L"GÜVEN SKORU", wfmt(L"%%%.1f", al.confidence), al.confidence >= 80 ? th::red : th::amber);
    kv(L"TAKİP KİMLİĞİ", wfmt(L"#%d", al.track_id), th::text);
    kv(L"KANIT VİDEOSU", video_label(al), al.video_status == L"ready" ? th::green : th::muted);
    if (iy + 46 <= bottom) {
        RectF conf(ix, iy, infoW, 8);
        bar(g, conf, al.confidence / 100.0, al.confidence >= 80 ? th::red : th::amber);
    }

    float by = dc.Y + dc.Height - 18 - btnH, bx = dc.X + 18, bw = (dc.Width - 36 - 3 * 10) / 4;
    std::string id = al.id;
    std::wstring vpath = al.video_path;
    bool vready = al.video_status == L"ready" && !vpath.empty();
    button(g, RectF(bx, by, bw, btnH), L"Videoyu Oynat", BK_PRIMARY, [vpath]() { ShellExecuteW(nullptr, L"open", vpath.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }, vready);
    button(g, RectF(bx + (bw + 10), by, bw, btnH), L"Doğrula (Yakalandı)", BK_SUCCESS, [id]() { set_alert_status(id, L"caught", "confirmed"); }, al.status != L"caught");
    button(g, RectF(bx + 2 * (bw + 10), by, bw, btnH), L"Yanlış Alarm", BK_GHOST, [id]() { set_alert_status(id, L"false_alarm", "false_alarm"); }, al.status != L"false_alarm");
    button(g, RectF(bx + 3 * (bw + 10), by, bw, btnH), L"Kanıt Klasörü", BK_SUBTLE, []() { open_folder(alerts_dir_path()); });
}

static void page_cameras(Graphics& g, const Snapshot& s, const RectF& a) {
    float gap = 16, formW = (std::min)(420.f, a.Width * 0.38f);
    RectF lc(a.X, a.Y, a.Width - formW - gap, a.Height);
    draw_card(g, lc);
    int online = 0;
    for (const auto& c : s.st.camera_statuses) if (c.connected) ++online;
    card_header(g, lc, L"Bağlı Kameralar", wfmt(L"%d kamera • %d çevrimiçi • tek ağ sırayla (round-robin) analiz", (int)s.st.camera_statuses.size(), online));
    button(g, RectF(lc.X + lc.Width - 168, lc.Y + 16, 150, 34), g_busy_discover.load() ? L"Taranıyor…" : L"Otomatik Tara", BK_GHOST, discover_cameras_async, !g_busy_discover.load());
    float y = lc.Y + 68;
    if (s.st.camera_statuses.empty()) {
        draw_icon(g, IC_CAMERA, lc.X + lc.Width / 2, lc.Y + lc.Height / 2 - 40, 44, th::dim);
        draw_text(g, s.st.connected ? L"Henüz kamera yok" : L"Motor bağlı değil", F.h2.get(), th::text, RectF(lc.X, lc.Y + lc.Height / 2, lc.Width, 26), 1, 1);
        draw_text(g, L"Sağdaki formdan RTSP / USB adresi ekleyin veya otomatik taramayı çalıştırın.", F.body.get(), th::muted, RectF(lc.X + 30, lc.Y + lc.Height / 2 + 28, lc.Width - 60, 22), 1, 1);
    }
    for (const auto& c : s.st.camera_statuses) {
        if (y + 92 > lc.Y + lc.Height - 10) break;
        RectF r(lc.X + 14, y, lc.Width - 28, 84);
        bool sel = s.sel_cam == c.name;
        fill_round(g, r, 12.f, sel ? th::alpha(th::accent, 40) : th::card2);
        stroke_round(g, r, 12.f, sel ? th::accent : th::border);
        RectF ic(r.X + 14, r.Y + 18, 48, 48);
        Color cc = c.connected ? th::green : th::red;
        fill_round(g, ic, 12.f, th::alpha(cc, 34));
        bool is_video = c.name.rfind(kVideoPrefix, 0) == 0;
        draw_icon(g, is_video ? IC_FILM : IC_CAMERA, ic.X + 24, ic.Y + 24, 22, cc);
        float tx = ic.X + 62;
        float btnArea = 3 * 96 + 2 * 8 + 14;
        draw_text(g, utf8_to_wide(c.name), F.title.get(), th::text, RectF(tx, r.Y + 14, r.Width - (tx - r.X) - btnArea, 20), 0, 1);
        std::wstring detail = c.connected ? L"Görüntü geliyor" : (c.error.empty() ? L"Görüntü gelmiyor" : utf8_to_wide(c.error));
        draw_text(g, detail, F.small.get(), c.connected ? th::muted : th::red, RectF(tx, r.Y + 36, r.Width - (tx - r.X) - btnArea, 16), 0, 1);
        float pw = 0;
        pill(g, tx, r.Y + 54, c.connected ? L"Bağlı" : L"Gelmiyor", cc, &pw);
        if (is_video) pill(g, tx + pw + 6, r.Y + 54, L"Video analizi", th::violet, nullptr, false);
        float bx = r.X + r.Width - 14 - 96;
        std::string name = c.name;
        button(g, RectF(bx, r.Y + 25, 96, 34), L"Kaldır", BK_GHOST, [name]() { remove_camera_async(name); });
        button(g, RectF(bx - 104, r.Y + 25, 96, 34), L"Tekrar Dene", BK_SUBTLE, [name]() {
            std::thread([name]() {
                json body = {{"camera_name", name}};
                ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/retry", body.dump());
                g_mjpeg_restart.store(true);
            }).detach();
            push_toast(L"Yeniden bağlanılıyor: " + utf8_to_wide(name));
        });
        button(g, RectF(bx - 208, r.Y + 25, 96, 34), L"İzle", BK_PRIMARY, [name]() { set_selected_camera(name); go_page(P_LIVE); });
        y += 94;
    }

    RectF fc(lc.X + lc.Width + gap, a.Y, formW, a.Height);
    draw_card(g, fc);
    card_header(g, fc, L"Yeni Kamera Ekle", L"Adres kaydedilmeden önce 3 sn canlı denenir");
    float fx = fc.X + 18, fw = fc.Width - 36;
    text_field(g, ED_CAM_ADDR, RectF(fx, fc.Y + 72, fw, 62), L"KAMERA ADRESİ");
    draw_text(g, L"Örnek: 0 (USB)  •  rtsp://kullanici:sifre@192.168.1.20:554/stream1", F.small.get(), th::dim, RectF(fx, fc.Y + 138, fw, 16), 0, 1);
    text_field(g, ED_CAM_NAME, RectF(fx, fc.Y + 166, fw, 62), L"KAMERA ADI (İSTEĞE BAĞLI)");
    button(g, RectF(fx, fc.Y + 246, fw, 42), L"Bağlan ve Ekle", BK_PRIMARY, []() {
        std::wstring addr = trim_w(get_edit_text(ED_CAM_ADDR));
        if (addr.empty()) { g_probe_state = 3; g_probe_msg = L"Lütfen bir adres girin (0, rtsp://… veya video yolu)."; return; }
        probe_camera_async(addr, trim_w(get_edit_text(ED_CAM_NAME)), false);
    }, g_probe_state != 1 && s.st.connected);
    if (!g_probe_msg.empty()) {
        Color mc = g_probe_state == 2 ? th::green : (g_probe_state == 3 ? th::red : th::sky);
        RectF mr(fx, fc.Y + 300, fw, 40);
        fill_round(g, mr, 9.f, th::alpha(mc, 30));
        draw_text(g, g_probe_msg, F.smallB.get(), mc, RectF(mr.X + 12, mr.Y, mr.Width - 24, mr.Height), 0, 1, true);
    }
    float iy = fc.Y + 360;
    if (iy + 140 < fc.Y + fc.Height) {
        fill_round(g, RectF(fx, iy, fw, 1), 0, th::border);
        draw_text(g, L"İPUÇLARI", F.tiny.get(), th::dim, RectF(fx, iy + 14, fw, 14), 0, 1);
        const wchar_t* tips[] = {
            L"• Kamera başına tek ağ çıkarımı yapılır; 4 kameraya kadar önerilir.",
            L"• RTSP şifreleri Windows DPAPI ile şifreli saklanır.",
            L"• Bağlantı koparsa izleyici (watchdog) otomatik yeniden bağlanır.",
            L"• Kayıtlı video dosyası için “Video Analizi” sayfasını kullanın.",
        };
        float ty = iy + 34;
        for (auto t : tips) {
            if (ty + 20 > fc.Y + fc.Height - 10) break;
            draw_text(g, t, F.small.get(), th::muted, RectF(fx, ty, fw, 34), 0, 0, true);
            ty += 36;
        }
    }
}

static void page_zones(Graphics& g, const Snapshot& s, const RectF& a) {
    float gap = 16, sideW = (std::min)(320.f, a.Width * 0.28f);
    RectF vc(a.X, a.Y, a.Width - sideW - gap, a.Height);
    draw_card(g, vc);
    std::string cam = s.sel_cam.empty() ? (s.st.camera_names.empty() ? s.cfg.camera_name : s.st.camera_names[0]) : s.sel_cam;
    draw_text(g, L"Bölge Düzenleyici — " + utf8_to_wide(cam), F.title.get(), th::text, RectF(vc.X + 18, vc.Y + 12, vc.Width * 0.5f, 28), 0, 1);
    camera_chips(g, s, vc.X + vc.Width - 14, vc.Y + 12, false, vc.X + vc.Width * 0.5f);
    RectF vr(vc.X + 14, vc.Y + 52, vc.Width - 28, vc.Height - 66);
    video_surface(g, s, vr, true, false);

    // In-progress drawing
    Color drawCol = (g_draw_mode >= 4) ? extra_zone_color(g_draw_mode - 4) : (g_draw_mode == 3) ? th::rose : (g_draw_mode == 2 ? th::green : th::amber);
    Pen pen(drawCol, 2.2f);
    SolidBrush dot(th::sky);
    if (g_dragging) {
        float x1 = (std::min)(g_drag_a.X, g_drag_b.X), y1 = (std::min)(g_drag_a.Y, g_drag_b.Y);
        float w = fabsf(g_drag_b.X - g_drag_a.X), h = fabsf(g_drag_b.Y - g_drag_a.Y);
        if (w > 4 || h > 4) {
            SolidBrush f(th::alpha(drawCol, 40));
            g.FillRectangle(&f, x1, y1, w, h);
            g.DrawRectangle(&pen, x1, y1, w, h);
        }
    }
    for (size_t i = 0; i < g_poly_pts.size(); ++i) {
        if (i + 1 < g_poly_pts.size()) g.DrawLine(&pen, g_poly_pts[i], g_poly_pts[i + 1]);
        g.FillEllipse(&dot, g_poly_pts[i].X - 4.5f, g_poly_pts[i].Y - 4.5f, 9.f, 9.f);
    }
    if (g_draw_mode && !g_poly_pts.empty() && g_live_fit.Contains(g_mouse)) {
        Pen ghostPen(th::alpha(th::sky, 160), 1.5f);
        ghostPen.SetDashStyle(DashStyleDash);
        g.DrawLine(&ghostPen, g_poly_pts.back(), g_mouse);
        if (g_poly_pts.size() >= 2) g.DrawLine(&ghostPen, g_mouse, g_poly_pts.front());
    }
    if (g_draw_mode) {
        std::wstring hint = g_draw_mode >= 4 ? kExtraZones[g_draw_mode - 4].hint : g_draw_mode == 1 ? L"RAF ÇİZİMİ: Sürükleyerek dikdörtgen çizin veya köşelere tıklayıp sağ tık / Enter ile bitirin. Esc: iptal"
                          : (g_draw_mode == 2 ? L"KASA ÇİZİMİ: Sürükleyerek dikdörtgen çizin veya köşelere tıklayıp sağ tık / Enter ile bitirin. Esc: iptal"
                                              : L"MASKELEME (HARİÇ TUT): Kasa arkası/personel/kör duvar alanını çizin. Sağ tık / Enter: kaydet, Esc: iptal");
        RectF hr(vr.X + 14, vr.Y + 14, vr.Width - 28, 32);
        fill_round(g, hr, 8.f, Color(215, 0, 0, 0));
        draw_text(g, hint, F.smallB.get(), drawCol, hr, 1, 1);
    }

    RectF sc(vc.X + vc.Width + gap, a.Y, sideW, a.Height);
    draw_card(g, sc);
    card_header(g, sc, L"Araçlar", L"Bölgeler kamera başına kaydedilir");
    float bx = sc.X + 16, bw = sc.Width - 32, y = sc.Y + 66;
    bool alive = s.st.connected && g_frame_bmp;
    button(g, RectF(bx, y, bw, 38), g_draw_mode == 1 ? L"Raf çiziliyor… (iptal)" : L"+  Raf Bölgesi Çiz", g_draw_mode == 1 ? BK_WARN : BK_SUBTLE,
           []() { int m = g_draw_mode; cancel_drawing(); if (m != 1) g_draw_mode = 1; }, alive);
    y += 44;
    button(g, RectF(bx, y, bw, 38), g_draw_mode == 2 ? L"Kasa çiziliyor… (iptal)" : L"+  Kasa Bölgesi Çiz", g_draw_mode == 2 ? BK_SUCCESS : BK_SUBTLE,
           []() { int m = g_draw_mode; cancel_drawing(); if (m != 2) g_draw_mode = 2; }, alive);
    y += 44;
    button(g, RectF(bx, y, bw, 38), g_draw_mode == 3 ? L"Maske çiziliyor… (iptal)" : L"+  Maskeleme (Hariç Tut)", g_draw_mode == 3 ? BK_DANGER : BK_SUBTLE,
           []() { int m = g_draw_mode; cancel_drawing(); if (m != 3) g_draw_mode = 3; }, alive);
    y += 44;
    float half = (bw - 6) / 2;
    for (int z = 0; z < 3; ++z) {
        RectF zr = z < 2 ? RectF(bx + z * (half + 6), y, half, 34) : RectF(bx, y + 40, bw, 34);
        bool on = g_draw_mode == 4 + z;
        button(g, zr, on ? std::wstring(L"İptal") : L"+ " + std::wstring(kExtraZones[z].name), on ? BK_WARN : BK_SUBTLE,
               [z]() { int m = g_draw_mode; cancel_drawing(); if (m != 4 + z) g_draw_mode = 4 + z; }, alive);
    }
    y += 80;
    if (g_draw_mode && g_poly_pts.size() >= 3) {
        button(g, RectF(bx, y, bw, 38), wfmt(L"Çokgeni Kaydet (%d nokta)", (int)g_poly_pts.size()), BK_PRIMARY, finish_polygon);
        y += 44;
    }
    y += 4;
    bool has_shelf = s.shelves.count(cam) && !s.shelves.at(cam).empty();
    bool has_cash = s.cashiers.count(cam) && !s.cashiers.at(cam).empty();
    bool has_excl = s.excludes.count(cam) && !s.excludes.at(cam).empty();
    float third = (bw - 12) / 3;
    button(g, RectF(bx, y, third, 34), L"Raf Sil", BK_GHOST, [cam]() {
        std::thread([cam]() {
            json body = {{"camera_name", cam}};
            ghost::http_post_json(L"127.0.0.1", 8765, L"/shelf/clear", body.dump());
            g_zones_dirty.store(true);
            push_toast(L"Raf bölgesi silindi", 1);
        }).detach();
    }, has_shelf);
    button(g, RectF(bx + third + 6, y, third, 34), L"Kasa Sil", BK_GHOST, [cam]() {
        std::thread([cam]() {
            json body = {{"camera_name", cam}, {"kind", "cashier"}, {"polygons", json::array()}};
            ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
            g_zones_dirty.store(true);
            push_toast(L"Kasa bölgesi silindi", 1);
        }).detach();
    }, has_cash);
    button(g, RectF(bx + 2 * (third + 6), y, third, 34), L"Maske Sil", BK_GHOST, [cam]() {
        std::thread([cam]() {
            json body = {{"camera_name", cam}, {"kind", "exclude"}, {"polygons", json::array()}};
            ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
            g_zones_dirty.store(true);
            push_toast(L"Maskeleme bölgesi silindi", 1);
        }).detach();
    }, has_excl);
    y += 40;
    static const wchar_t* del_lbl[3] = {L"Yasak Sil", L"Bekleme Sil", L"Gizlilik Sil"};
    for (int z = 0; z < 3; ++z) {
        bool has = s.extras[z].count(cam) && !s.extras[z].at(cam).empty();
        button(g, RectF(bx + z * (third + 6), y, third, 34), del_lbl[z], BK_GHOST, [cam, z]() {
            std::thread([cam, z]() {
                json body = {{"camera_name", cam}, {"kind", kExtraZones[z].kind}, {"polygons", json::array()}};
                auto r = ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
                g_zones_dirty.store(true);
                push_toast(std::wstring(kExtraZones[z].name) + (r.ok ? L" silindi" : L" silinemedi"), r.ok ? 1 : 2);
            }).detach();
        }, has);
    }
    y += 46;
    draw_text(g, L"DURUM", F.tiny.get(), th::dim, RectF(bx, y, bw, 14), 0, 1);
    y += 20;
    float pw = 0, pw2 = 0;
    pill(g, bx, y, has_shelf ? L"Raf var" : L"Raf yok", has_shelf ? th::amber : th::dim, &pw);
    pill(g, bx + pw + 6, y, has_cash ? L"Kasa var" : L"Kasa yok", has_cash ? th::green : th::dim, &pw2);
    pill(g, bx, y + 30, has_excl ? L"Maskeleme aktif (CPU tasarrufu)" : L"Maskeleme yok", has_excl ? th::rose : th::dim);
    y += 66;
    const wchar_t* info[] = {
        L"Raf ve dolapları çizin: oraya uzanan el en hızlı yakalanır. Çizilmeyen yerlere uzun uzanmalar da sayılır.",
        L"Kasa bölgesine bırakılan ürün için uyarı verilmez.",
        L"Maskeleme (ROI): Kasa arkası, personel odası ve kör duvarları hariç tutarak CPU gücünü korur.",
    };
    for (auto t : info) {
        if (y + 46 > sc.Y + sc.Height - 10) break;
        draw_text(g, t, F.small.get(), th::muted, RectF(bx, y, bw, 46), 0, 0, true);
        y += 50;
    }
}

static void page_video(Graphics& g, const Snapshot& s, const RectF& a) {
    float gap = 16, leftW = (std::min)(400.f, a.Width * 0.34f);
    RectF lc(a.X, a.Y, leftW, a.Height);
    draw_card(g, lc);
    card_header(g, lc, L"Kayıtlı Video Analizi", L"Canlı sistemle aynı yapay zekâ karar hattı");
    float fx = lc.X + 18, fw = lc.Width - 36, y = lc.Y + 70;
    auto step = [&](int n, const wchar_t* t) {
        RectF c(fx, y, 24, 24);
        fill_round(g, c, 12.f, th::alpha(th::accent, 70));
        draw_text(g, wfmt(L"%d", n), F.smallB.get(), th::text, c, 1, 1);
        draw_text(g, t, F.bodyB.get(), th::text, RectF(fx + 34, y, fw - 34, 24), 0, 1);
        y += 32;
    };
    step(1, L"Video dosyasını seçin");
    RectF pathBox(fx, y, fw, 40);
    fill_round(g, pathBox, 9.f, th::field);
    stroke_round(g, pathBox, 9.f, th::border2);
    draw_text(g, g_video_path.empty() ? L"Dosya seçilmedi" : std::wstring(PathFindFileNameW(g_video_path.c_str())), F.body.get(),
              g_video_path.empty() ? th::dim : th::text, RectF(pathBox.X + 12, pathBox.Y, pathBox.Width - 120, 40), 0, 1);
    button(g, RectF(pathBox.X + pathBox.Width - 104, pathBox.Y + 5, 98, 30), L"Gözat…", BK_SUBTLE, choose_video_file);
    y += 54;
    step(2, L"Analize bir ad verin");
    text_field(g, ED_VIDEO_NAME, RectF(fx, y - 22, fw, 62), L"");
    y += 52;
    step(3, L"Analizi başlatın");
    button(g, RectF(fx, y, fw, 44), g_video_state == 1 ? L"Başlatılıyor…" : L"▶  Analizi Başlat", BK_PRIMARY, []() {
        if (g_video_path.empty()) { g_video_state = 3; g_video_msg = L"Önce bir video dosyası seçin."; return; }
        std::wstring nm = trim_w(get_edit_text(ED_VIDEO_NAME));
        if (nm.empty()) nm = L"Analiz";
        probe_camera_async(g_video_path, utf8_to_wide(kVideoPrefix) + nm, true);
    }, g_video_state != 1 && s.st.connected);
    y += 54;
    if (!g_video_msg.empty()) {
        Color mc = g_video_state == 2 ? th::green : (g_video_state == 3 ? th::red : th::sky);
        RectF mr(fx, y, fw, 44);
        fill_round(g, mr, 9.f, th::alpha(mc, 30));
        draw_text(g, g_video_msg, F.smallB.get(), mc, RectF(mr.X + 12, mr.Y, mr.Width - 24, mr.Height), 0, 1, true);
        y += 56;
    }
    fill_round(g, RectF(fx, y, fw, 1), 0, th::border);
    y += 14;
    draw_text(g, L"AKTİF VİDEO ANALİZLERİ", F.tiny.get(), th::dim, RectF(fx, y, fw, 14), 0, 1);
    y += 22;
    int nvid = 0;
    for (const auto& c : s.st.camera_statuses) {
        if (c.name.rfind(kVideoPrefix, 0) != 0) continue;
        if (y + 52 > lc.Y + lc.Height - 10) break;
        ++nvid;
        RectF r(fx, y, fw, 48);
        bool sel = s.sel_cam == c.name;
        fill_round(g, r, 10.f, sel ? th::alpha(th::accent, 44) : th::card2);
        stroke_round(g, r, 10.f, sel ? th::accent : th::border);
        draw_icon(g, IC_FILM, r.X + 22, r.Y + 24, 18, c.connected ? th::green : th::red);
        draw_text(g, utf8_to_wide(c.name.substr(strlen(kVideoPrefix))), F.bodyB.get(), th::text, RectF(r.X + 42, r.Y, r.Width - 42 - 150, 48), 0, 1);
        std::string name = c.name;
        button(g, RectF(r.X + r.Width - 146, r.Y + 9, 66, 30), L"İzle", BK_SUBTLE, [name]() { set_selected_camera(name); }, !sel);
        button(g, RectF(r.X + r.Width - 74, r.Y + 9, 66, 30), L"Durdur", BK_GHOST, [name]() { remove_camera_async(name); });
        y += 56;
    }
    if (nvid == 0) draw_text(g, L"Şu an analiz edilen video yok.", F.small.get(), th::muted, RectF(fx, y, fw, 18), 0, 1);

    RectF rc(lc.X + leftW + gap, a.Y, a.Width - leftW - gap, a.Height);
    draw_card(g, rc);
    bool video_sel = s.sel_cam.rfind(kVideoPrefix, 0) == 0;
    draw_text(g, video_sel ? L"Analiz Önizlemesi — " + utf8_to_wide(s.sel_cam.substr(strlen(kVideoPrefix))) : std::wstring(L"Analiz Önizlemesi"),
              F.title.get(), th::text, RectF(rc.X + 18, rc.Y + 12, rc.Width - 36, 28), 0, 1);
    float resH = 150;
    RectF vr(rc.X + 14, rc.Y + 52, rc.Width - 28, rc.Height - 66 - resH - 12);
    if (video_sel) {
        video_surface(g, s, vr, false);
    } else {
        fill_round(g, vr, 12.f, Color(255, 3, 5, 10));
        stroke_round(g, vr, 12.f, th::border);
        draw_icon(g, IC_FILM, vr.X + vr.Width / 2, vr.Y + vr.Height / 2 - 40, 50, th::alpha(th::accent, 170));
        draw_text(g, L"YOLOv8-Pose iskelet takibi + davranış analizi", F.h2.get(), th::text, RectF(vr.X, vr.Y + vr.Height / 2, vr.Width, 26), 1, 1);
        draw_text(g, L"Seçtiğiniz video, canlı kameralarla aynı modeller, takip ve beden alım kuralları ile işlenir; tespitler kanıt kaydıyla birlikte Olaylar sayfasına düşer.",
                  F.body.get(), th::muted, RectF(vr.X + 50, vr.Y + vr.Height / 2 + 30, vr.Width - 100, 44), 1, 0, true);
    }
    RectF res(rc.X + 14, vr.Y + vr.Height + 12, rc.Width - 28, resH);
    fill_round(g, res, 12.f, th::card2);
    std::vector<const AlertItem*> va;
    for (const auto& al : s.alerts) {
        if (video_sel ? (wide_to_utf8(al.camera_name) == s.sel_cam) : (wide_to_utf8(al.camera_name).rfind(kVideoPrefix, 0) == 0)) va.push_back(&al);
    }
    draw_text(g, L"VİDEODAN ÇIKAN TESPİTLER", F.tiny.get(), th::dim, RectF(res.X + 16, res.Y + 10, 300, 16), 0, 1);
    draw_text(g, wfmt(L"%d olay", (int)va.size()), F.bodyB.get(), va.empty() ? th::muted : th::rose, RectF(res.X + res.Width - 216, res.Y + 8, 200, 20), 2, 1);
    float x = res.X + 12;
    for (const auto* al : va) {
        float w = 250;
        if (x + w > res.X + res.Width - 12) break;
        std::string id = al->id;
        alert_row(g, *al, RectF(x, res.Y + 36, w, 72), false, [id]() { g_sel_alert_id = id; go_page(P_EVENTS); });
        x += w + 10;
    }
    if (va.empty()) draw_text(g, L"Henüz tespit yok. Analiz sürerken yeni olaylar burada listelenir.", F.small.get(), th::muted, RectF(res.X + 16, res.Y + 36, res.Width - 32, 72), 1, 1);
}

static void page_settings(Graphics& g, const Snapshot& s, const RectF& a) {
    if (!g_draft.loaded) {
        g_draft.loaded = true;
        g_draft.tier = s.cfg.sensitivity_tier;
        g_draft.profile = s.cfg.performance_profile;
        g_draft.sound = s.cfg.sound_enabled;
        g_draft.face = s.cfg.save_face_crops;
        g_draft.skeleton = s.cfg.draw_skeleton;
        g_draft.focus_zoom = s.cfg.focus_zoom_enabled;
        g_draft.fall_detect = s.cfg.fall_detection_enabled;
        g_draft.heatmap = s.cfg.heatmap_enabled;
        if (g_edits[ED_TG_CHAT]) SetWindowTextW(g_edits[ED_TG_CHAT], utf8_to_wide(s.cfg.telegram_chat_id).c_str());
        if (g_edits[ED_MAIL_FROM]) SetWindowTextW(g_edits[ED_MAIL_FROM], utf8_to_wide(s.cfg.email_sender).c_str());
        if (g_edits[ED_MAIL_TO]) SetWindowTextW(g_edits[ED_MAIL_TO], utf8_to_wide(s.cfg.email_receiver).c_str());
    }
    float gap = 14, colW = (a.Width - gap) / 2, barH = 60;
    float contentH = a.Height - barH - gap;
    // Left column: 1) Sensitivity + Old-PC Performance Profile
    RectF c1(a.X, a.Y, colW, 250);
    draw_card(g, c1);
    card_header(g, c1, L"Hassasiyet ve Performans Profili", L"Eski bilgisayarlar için Eco profili seçilebilir");
    const char* tiers[3] = {"low", "medium", "high"};
    const wchar_t* tl[3] = {L"Düşük", L"Orta", L"Yüksek"};
    draw_text(g, L"TESPİT HASSASİYETİ", F.tiny.get(), th::dim, RectF(c1.X + 18, c1.Y + 60, c1.Width - 36, 14), 0, 1);
    RectF seg(c1.X + 18, c1.Y + 78, c1.Width - 36, 38);
    fill_round(g, seg, 10.f, th::field);
    float sw = (seg.Width - 8) / 3;
    int cur = 1;
    for (int i = 0; i < 3; ++i) if (g_draft.tier == tiers[i]) cur = i;
    for (int i = 0; i < 3; ++i) {
        RectF r(seg.X + 4 + i * sw, seg.Y + 4, sw, seg.Height - 8);
        if (i == cur) fill_round(g, r, 8.f, th::accent);
        else if (hovered(r)) fill_round(g, r, 8.f, th::card2);
        draw_text(g, tl[i], F.bodyB.get(), i == cur ? th::text : th::muted, r, 1, 1);
        std::string t = tiers[i];
        add_hit(r, [t]() { g_draft.tier = t; });
    }
    const char* profs[3] = {"eco", "balanced", "pro"};
    const wchar_t* pl[3] = {L"Eski PC (Eco)", L"Standart", L"Yüksek (Pro)"};
    const wchar_t* pd[3] = {L"256px • 3 karede 1 • En düşük CPU yükü (eski PC uyumlu)",
                            L"320px • 2 karede 1 • OpenVINO + ST-GCN dengeli mod",
                            L"416px • Her kare • 4 katman tam analiz (güçlü PC)"};
    draw_text(g, L"DONANIM / ESKİ PC PROFİLİ", F.tiny.get(), th::dim, RectF(c1.X + 18, c1.Y + 132, c1.Width - 36, 14), 0, 1);
    RectF pseg(c1.X + 18, c1.Y + 150, c1.Width - 36, 38);
    fill_round(g, pseg, 10.f, th::field);
    int pcur = 1;
    for (int i = 0; i < 3; ++i) if (g_draft.profile == profs[i]) pcur = i;
    for (int i = 0; i < 3; ++i) {
        RectF r(pseg.X + 4 + i * sw, pseg.Y + 4, sw, pseg.Height - 8);
        if (i == pcur) fill_round(g, r, 8.f, th::accent);
        else if (hovered(r)) fill_round(g, r, 8.f, th::card2);
        draw_text(g, pl[i], F.bodyB.get(), i == pcur ? th::text : th::muted, r, 1, 1);
        std::string p = profs[i];
        add_hit(r, [p]() { g_draft.profile = p; });
    }
    draw_text(g, pd[pcur], F.small.get(), th::sky, RectF(c1.X + 18, c1.Y + 196, c1.Width - 36, 18), 0, 1);
    draw_text(g, L"Uyarı başına bekleme: 20 sn • Kasa bırakma ve geri koyma sessiz geçilir.", F.small.get(), th::dim, RectF(c1.X + 18, c1.Y + 218, c1.Width - 36, 18), 0, 1);

    // 2) Smart Oxania Features & Display
    RectF c2(a.X, c1.Y + c1.Height + gap, colW, (std::max)(220.f, a.Y + contentH - (c1.Y + c1.Height + gap)));
    draw_card(g, c2);
    card_header(g, c2, L"Akıllı Özellikler, Görüntü ve KVKK");
    float ty = c2.Y + 42;
    auto add_tog = [&](const wchar_t* l, const wchar_t* sub, bool val, std::function<void()> fn) {
        if (ty + 46 > c2.Y + c2.Height - 6) return;
        toggle(g, c2.X + 8, ty, c2.Width - 16, l, sub, val, std::move(fn));
        ty += 48;
    };
    add_tog(L"Yeşil odak dairesi ve yakınlaştırma", L"Uyarı anında el/çanta bölgesini otomatik kırpıp büyütür", g_draft.focus_zoom, []() { g_draft.focus_zoom = !g_draft.focus_zoom; });
    add_tog(L"Düşme / bayılma tespiti", L"Ani yatay duruş + baş düşüşü + hareketsizlik kuralı", g_draft.fall_detect, []() { g_draft.fall_detect = !g_draft.fall_detect; });
    add_tog(L"Mağaza yoğunluk ısı haritası", L"Ayak izi yoğunluğunu canlı görüntü üzerinde gösterir", g_draft.heatmap, []() { g_draft.heatmap = !g_draft.heatmap; });
    add_tog(L"İskelet (pose) çizimi", L"KVKK uyumlu 17 eklem noktası gösterimi", g_draft.skeleton, []() { g_draft.skeleton = !g_draft.skeleton; });
    add_tog(L"Sesli uyarı", L"Yeni olayda alarm sesi çalınır", g_draft.sound, []() { g_draft.sound = !g_draft.sound; });
    add_tog(L"Yüz yakın çekimi (KVKK)", L"Varsayılan KAPALI — açmak işletmecinin sorumluluğundadır", g_draft.face, []() { g_draft.face = !g_draft.face; });

    // Right column
    RectF r1(a.X + colW + gap, a.Y, colW, 178);
    draw_card(g, r1);
    card_header(g, r1, L"Telegram Bildirimi", s.cfg.telegram_configured ? L"Yapılandırıldı — değiştirmek için yeni token girin" : L"İsteğe bağlı: olay anında telefona gövde fotoğrafı gönderir");
    float fw = (r1.Width - 36 - 12);
    text_field(g, ED_TG_TOKEN, RectF(r1.X + 18, r1.Y + 68, fw * 0.6f, 62), s.cfg.telegram_configured ? L"BOT TOKEN (KAYITLI)" : L"BOT TOKEN");
    text_field(g, ED_TG_CHAT, RectF(r1.X + 18 + fw * 0.6f + 12, r1.Y + 68, fw * 0.4f, 62), L"SOHBET ID");
    float pw = 0;
    pill(g, r1.X + 18, r1.Y + 148, s.cfg.telegram_configured ? L"Telegram aktif" : L"Telegram kapalı", s.cfg.telegram_configured ? th::green : th::dim, &pw);
    draw_text(g, L"Token şifreli saklanır.", F.small.get(), th::dim, RectF(r1.X + 18 + pw + 12, r1.Y + 148, r1.Width - 48 - pw, 24), 0, 1);

    RectF rm(r1.X, r1.Y + r1.Height + gap, colW, 178);
    draw_card(g, rm);
    card_header(g, rm, L"E-posta Bildirimi", L"Gmail ve benzeri hesaplarda normal şifre değil, uygulama şifresi gerekir");
    float mw = (rm.Width - 36 - 24) / 3;
    text_field(g, ED_MAIL_FROM, RectF(rm.X + 18, rm.Y + 68, mw, 62), L"GÖNDEREN ADRES");
    text_field(g, ED_MAIL_PASS, RectF(rm.X + 18 + mw + 12, rm.Y + 68, mw, 62), s.cfg.email_configured ? L"ŞİFRE (KAYITLI)" : L"UYGULAMA ŞİFRESİ");
    text_field(g, ED_MAIL_TO, RectF(rm.X + 18 + 2 * (mw + 12), rm.Y + 68, mw, 62), L"ALICI ADRES");
    pill(g, rm.X + 18, rm.Y + 146, s.cfg.email_configured ? L"E-posta aktif" : L"E-posta kapalı", s.cfg.email_configured ? th::green : th::dim, &pw);
    button(g, RectF(rm.X + rm.Width - 168, rm.Y + 140, 150, 30), L"Deneme Gönder", BK_SUBTLE, send_test_email, s.cfg.email_configured && s.st.connected);

    RectF r2(r1.X, rm.Y + rm.Height + gap, colW, a.Y + contentH - (rm.Y + rm.Height + gap));
    draw_card(g, r2);
    card_header(g, r2, wfmt(L"Hakkında — Ghost Detection Pro %s", kAppVersionW), L"4 Katmanlı Yerel AI • Buluta görüntü gitmez");
    std::vector<std::pair<std::wstring, std::wstring>> perf = {
        {L"Katman A • Nesne", L"YOLOv8 OpenVINO (kişi, çanta, telefon, ürün)"},
        {L"Katman B • Takip", L"ByteTrack / BoT-SORT çoklu kimlik (MOT)"},
        {L"Katman C • Poz", L"YOLOv8-Pose 17 eklem (KVKK yüzsüz analiz)"},
        {L"Katman D • Zamansal", L"R(2+1)D-18 INT8 + Multimodal Ensemble"},
    };
    float y = r2.Y + 62;
    for (auto& p : perf) {
        if (y + 22 > r2.Y + r2.Height - 54) break;
        draw_text(g, p.first, F.smallB.get(), th::text, RectF(r2.X + 18, y, 165, 20), 0, 1);
        draw_text(g, p.second, F.small.get(), th::muted, RectF(r2.X + 186, y, r2.Width - 204, 20), 0, 1);
        y += 23;
    }
    if (y + 38 < r2.Y + r2.Height)
        draw_text(g, L"Yarı otomatik: kimseyi hırsız ilan etmez; karar ve çıkış kontrolü güvenlik personeline aittir. Geliştirici hiçbir hukuki sorumluluk kabul etmez.",
                  F.small.get(), th::amber, RectF(r2.X + 18, y + 8, r2.Width - 36, r2.Y + r2.Height - y - 12), 0, 0, true);

    // Save bar
    RectF sb(a.X, a.Y + a.Height - barH, a.Width, barH);
    draw_card(g, sb);
    bool dirty = g_draft.tier != s.cfg.sensitivity_tier || g_draft.profile != s.cfg.performance_profile ||
                 g_draft.sound != s.cfg.sound_enabled || g_draft.face != s.cfg.save_face_crops ||
                 g_draft.skeleton != s.cfg.draw_skeleton || g_draft.focus_zoom != s.cfg.focus_zoom_enabled ||
                 g_draft.fall_detect != s.cfg.fall_detection_enabled || g_draft.heatmap != s.cfg.heatmap_enabled ||
                 GetWindowTextLengthW(g_edits[ED_TG_TOKEN]) > 0 ||
                 wide_to_utf8(trim_w(get_edit_text(ED_TG_CHAT))) != s.cfg.telegram_chat_id ||
                 GetWindowTextLengthW(g_edits[ED_MAIL_PASS]) > 0 ||
                 wide_to_utf8(trim_w(get_edit_text(ED_MAIL_FROM))) != s.cfg.email_sender ||
                 wide_to_utf8(trim_w(get_edit_text(ED_MAIL_TO))) != s.cfg.email_receiver;
    draw_text(g, dirty ? L"Kaydedilmemiş değişiklikler var" : L"Tüm ayarlar güncel", F.bodyB.get(), dirty ? th::amber : th::muted, RectF(sb.X + 22, sb.Y, 400, barH), 0, 1);
    button(g, RectF(sb.X + sb.Width - 200, sb.Y + 10, 182, 40), L"Kaydet ve Uygula", BK_PRIMARY, save_settings, dirty && s.st.connected);
    button(g, RectF(sb.X + sb.Width - 340, sb.Y + 10, 130, 40), L"Geri Al", BK_GHOST, []() { g_draft.loaded = false; if (g_edits[ED_TG_TOKEN]) SetWindowTextW(g_edits[ED_TG_TOKEN], L""); if (g_edits[ED_MAIL_PASS]) SetWindowTextW(g_edits[ED_MAIL_PASS], L""); }, dirty);
}

static void page_system(Graphics& g, const Snapshot& s, const RectF& a) {
    float gap = 16, kh = 96, kw = (a.Width - gap * 3) / 4;
    struct K { const wchar_t* l; std::wstring v; std::wstring sub; Color c; };
    K k[4] = {
        {L"ÖNİZLEME", wfmt(L"%.1f fps", s.st.fps), L"Arayüz akışı (≤10 JPEG/sn)", th::sky},
        {L"ANALİZ", wfmt(L"%.1f fps", s.st.analyze_fps), L"Tek ağ çıkarım hızı", th::violet},
        {L"GECİKME", wfmt(L"%.0f ms", s.st.latency_ms), L"Kare başına çıkarım", s.st.latency_ms > 150 ? th::amber : th::green},
        {L"ATLANAN KARE", wfmt(L"%d", s.st.dropped_frames), wfmt(L"Yeniden bağlanma: %d", s.st.watchdog_reconnects), th::rose},
    };
    for (int i = 0; i < 4; ++i) {
        RectF r(a.X + i * (kw + gap), a.Y, kw, kh);
        draw_card(g, r);
        draw_text(g, k[i].l, F.tiny.get(), th::muted, RectF(r.X + 18, r.Y + 14, r.Width - 30, 16), 0, 1);
        draw_text(g, k[i].v, F.kpi.get(), th::text, RectF(r.X + 16, r.Y + 30, r.Width - 30, 36), 0, 1);
        draw_text(g, k[i].sub, F.small.get(), k[i].c, RectF(r.X + 18, r.Y + 68, r.Width - 30, 18), 0, 1);
    }
    float top = a.Y + kh + gap, h2 = a.Height - kh - gap - 80 - gap;
    float cw = (a.Width - gap * 2) / 3;
    RectF c1(a.X, top, cw, h2);
    draw_card(g, c1);
    card_header(g, c1, L"Aşama Süreleri", L"Kare başına milisaniye");
    struct St { const char* key; const wchar_t* label; Color c; };
    St stages[4] = {{"oku", L"Kare okuma", th::sky}, {"tek_ag", L"Tek ağ (YOLO-Pose)", th::violet}, {"aday_ag", L"Aday el kontrolü", th::amber}, {"jpeg", L"JPEG kodlama", th::green}};
    double mx = 1.0;
    for (auto& st : stages) { auto it = s.st.stage_ms.find(st.key); if (it != s.st.stage_ms.end()) mx = (std::max)(mx, it->second); }
    float y = c1.Y + 70;
    for (auto& st : stages) {
        auto it = s.st.stage_ms.find(st.key);
        double v = it != s.st.stage_ms.end() ? it->second : 0.0;
        draw_text(g, st.label, F.smallB.get(), th::text, RectF(c1.X + 18, y, c1.Width - 120, 18), 0, 1);
        draw_text(g, wfmt(L"%.1f ms", v), F.smallB.get(), st.c, RectF(c1.X + c1.Width - 118, y, 100, 18), 2, 1);
        bar(g, RectF(c1.X + 18, y + 24, c1.Width - 36, 8), v / mx, st.c);
        y += 50;
    }

    RectF c2(c1.X + cw + gap, top, cw, h2);
    draw_card(g, c2);
    card_header(g, c2, L"Donanım", s.tel.valid ? (L"Yük seviyesi: " + s.tel.load_level) : std::wstring(L"Telemetri bekleniyor…"));
    y = c2.Y + 70;
    auto hwbar = [&](const wchar_t* l, double pct, const Color& c) {
        draw_text(g, l, F.smallB.get(), th::text, RectF(c2.X + 18, y, c2.Width - 120, 18), 0, 1);
        draw_text(g, wfmt(L"%%%.0f", pct), F.smallB.get(), c, RectF(c2.X + c2.Width - 118, y, 100, 18), 2, 1);
        bar(g, RectF(c2.X + 18, y + 24, c2.Width - 36, 8), pct / 100.0, pct > 85 ? th::red : c);
        y += 50;
    };
    hwbar(L"İşlemci (CPU)", s.tel.cpu_pct, th::sky);
    hwbar(L"Bellek (RAM)", s.tel.ram_pct, th::violet);
    draw_text(g, wfmt(L"Kanıt kaydı: %d aktif • %d kuyrukta", s.tel.clip_active ? s.tel.clip_active : s.st.recording_clips, s.tel.clip_pending ? s.tel.clip_pending : s.st.clip_queue_pending),
              F.small.get(), th::muted, RectF(c2.X + 18, y, c2.Width - 36, 18), 0, 1);
    y += 24;
    if (s.tel.gpu_temp_c >= 0) draw_text(g, wfmt(L"GPU sıcaklığı: %.0f °C", s.tel.gpu_temp_c), F.small.get(), th::muted, RectF(c2.X + 18, y, c2.Width - 36, 18), 0, 1);

    RectF c3(c2.X + cw + gap, top, cw, h2);
    draw_card(g, c3);
    card_header(g, c3, L"Motor Bilgisi");
    y = c3.Y + 54;
    auto kv = [&](const wchar_t* key, const std::wstring& v, const Color& c) {
        if (y + 26 > c3.Y + c3.Height - 8) return;
        draw_text(g, key, F.small.get(), th::muted, RectF(c3.X + 18, y, 130, 22), 0, 1);
        draw_text(g, v, F.smallB.get(), c, RectF(c3.X + 150, y, c3.Width - 168, 22), 2, 1);
        y += 28;
    };
    kv(L"Durum", s.st.connected ? (s.st.model_loaded ? L"Aktif" : L"Model hazırlanıyor") : L"Kapalı", s.st.connected ? (s.st.model_loaded ? th::green : th::amber) : th::red);
    kv(L"Profil", s.st.performance_profile == L"eco" ? L"Eski PC (Eco)" : (s.st.performance_profile == L"pro" ? L"Yüksek (Pro)" : L"Standart"), th::sky);
    kv(L"Model", s.st.model_name, th::text);
    kv(L"Takipçi (MOT)", s.st.tracker, th::text);
    kv(L"R(2+1)D-18 INT8", s.st.temporal_loaded ? L"Aktif (aday doğrulama)" : L"Eco / Kapalı", s.st.temporal_loaded ? th::green : th::muted);
    kv(L"Multimodal Ensemble", s.st.multimodal_loaded ? L"Aktif (kalibreli)" : L"Eco / Kapalı", s.st.multimodal_loaded ? th::green : th::muted);
    kv(L"C++ AVX2 çekirdek", s.tel.native_dll ? L"Yüklü" : L"Python yolu", s.tel.native_dll ? th::green : th::muted);
    kv(L"Sürüm", std::wstring(kAppVersionW), th::text);

    RectF ab(a.X, a.Y + a.Height - 80, a.Width, 80);
    draw_card(g, ab);
    draw_text(g, L"Bakım", F.title.get(), th::text, RectF(ab.X + 20, ab.Y, 120, ab.Height), 0, 1);
    float bw = (std::min)(200.f, (ab.Width - 140 - 4 * 12 - 20) / 4), bx = ab.X + ab.Width - 20 - 4 * bw - 3 * 12;
    button(g, RectF(bx, ab.Y + 20, bw, 40), L"Motoru Yeniden Başlat", BK_WARN, restart_engine_async);
    button(g, RectF(bx + (bw + 12), ab.Y + 20, bw, 40), L"Test Uyarısı Gönder", BK_SUBTLE, send_test_alert);
    button(g, RectF(bx + 2 * (bw + 12), ab.Y + 20, bw, 40), L"Günlükleri Aç", BK_SUBTLE, []() { open_folder(get_program_data_root() + L"\\logs"); });
    button(g, RectF(bx + 3 * (bw + 12), ab.Y + 20, bw, 40), L"Kanıt Klasörü", BK_SUBTLE, []() { open_folder(alerts_dir_path()); });
}

// ============================================================ FRAME ====
struct NavDef { int page; const wchar_t* label; int icon; const wchar_t* title; const wchar_t* sub; };
static const NavDef kNav[P_COUNT] = {
    {P_LIVE, L"Canlı İzleme", IC_EYE, L"Canlı İzleme", L"Kameralar, kişi takibi ve anlık uyarılar"},
    {P_EVENTS, L"Olaylar & Kanıtlar", IC_BELL, L"Olaylar & Kanıtlar", L"Fotoğraf, 30 sn kanıt videosu ve geri bildirim"},
    {P_CAMERAS, L"Kameralar", IC_CAMERA, L"Kameralar", L"USB / RTSP kamera ekleme, tarama ve durum"},
    {P_ZONES, L"Raf & Kasa Bölgeleri", IC_ZONE, L"Raf & Kasa Bölgeleri", L"Görüntü üzerinde çokgen bölge çizimi"},
    {P_VIDEO, L"Video Analizi", IC_FILM, L"Video Analizi", L"Kayıtlı video dosyasını aynı modelle analiz edin"},
    {P_SETTINGS, L"Ayarlar", IC_GEAR, L"Ayarlar", L"Hassasiyet, bildirim ve gizlilik"},
    {P_SYSTEM, L"Sistem Sağlığı", IC_PULSE, L"Sistem Sağlığı", L"Performans, donanım ve bakım"},
};

static void render_rail(Graphics& g, const Snapshot& s, float H) {
    const float RW = 264;
    SolidBrush rb(th::rail);
    g.FillRectangle(&rb, 0.f, 0.f, RW, H);
    Pen bp(th::border, 1.f);
    g.DrawLine(&bp, RW, 0.f, RW, H);
    // Brand
    RectF logo(18, 18, 42, 42);
    LinearGradientBrush lg(logo, th::rose, th::accent, LinearGradientModeForwardDiagonal);
    GraphicsPath lp;
    make_round_path(lp, logo, 12.f);
    g.FillPath(&lg, &lp);
    draw_icon(g, IC_SHIELD, logo.X + 21, logo.Y + 21, 20, Color(255, 255, 255, 255));
    draw_text(g, L"GHOST DETECTION", F.brand.get(), th::text, RectF(68, 20, RW - 74, 20), 0, 1);
    draw_text(g, wfmt(L"Pro %s • Mağaza Güvenliği", kAppVersionW), F.small.get(), th::muted, RectF(68, 40, RW - 74, 18), 0, 1);

    int pending = 0;
    for (const auto& al : s.alerts) if (al.status == L"pending") ++pending;
    draw_text(g, L"MENÜ", F.tiny.get(), th::dim, RectF(24, 84, 100, 14), 0, 1);
    float y = 104;
    for (int i = 0; i < P_COUNT; ++i) {
        RectF r(12, y, RW - 24, 44);
        bool act = g_page == kNav[i].page;
        if (act) {
            fill_round(g, r, 10.f, th::alpha(th::accent, 52));
            SolidBrush ab(th::accent);
            g.FillRectangle(&ab, 12.f, y + 10, 3.f, 24.f);
        } else if (hovered(r)) {
            fill_round(g, r, 10.f, th::card2);
        }
        draw_icon(g, kNav[i].icon, r.X + 24, r.Y + 22, 18, act ? th::accentHi : th::muted);
        bool has_badge = (kNav[i].page == P_EVENTS && pending > 0);
        draw_text(g, kNav[i].label, act ? F.bodyB.get() : F.body.get(), act ? th::text : th::muted, RectF(r.X + 46, r.Y, r.Width - (has_badge ? 86.f : 56.f), r.Height), 0, 1);
        if (has_badge) {
            std::wstring n = wfmt(L"%d", pending);
            float bw = (std::max)(22.f, text_w(g, n, F.tiny.get()) + 12);
            RectF br(r.X + r.Width - bw - 10, r.Y + 12, bw, 20);
            fill_round(g, br, 10.f, th::rose);
            draw_text(g, n, F.tiny.get(), th::text, br, 1, 1);
        }
        int p = kNav[i].page;
        add_hit(r, [p]() { go_page(p); });
        y += 48;
    }
    // Engine card
    float ch = 108;
    RectF ec(12, H - ch - 14, RW - 24, ch);
    fill_round(g, ec, 12.f, th::card);
    stroke_round(g, ec, 12.f, th::border);
    Color sc = !s.st.connected ? th::red : (s.st.model_loaded ? th::green : th::amber);
    std::wstring stt = !s.st.connected ? L"Motor kapalı" : (s.st.model_loaded ? L"Motor aktif" : L"Model hazırlanıyor");
    bool pulse = (GetTickCount64() / 700) % 2 == 0;
    SolidBrush halo(th::alpha(sc, pulse ? 70 : 30));
    g.FillEllipse(&halo, ec.X + 14, ec.Y + 15, 16.f, 16.f);
    SolidBrush dot(sc);
    g.FillEllipse(&dot, ec.X + 18, ec.Y + 19, 8.f, 8.f);
    draw_text(g, stt, F.bodyB.get(), th::text, RectF(ec.X + 38, ec.Y + 12, ec.Width - 46, 22), 0, 1);
    draw_text(g, s.st.infer_backend + L" • " + s.st.model_name, F.small.get(), th::muted, RectF(ec.X + 16, ec.Y + 40, ec.Width - 28, 18), 0, 1);
    draw_text(g, L"Yerel • Buluta veri gitmez", F.small.get(), th::dim, RectF(ec.X + 16, ec.Y + 60, ec.Width - 28, 18), 0, 1);
    draw_text(g, s.st.save_face_crops ? L"KVKK: Yüz kaydı AÇIK" : L"KVKK: Yüz kaydı kapalı", F.smallB.get(), s.st.save_face_crops ? th::amber : th::green,
              RectF(ec.X + 16, ec.Y + 80, ec.Width - 28, 18), 0, 1);
}

static void render_topbar(Graphics& g, const Snapshot& s, float x0, float W) {
    const NavDef& nd = kNav[g_page];
    draw_text(g, nd.title, F.h1.get(), th::text, RectF(x0 + 24, 14, 500, 28), 0, 1);
    draw_text(g, nd.sub, F.body.get(), th::muted, RectF(x0 + 24, 42, 600, 20), 0, 1);
    float x = W - 24;
    button(g, RectF(x - 132, 20, 132, 36), L"Test Uyarısı", BK_GHOST, send_test_alert);
    x -= 132 + 16;
    SYSTEMTIME lt;
    GetLocalTime(&lt);
    std::wstring clock = wfmt(L"%02d:%02d:%02d", lt.wHour, lt.wMinute, lt.wSecond);
    std::wstring date = wfmt(L"%02d.%02d.%04d", lt.wDay, lt.wMonth, lt.wYear);
    draw_text(g, clock, F.h2.get(), th::text, RectF(x - 100, 16, 100, 22), 2, 1);
    draw_text(g, date, F.small.get(), th::muted, RectF(x - 100, 38, 100, 18), 2, 1);
    x -= 116;
    int online = 0;
    for (const auto& c : s.st.camera_statuses) if (c.connected) ++online;
    std::wstring cams = wfmt(L"%d/%d kamera", online, (int)s.st.camera_statuses.size());
    float w = text_w(g, cams, F.smallB.get()) + 30;
    pill(g, x - w, 26, cams, online > 0 ? th::green : th::red);
    x -= w + 8;
    if (s.st.recording_clips > 0) {
        std::wstring rec = wfmt(L"Kanıt kaydı %d", s.st.recording_clips);
        float rw = text_w(g, rec, F.smallB.get()) + 30;
        pill(g, x - rw, 26, rec, th::rose);
    }
}

static void render_banner(Graphics& g, const Snapshot& s, const RectF& area) {
    if (s.banner_id.empty()) return;
    const AlertItem* al = nullptr;
    for (const auto& a : s.alerts) if (a.id == s.banner_id) al = &a;
    if (!al) return;
    RectF r(area.X + area.Width / 2 - 330, area.Y + 6, 660, 64);
    bool pulse = (GetTickCount64() / 450) % 2 == 0;
    fill_round(g, RectF(r.X - 3, r.Y - 3, r.Width + 6, r.Height + 6), 16.f, th::alpha(th::red, pulse ? 90 : 40));
    LinearGradientBrush gb(r, Color(255, 153, 27, 27), Color(255, 190, 18, 60), LinearGradientModeHorizontal);
    GraphicsPath p;
    make_round_path(p, r, 14.f);
    g.FillPath(&gb, &p);
    draw_icon(g, IC_BELL, r.X + 32, r.Y + 32, 22, Color(255, 255, 255, 255), 2.f);
    draw_text(g, L"YENİ UYARI — Ürün bedene alındı. Çıkışta kontrol edin.", F.bodyB.get(), Color(255, 255, 255, 255), RectF(r.X + 58, r.Y + 10, r.Width - 290, 22), 0, 1);
    draw_text(g, al->camera_name + L"  •  " + al->timestamp + wfmt(L"  •  güven %%%.0f", al->confidence), F.small.get(), Color(235, 255, 228, 230),
              RectF(r.X + 58, r.Y + 32, r.Width - 290, 20), 0, 1);
    std::string id = al->id;
    button(g, RectF(r.X + r.Width - 222, r.Y + 14, 110, 36), L"İncele", BK_SUBTLE, [id]() {
        g_sel_alert_id = id;
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            g_banner_alert_id.clear();
        }
        g_ev_filter = 0;
        go_page(P_EVENTS);
    });
    button(g, RectF(r.X + r.Width - 104, r.Y + 14, 90, 36), L"Kapat", BK_GHOST, []() {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_banner_alert_id.clear();
    });
}

static void render_toasts(Graphics& g, float W, float H) {
    std::vector<Toast> ts;
    {
        std::lock_guard<std::mutex> lock(g_toast_mutex);
        ULONGLONG now = GetTickCount64();
        g_toasts.erase(std::remove_if(g_toasts.begin(), g_toasts.end(), [now](const Toast& t) { return t.until < now; }), g_toasts.end());
        ts = g_toasts;
    }
    float y = H - 24;
    for (int i = (int)ts.size() - 1; i >= 0; --i) {
        float w = (std::min)(520.f, text_w(g, ts[i].text, F.bodyB.get()) + 64);
        RectF r(W - w - 24, y - 48, w, 48);
        Color c = ts[i].kind == 1 ? th::green : (ts[i].kind == 2 ? th::red : th::sky);
        fill_round(g, RectF(r.X, r.Y + 3, r.Width, r.Height), 12.f, Color(120, 0, 0, 0));
        fill_round(g, r, 12.f, th::card2);
        stroke_round(g, r, 12.f, th::alpha(c, 160));
        SolidBrush d(c);
        g.FillEllipse(&d, r.X + 18, r.Y + 20, 9.f, 9.f);
        draw_text(g, ts[i].text, F.bodyB.get(), th::text, RectF(r.X + 38, r.Y, r.Width - 50, r.Height), 0, 1);
        y -= 58;
    }
}

static void render_ui(HWND hwnd, HDC hdc) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    int PW = rc.right - rc.left, PH = rc.bottom - rc.top;
    if (PW <= 0 || PH <= 0) return;
    update_frame_bitmap();

    Snapshot s;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        s.st = g_stats;
        s.cfg = g_config;
        s.alerts = g_alerts;
        s.sel_cam = g_selected_camera;
        s.launch_err = g_runtime_launch_error;
        s.banner_id = g_banner_alert_id;
        s.tel = g_tel;
        s.shelves = g_shelf_polys;
        s.cashiers = g_cashier_polys;
        s.excludes = g_exclude_polys;
        for (int z = 0; z < 3; ++z) s.extras[z] = g_extra_polys[z];
        if (!g_banner_alert_id.empty() && GetTickCount64() - g_banner_since > 45000) g_banner_alert_id.clear();
    }
    // Selected camera may have been removed
    if (!s.sel_cam.empty() && !s.st.camera_names.empty() &&
        std::find(s.st.camera_names.begin(), s.st.camera_names.end(), s.sel_cam) == s.st.camera_names.end() && s.st.connected) {
        // keep selection while engine restarts its slots; it is cleared on explicit removal
    }

    HDC memDC = CreateCompatibleDC(hdc);
    HBITMAP memBmp = CreateCompatibleBitmap(hdc, PW, PH);
    HGDIOBJ oldBmp = SelectObject(memDC, memBmp);
    g_hits_build.clear();
    for (int i = 0; i < ED_COUNT; ++i) g_edit_show[i] = false;
    {
        Graphics g(memDC);
        g.SetSmoothingMode(SmoothingModeAntiAlias);
        g.SetTextRenderingHint(TextRenderingHintClearTypeGridFit);
        g.SetInterpolationMode(InterpolationModeBilinear);
        g.SetPixelOffsetMode(PixelOffsetModeHalf);
        g.ScaleTransform(g_scale, g_scale);
        float W = PW / g_scale, H = PH / g_scale;
        SolidBrush bg(th::bg);
        g.FillRectangle(&bg, 0.f, 0.f, W, H);

        const float RW = 264, TOP = 76, PAD = 24;
        render_rail(g, s, H);
        render_topbar(g, s, RW, W);
        RectF area(RW + PAD, TOP, W - RW - PAD * 2, H - TOP - PAD);
        switch (g_page) {
            case P_LIVE: page_live(g, s, area); break;
            case P_EVENTS: page_events(g, s, area); break;
            case P_CAMERAS: page_cameras(g, s, area); break;
            case P_ZONES: page_zones(g, s, area); break;
            case P_VIDEO: page_video(g, s, area); break;
            case P_SETTINGS: page_settings(g, s, area); break;
            case P_SYSTEM: page_system(g, s, area); break;
        }
        if (g_page != P_EVENTS || s.banner_id != g_sel_alert_id) render_banner(g, s, area);
        render_toasts(g, W, H);
    }
    BitBlt(hdc, 0, 0, PW, PH, memDC, 0, 0, SRCCOPY);
    SelectObject(memDC, oldBmp);
    DeleteObject(memBmp);
    DeleteDC(memDC);
    g_hits.swap(g_hits_build);
}

// Position / show / hide embedded EDIT controls after each paint (only when something changed).
static void apply_edit_layout() {
    for (int i = 0; i < ED_COUNT; ++i) {
        if (!g_edits[i]) continue;
        bool show = g_edit_show[i] && g_edit_page[i] == g_page;
        if (show) {
            RECT want = {(LONG)lroundf(g_edit_want[i].X * g_scale), (LONG)lroundf(g_edit_want[i].Y * g_scale),
                         (LONG)lroundf((g_edit_want[i].X + g_edit_want[i].Width) * g_scale), (LONG)lroundf((g_edit_want[i].Y + g_edit_want[i].Height) * g_scale)};
            if (!g_edit_visible[i] || memcmp(&want, &g_edit_applied[i], sizeof(RECT)) != 0) {
                SetWindowPos(g_edits[i], HWND_TOP, want.left, want.top, want.right - want.left, want.bottom - want.top, SWP_SHOWWINDOW | SWP_NOACTIVATE);
                g_edit_applied[i] = want;
                g_edit_visible[i] = true;
            }
        } else if (g_edit_visible[i]) {
            if (GetFocus() == g_edits[i]) SetFocus(g_hwnd);
            ShowWindow(g_edits[i], SW_HIDE);
            g_edit_visible[i] = false;
        }
    }
}

static void update_scale(HWND hwnd) {
    UINT dpi = 96;
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    using Fn = UINT(WINAPI*)(HWND);
    auto fn = u32 ? reinterpret_cast<Fn>(GetProcAddress(u32, "GetDpiForWindow")) : nullptr;
    if (fn) dpi = fn(hwnd);
    else {
        HDC dc = GetDC(hwnd);
        dpi = (UINT)GetDeviceCaps(dc, LOGPIXELSX);
        ReleaseDC(hwnd, dc);
    }
    if (dpi < 72) dpi = 96;
    g_scale = dpi / 96.0f;
    if (g_edit_font) DeleteObject(g_edit_font);
    g_edit_font = CreateFontW(-(int)lroundf(14.f * g_scale), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                              CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    for (HWND e : g_edits) if (e) SendMessageW(e, WM_SETFONT, (WPARAM)g_edit_font, TRUE);
    for (int i = 0; i < ED_COUNT; ++i) {
        g_edit_visible[i] = false;
        if (g_edits[i]) ShowWindow(g_edits[i], SW_HIDE);
    }
}

static void create_edits(HWND hwnd) {
    for (int i = 0; i < ED_COUNT; ++i) {
        DWORD style = WS_CHILD | ES_AUTOHSCROLL | WS_TABSTOP;
        if (i == ED_TG_TOKEN || i == ED_MAIL_PASS) style |= ES_PASSWORD;
        g_edits[i] = CreateWindowExW(0, L"EDIT", L"", style, 0, 0, 10, 10, hwnd, (HMENU)(INT_PTR)(5000 + i), GetModuleHandleW(nullptr), nullptr);
        SendMessageW(g_edits[i], EM_SETLIMITTEXT, 1024, 0);
    }
    g_edit_brush = CreateSolidBrush(RGB(10, 14, 24));
}

static void enable_dark_titlebar(HWND hwnd) {
    HMODULE dwm = LoadLibraryW(L"dwmapi.dll");
    if (!dwm) return;
    using Fn = HRESULT(WINAPI*)(HWND, DWORD, LPCVOID, DWORD);
    auto fn = reinterpret_cast<Fn>(GetProcAddress(dwm, "DwmSetWindowAttribute"));
    if (fn) {
        BOOL on = TRUE;
        if (FAILED(fn(hwnd, 20, &on, sizeof(on)))) fn(hwnd, 19, &on, sizeof(on));  // DWMWA_USE_IMMERSIVE_DARK_MODE
        COLORREF cap = RGB(11, 15, 26);
        fn(hwnd, 35, &cap, sizeof(cap));  // DWMWA_CAPTION_COLOR (Windows 11)
    }
}

// ------------------------------------------------------ Window procedure ----
static PointF logical_pt(LPARAM lp) { return PointF((short)LOWORD(lp) / g_scale, (short)HIWORD(lp) / g_scale); }

static LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE:
            g_hwnd = hwnd;
            create_edits(hwnd);
            update_scale(hwnd);
            enable_dark_titlebar(hwnd);
            SetTimer(hwnd, kUiTimer, 250, nullptr);
            return 0;
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
            mmi->ptMinTrackSize.x = (LONG)(1180 * g_scale);
            mmi->ptMinTrackSize.y = (LONG)(720 * g_scale);
            return 0;
        }
        case WM_DPICHANGED: {
            update_scale(hwnd);
            RECT* r = reinterpret_cast<RECT*>(lp);
            SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        }
        case WM_TIMER:
            if (wp == kUiTimer) InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_SIZE:
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            render_ui(hwnd, hdc);
            EndPaint(hwnd, &ps);
            apply_edit_layout();
            return 0;
        }
        case WM_ERASEBKGND:
            return 1;
        case WM_CTLCOLOREDIT: {
            HDC dc = (HDC)wp;
            SetTextColor(dc, RGB(241, 245, 249));
            SetBkColor(dc, RGB(10, 14, 24));
            return (LRESULT)g_edit_brush;
        }
        case WM_COMMAND:
            if (HIWORD(wp) == EN_SETFOCUS || HIWORD(wp) == EN_KILLFOCUS || HIWORD(wp) == EN_CHANGE) InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT) {
                bool hand = false;
                for (const auto& h : g_hits) if (h.r.Contains(g_mouse)) { hand = true; break; }
                bool cross = g_page == P_ZONES && g_draw_mode && g_live_fit.Contains(g_mouse);
                SetCursor(LoadCursor(nullptr, cross ? IDC_CROSS : (hand ? IDC_HAND : IDC_ARROW)));
                return TRUE;
            }
            break;
        case WM_MOUSEMOVE: {
            g_mouse = logical_pt(lp);
            if (g_dragging) g_drag_b = g_mouse;
            TRACKMOUSEEVENT tme = {sizeof(tme), TME_LEAVE, hwnd, 0};
            TrackMouseEvent(&tme);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        }
        case WM_MOUSELEAVE:
            g_mouse = PointF(-1000.f, -1000.f);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_MOUSEWHEEL: {
            POINT pt = {(short)LOWORD(lp), (short)HIWORD(lp)};
            ScreenToClient(hwnd, &pt);
            PointF lpnt(pt.x / g_scale, pt.y / g_scale);
            if (g_page == P_EVENTS && g_ev_list_rect.Contains(lpnt)) {
                g_ev_scroll -= (float)GET_WHEEL_DELTA_WPARAM(wp) / WHEEL_DELTA * 84.f;
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        }
        case WM_LBUTTONDOWN: {
            SetFocus(hwnd);  // text-field hits re-focus their EDIT below
            PointF p = logical_pt(lp);
            g_mouse = p;
            for (int i = (int)g_hits.size() - 1; i >= 0; --i) {
                if (g_hits[i].r.Contains(p)) {
                    auto fn = g_hits[i].fn;  // copy: handler may rebuild g_hits indirectly
                    if (fn) fn();
                    InvalidateRect(hwnd, nullptr, FALSE);
                    return 0;
                }
            }
            if (g_page == P_ZONES && g_draw_mode && g_live_fit.Contains(p)) {
                g_dragging = true;
                g_drag_a = g_drag_b = p;
                SetCapture(hwnd);
            }
            return 0;
        }
        case WM_LBUTTONUP:
            if (g_dragging) {
                g_drag_b = logical_pt(lp);
                g_dragging = false;
                ReleaseCapture();
                float dx = fabsf(g_drag_b.X - g_drag_a.X), dy = fabsf(g_drag_b.Y - g_drag_a.Y);
                if (dx < 10 && dy < 10) {
                    g_poly_pts.push_back(g_drag_b);
                } else if (g_poly_pts.empty()) {
                    PointF a = to_norm(g_drag_a), b = to_norm(g_drag_b);
                    float x1 = (std::min)(a.X, b.X), x2 = (std::max)(a.X, b.X), y1 = (std::min)(a.Y, b.Y), y2 = (std::max)(a.Y, b.Y);
                    std::vector<PointF> pts = {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
                    int mode = g_draw_mode;
                    std::string cam = current_zone_camera();
                    std::thread([pts, mode, cam]() { post_zone_points(pts, mode, cam); }).detach();
                    g_draw_mode = 0;
                }
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_RBUTTONDOWN:
            if (g_page == P_ZONES && g_draw_mode) {
                if (g_poly_pts.size() >= 3) finish_polygon();
                else cancel_drawing();
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) {
                if (g_draw_mode) cancel_drawing();
                else {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    g_banner_alert_id.clear();
                }
            } else if (wp == VK_RETURN && g_draw_mode && g_poly_pts.size() >= 3) {
                finish_polygon();
            } else if (wp >= '1' && wp <= '7' && (GetKeyState(VK_CONTROL) & 0x8000)) {
                go_page((int)(wp - '1'));
            }
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_PROBE_RESULT: {
            bool ok = wp != 0, is_video = lp != 0;
            if (is_video) {
                g_video_state = ok ? 2 : 3;
                g_video_msg = ok ? L"Analiz başladı. Tespitler aşağıda ve Olaylar sayfasında listelenir." : L"Video açılamadı. Dosya biçimini (MP4/AVI) ve yolunu kontrol edin.";
            } else {
                g_probe_state = ok ? 2 : 3;
                g_probe_msg = ok ? L"Görüntü alındı ve kamera eklendi." : L"Görüntü gelmedi. Adresi, kullanıcı adı/şifreyi ve ağı kontrol edin. Mevcut yayın etkilenmedi.";
                if (ok) {
                    if (g_edits[ED_CAM_ADDR]) SetWindowTextW(g_edits[ED_CAM_ADDR], L"");
                    if (g_edits[ED_CAM_NAME]) SetWindowTextW(g_edits[ED_CAM_NAME], L"");
                }
            }
            push_toast(ok ? (is_video ? L"Video analizi başlatıldı" : L"Kamera eklendi") : (is_video ? L"Video açılamadı" : L"Kameradan görüntü gelmedi"), ok ? 1 : 2);
            g_mjpeg_restart.store(true);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        }
        case WM_DESTROY:
            KillTimer(hwnd, kUiTimer);
            g_running.store(false);
            g_mjpeg_restart.store(true);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ---------------------------------------------------------------------------
// Pre-Launch Legal Disclaimer Modal (LICENSE.txt Section 4 + SHA-256 Gate)
// ---------------------------------------------------------------------------
static std::string sha256_hex_utf8(const std::string& data) {
    BCRYPT_ALG_HANDLE hAlg = nullptr;
    BCRYPT_HASH_HANDLE hHash = nullptr;
    DWORD cbHashObj = 0, cbData = 0, cbHash = 0;
    std::string out;

    if (BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) return out;
    if (BCryptGetProperty(hAlg, BCRYPT_OBJECT_LENGTH, (PBYTE)&cbHashObj, sizeof(DWORD), &cbData, 0) == 0 &&
        BCryptGetProperty(hAlg, BCRYPT_HASH_LENGTH, (PBYTE)&cbHash, sizeof(DWORD), &cbData, 0) == 0 &&
        cbHash == 32) {
        std::vector<BYTE> hashObj(cbHashObj);
        std::vector<BYTE> hashVal(cbHash);
        if (BCryptCreateHash(hAlg, &hHash, hashObj.data(), cbHashObj, nullptr, 0, 0) == 0) {
            if (BCryptHashData(hHash, (PBYTE)data.data(), (ULONG)data.size(), 0) == 0 &&
                BCryptFinishHash(hHash, hashVal.data(), cbHash, 0) == 0) {
                static const char* kHex = "0123456789abcdef";
                out.reserve(64);
                for (BYTE b : hashVal) {
                    out.push_back(kHex[(b >> 4) & 0x0F]);
                    out.push_back(kHex[b & 0x0F]);
                }
            }
            BCryptDestroyHash(hHash);
        }
    }
    BCryptCloseAlgorithmProvider(hAlg, 0);
    return out;
}

static std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string extract_license_section4(const std::string& raw_bytes) {
    std::string s = raw_bytes;
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) {
        s.erase(0, 3);
    }
    // Normalize CRLF/CR to LF for deterministic hashing
    std::string norm;
    norm.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r') {
            if (i + 1 < s.size() && s[i + 1] == '\n') continue;
            norm.push_back('\n');
        } else {
            norm.push_back(s[i]);
        }
    }

    size_t pos4 = norm.find("\n4. ");
    if (pos4 != std::string::npos) {
        pos4 += 1;
    } else if (norm.rfind("4. ", 0) == 0) {
        pos4 = 0;
    } else {
        return "";
    }

    size_t pos5 = norm.find("\n5. ", pos4);
    std::string sec4 = (pos5 != std::string::npos) ? norm.substr(pos4, pos5 - pos4) : norm.substr(pos4);
    return trim_copy(sec4);
}

static std::string load_license_section4_utf8() {
    wchar_t exe_dir_buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe_dir_buf, MAX_PATH);
    PathRemoveFileSpecW(exe_dir_buf);
    std::wstring exe_dir(exe_dir_buf);

    std::vector<std::wstring> candidates = {
        exe_dir + L"\\LICENSE.txt",
        exe_dir + L"\\..\\LICENSE.txt",
        exe_dir + L"\\..\\..\\LICENSE.txt"
    };
    for (const auto& path : candidates) {
        std::ifstream ifs(path.c_str(), std::ios::binary);
        if (!ifs.is_open()) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string sec4 = extract_license_section4(ss.str());
        if (!sec4.empty()) return sec4;
    }

    // Fallback verbatim Section 4 UTF-8 (only if LICENSE.txt is absent)
    return
        "4. Hukuki sorumluluk reddi\n"
        "Ghost Detection Pro bir uyar\xC4\xB1 arac\xC4\xB1""d\xC4\xB1r. H\xC4\xB1rs\xC4\xB1zl\xC4\xB1k h\xC3\xBCkm\xC3\xBC vermez, kimseyi su\xC3\xA7lu ilan etmez, g\xC3\xB6zalt\xC4\xB1, arama, \xC5\x9Fikayet, dava veya icra gibi hi\xC3\xA7""bir hukuki s\xC3\xBCreci ba\xC5\x9Flatmaz ve \xC3\xBCstlenmez.\n"
        "Yaz\xC4\xB1l\xC4\xB1m\xC4\xB1 geli\xC5\x9Ftiren, da\xC4\x9F\xC4\xB1tan ve lisanslayan taraf, yaz\xC4\xB1l\xC4\xB1m\xC4\xB1n kullan\xC4\xB1m\xC4\xB1ndan do\xC4\x9F""an hi\xC3\xA7""bir hukuki, cezai, idari veya mali sorumlulu\xC4\x9Fu kabul etmez. Bu ret \xC5\x9Funlar\xC4\xB1 da kapsar: ka\xC3\xA7\xC4\xB1r\xC4\xB1lan olay, yanl\xC4\xB1\xC5\x9F uyar\xC4\xB1, bir ki\xC5\x9Finin haks\xC4\xB1z yere \xC5\x9F\xC3\xBCpheli san\xC4\xB1lmas\xC4\xB1, g\xC3\xBCvenlik personelinin uyar\xC4\xB1 \xC3\xBCzerine yapt\xC4\xB1\xC4\x9F\xC4\xB1 m\xC3\xBC""dahale, arama, su\xC3\xA7 duyurusu, itibar kayb\xC4\xB1, ciro kayb\xC4\xB1, i\xC5\x9F kayb\xC4\xB1, veri kayb\xC4\xB1, kamera veya bilgisayar ar\xC4\xB1zas\xC4\xB1 ve dolayl\xC4\xB1 zararlar.\n"
        "Alarm, \xE2\x80\x9C\xC3\xA7\xC4\xB1k\xC4\xB1\xC5\x9Fta kontrol edin\xE2\x80\x9D anlam\xC4\xB1ndad\xC4\xB1r. Durdurma, \xC3\xBCst arama, \xC3\xB6""deme kontrol\xC3\xBC ve su\xC3\xA7 duyurusu karar\xC4\xB1n\xC4\xB1 yaln\xC4\xB1zca ma\xC4\x9F""aza i\xC5\x9Fletmecisi ve onun g\xC3\xB6revli personeli verir. Bu kararlar\xC4\xB1n hukuki sonucu i\xC5\x9Fletmeciye aittir.\n"
        "\xC4\xB0\xC5\x9Fletmeci, 6698 say\xC4\xB1l\xC4\xB1 KVKK kapsam\xC4\xB1ndaki ayd\xC4\xB1nlatma, kamera bilgilendirmesi ve kay\xC4\xB1t s\xC3\xBCresinden kendisi sorumludur. Y\xC3\xBCz yak\xC4\xB1n \xC3\xA7""ekimini a\xC3\xA7mak da i\xC5\x9Fletmecinin kendi karar\xC4\xB1 ve sorumlulu\xC4\x9Fudur.\n"
        "Yaz\xC4\xB1l\xC4\xB1m \xE2\x80\x9Coldu\xC4\x9Fu gibi\xE2\x80\x9D verilir. Belirli bir yakalama oran\xC4\xB1, kesintisiz \xC3\xA7""al\xC4\xB1\xC5\x9Fma veya s\xC4\xB1""f\xC4\xB1r yanl\xC4\xB1\xC5\x9F uyar\xC4\xB1 taahh\xC3\xBCt edilmez.";
}

static std::wstring get_license_data_dir_primary() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"GHOST_DATA_DIR", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::wstring(buf);
    n = GetEnvironmentVariableW(L"PROGRAMDATA", buf, MAX_PATH);
    std::wstring base = (n > 0 && n < MAX_PATH) ? std::wstring(buf) : L"C:\\ProgramData";
    return base + L"\\Ghost Detection";
}

static std::wstring get_license_data_dir_fallback() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::wstring(buf) + L"\\Ghost Detection";
    return get_license_data_dir_primary();
}

static bool check_license_accept_file(const std::wstring& path, const std::string& expected_sha256) {
    if (expected_sha256.empty()) return false;
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs.is_open()) return false;
    try {
        json j = json::parse(ifs);
        if (!j.is_object()) return false;
        std::string ver = j.value("surum", "");
        std::string h = j.value("sha256", "");
        return (ver == kAppVersionA) && (h == expected_sha256);
    } catch (...) {
        return false;
    }
}

static bool is_license_accepted(const std::string& expected_sha256) {
    std::wstring primary = get_license_data_dir_primary() + L"\\license_accept.json";
    if (check_license_accept_file(primary, expected_sha256)) return true;
    wchar_t env_buf[8] = {};
    if (GetEnvironmentVariableW(L"GHOST_DATA_DIR", env_buf, 8) == 0) {
        std::wstring fb = get_license_data_dir_fallback() + L"\\license_accept.json";
        if (fb != primary && check_license_accept_file(fb, expected_sha256)) return true;
    }
    return false;
}

static std::string get_utc_iso_now() {
    SYSTEMTIME st = {};
    GetSystemTime(&st);
    char buf[40];
    snprintf(buf, sizeof(buf), "%04u-%02u-%02uT%02u:%02u:%02uZ",
             st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    return std::string(buf);
}

static std::string get_windows_username_utf8() {
    wchar_t ubuf[256] = {};
    DWORD sz = 256;
    if (GetUserNameW(ubuf, &sz) && sz > 0) {
        return wide_to_utf8(std::wstring(ubuf));
    }
    return "unknown";
}

static bool save_license_acceptance(const std::string& sha256_hex) {
    json j = {
        {"surum", kAppVersionA},
        {"utc", get_utc_iso_now()},
        {"sha256", sha256_hex},
        {"windows_kullanici", get_windows_username_utf8()}
    };
    std::string payload = j.dump(2) + "\n";

    auto try_write = [&](const std::wstring& dir) -> bool {
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring path = dir + L"\\license_accept.json";
        std::ofstream ofs(path.c_str(), std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(payload.data(), (std::streamsize)payload.size());
        ofs.flush();
        return ofs.good();
    };

    if (try_write(get_license_data_dir_primary())) return true;
    return try_write(get_license_data_dir_fallback());
}

struct LegalModalContext {
    std::wstring section4_crlf;
    std::string sha256_hex;
    bool accepted = false;
    bool done = false;
    HWND hEdit = nullptr;
    HWND hChk = nullptr;
    HWND hBtnAccept = nullptr;
    HWND hBtnDecline = nullptr;
    HFONT hFont = nullptr;
    HFONT hFontBold = nullptr;
};

static LRESULT CALLBACK LegalModalWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* ctx = reinterpret_cast<LegalModalContext*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_CREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            ctx = reinterpret_cast<LegalModalContext*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(ctx));

            ctx->hFont = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                     OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                     DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
            ctx->hFontBold = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                         OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                         DEFAULT_PITCH | FF_SWISS, L"Segoe UI");

            // Scrollable read-only disclaimer box (560 x 340 px >= 420 x 260 minimum even at high DPI)
            ctx->hEdit = CreateWindowExW(
                WS_EX_CLIENTEDGE,
                L"EDIT",
                ctx->section4_crlf.c_str(),
                WS_VISIBLE | WS_CHILD | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
                20, 16, 560, 340,
                hwnd, (HMENU)4000, cs->hInstance, nullptr
            );
            SendMessageW(ctx->hEdit, WM_SETFONT, (WPARAM)ctx->hFont, TRUE);

            // Mandatory acknowledgment checkbox (default unchecked)
            ctx->hChk = CreateWindowW(
                L"BUTTON",
                L"Bu yazilimin hicbir hukuki sureci ustlenmedigini ve gelistiricinin hicbir hukuki sorumlulugu kabul etmedigini okudum.",
                WS_VISIBLE | WS_CHILD | WS_TABSTOP | BS_AUTOCHECKBOX | BS_MULTILINE,
                20, 366, 560, 48,
                hwnd, (HMENU)4001, cs->hInstance, nullptr
            );
            SendMessageW(ctx->hChk, WM_SETFONT, (WPARAM)ctx->hFont, TRUE);
            SendMessageW(ctx->hChk, BM_SETCHECK, BST_UNCHECKED, 0);

            // Accept button (disabled until checkbox is ticked)
            ctx->hBtnAccept = CreateWindowW(
                L"BUTTON",
                L"Kabul ediyorum",
                WS_VISIBLE | WS_CHILD | WS_TABSTOP | BS_DEFPUSHBUTTON,
                286, 424, 142, 36,
                hwnd, (HMENU)4002, cs->hInstance, nullptr
            );
            SendMessageW(ctx->hBtnAccept, WM_SETFONT, (WPARAM)ctx->hFontBold, TRUE);
            EnableWindow(ctx->hBtnAccept, FALSE);

            // Decline button
            ctx->hBtnDecline = CreateWindowW(
                L"BUTTON",
                L"Kabul etmiyorum",
                WS_VISIBLE | WS_CHILD | WS_TABSTOP,
                438, 424, 142, 36,
                hwnd, (HMENU)4003, cs->hInstance, nullptr
            );
            SendMessageW(ctx->hBtnDecline, WM_SETFONT, (WPARAM)ctx->hFont, TRUE);
            return 0;
        }
        case WM_COMMAND: {
            if (!ctx) break;
            WORD id = LOWORD(wp);
            if (id == 4001) {
                bool checked = (SendMessageW(ctx->hChk, BM_GETCHECK, 0, 0) == BST_CHECKED);
                EnableWindow(ctx->hBtnAccept, checked ? TRUE : FALSE);
                return 0;
            }
            if (id == 4002) {
                bool checked = (SendMessageW(ctx->hChk, BM_GETCHECK, 0, 0) == BST_CHECKED);
                if (!checked) return 0;
                if (!save_license_acceptance(ctx->sha256_hex)) {
                    MessageBoxW(hwnd, L"Onay dosyasi kaydedilemedi. Lutfen yazma yetkilerinizi kontrol edin.", L"Yasal uyari ve sorumluluk reddi", MB_OK | MB_ICONERROR);
                    return 0;
                }
                ctx->accepted = true;
                ctx->done = true;
                DestroyWindow(hwnd);
                return 0;
            }
            if (id == 4003) {
                ctx->accepted = false;
                ctx->done = true;
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE: {
            if (ctx) {
                ctx->accepted = false;
                ctx->done = true;
            }
            DestroyWindow(hwnd);
            return 0;
        }
        case WM_DESTROY: {
            if (ctx) {
                if (ctx->hFont) { DeleteObject(ctx->hFont); ctx->hFont = nullptr; }
                if (ctx->hFontBold) { DeleteObject(ctx->hFontBold); ctx->hFontBold = nullptr; }
                ctx->done = true;
            }
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static bool ensure_legal_acceptance_modal(HINSTANCE hInst) {
    std::string sec4_utf8 = load_license_section4_utf8();
    std::string sha256 = sha256_hex_utf8(sec4_utf8);
    if (is_license_accepted(sha256)) {
        return true;
    }

    // Convert LF to CRLF for Win32 multiline EDIT control
    std::string crlf;
    crlf.reserve(sec4_utf8.size() + 32);
    for (char c : sec4_utf8) {
        if (c == '\n') crlf += "\r\n";
        else crlf.push_back(c);
    }

    LegalModalContext ctx;
    ctx.section4_crlf = utf8_to_wide(crlf);
    ctx.sha256_hex = sha256;

    WNDCLASSW wc = {};
    wc.lpfnWndProc = LegalModalWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"GhostLegalAcceptWnd";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    RegisterClassW(&wc);

    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE;
    RECT rc = {0, 0, 600, 476};
    AdjustWindowRectEx(&rc, style, FALSE, WS_EX_DLGMODALFRAME);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;

    RECT wa = {0, 0, 1280, 760};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int x = wa.left + ((wa.right - wa.left) - w) / 2;
    int y = wa.top + ((wa.bottom - wa.top) - h) / 2;

    HWND dlg = CreateWindowExW(
        WS_EX_DLGMODALFRAME,
        L"GhostLegalAcceptWnd",
        L"Yasal uyari ve sorumluluk reddi",
        style,
        x, y, w, h,
        nullptr, nullptr, hInst, &ctx
    );
    if (!dlg) return false;

    ShowWindow(dlg, SW_SHOW);
    UpdateWindow(dlg);
    SetForegroundWindow(dlg);

    MSG msg = {};
    while (!ctx.done && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(dlg, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    return ctx.accepted;
}

static void enable_dpi_awareness() {
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    if (u32) {
        using Fn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
        auto fn = reinterpret_cast<Fn>(GetProcAddress(u32, "SetProcessDpiAwarenessContext"));
        if (fn && fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) return;
    }
    SetProcessDPIAware();
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int nCmdShow) {
    enable_dpi_awareness();

    // Legal disclaimer modal MUST be accepted before main window, live stream, or AI engine start
    if (!ensure_legal_acceptance_modal(hInst)) {
        return 0;
    }

    INITCOMMONCONTROLSEX icc = {sizeof(icc), ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);

    GdiplusStartupInput gdiInput;
    ULONG_PTR gdiToken = 0;
    GdiplusStartup(&gdiToken, &gdiInput, nullptr);
    ui_create_fonts();

    WNDCLASSW wc = {};
    wc.lpfnWndProc = MainWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"GhostDetectionMainWnd";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hIcon = LoadIcon(nullptr, IDI_SHIELD);
    RegisterClassW(&wc);

    // Responsive initial size fitted & centered inside current monitor work area
    RECT wa = {0, 0, 1440, 900};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int waW = wa.right - wa.left;
    int waH = wa.bottom - wa.top;
    int winW = (std::min)(1600, (std::max)(1180, waW - 40));
    int winH = (std::min)(960, (std::max)(720, waH - 40));
    int winX = wa.left + (waW - winW) / 2;
    int winY = wa.top + (waH - winH) / 2;

    g_hwnd = CreateWindowExW(
        0,
        L"GhostDetectionMainWnd",
        L"Ghost Detection Pro 2.2 — Mağaza Güvenlik Paneli",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        winX, winY, winW, winH,
        nullptr, nullptr, hInst, nullptr
    );
    if (winW >= waW - 60 || winH >= waH - 60) nCmdShow = SW_SHOWMAXIMIZED;

    ShowWindow(g_hwnd, nCmdShow);
    UpdateWindow(g_hwnd);

    std::thread t_health(health_worker_loop);
    std::thread t_ws(ws_worker_loop);
    std::thread t_mjpeg(mjpeg_worker_loop);

    MSG msg = {};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_TAB && IsDialogMessageW(g_hwnd, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    g_running.store(false);
    g_mjpeg_restart.store(true);
    stop_ai_engine();
    if (t_health.joinable()) t_health.join();
    if (t_ws.joinable()) t_ws.join();
    if (t_mjpeg.joinable()) t_mjpeg.join();
    g_frame_bmp.reset();
    g_alert_img_cache.clear();
    g_img_cache.clear();
    ui_destroy_fonts();
    GdiplusShutdown(gdiToken);
    if (g_edit_font) DeleteObject(g_edit_font);
    if (g_edit_brush) DeleteObject(g_edit_brush);
    return 0;
}
