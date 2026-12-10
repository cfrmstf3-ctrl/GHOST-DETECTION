#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <bcrypt.h>
#include <shellapi.h>
#include <objidl.h>
#include <gdiplus.h>
#include <commctrl.h>
#include <shlwapi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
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

using namespace Gdiplus;
using json = nlohmann::json;

static constexpr const wchar_t* kAppVersionW = L"2.1.0";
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
    std::string extra_cameras;
    std::string telegram_chat_id;
    bool telegram_configured = false;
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
static int g_active_alert_index = -1;
static int g_filter_mode = 0; // 0=All, 1=Pending, 2=Caught
static uint32_t g_anim_tick = 0;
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

// Hit-test rectangles
static RECT g_rc_btn_shelf = {};
static RECT g_rc_btn_cashier = {};
static RECT g_rc_btn_test = {};
static RECT g_rc_btn_folder = {};
static RECT g_rc_btn_settings = {};
static RECT g_rc_btn_about = {};
static RECT g_rc_btn_retry = {};
static RECT g_rc_btn_cam_retry = {};
static RECT g_rc_btn_cam_paste = {};
static RECT g_live_fit = {};
static int g_draw_mode = 0; // 0=off, 1=shelf, 2=cashier
static bool g_dragging = false;
static POINT g_drag_a = {};
static POINT g_drag_b = {};
static std::vector<POINT> g_poly_pts;
static RECT g_rc_tab_all = {};
static RECT g_rc_tab_pending = {};
static RECT g_rc_tab_caught = {};
static RECT g_rc_popup_video = {};
static RECT g_rc_popup_caught = {};
static RECT g_rc_popup_false = {};
static RECT g_rc_popup_folder = {};
static RECT g_rc_popup_close = {};
static std::vector<std::pair<RECT, int>> g_sidebar_item_hits;
static std::vector<std::pair<RECT, std::string>> g_cam_tab_hits;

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
                g_active_alert_index = 0;
                trigger_alarm = allow_sound && g_config.sound_enabled;
            }
        }
        g_alerts = std::move(parsed);
    }
    if (trigger_alarm) ghost_play_alarm_async();
}

static void handle_ws_message(const std::string& raw) {
    try {
        json msg = json::parse(raw);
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
                        g_active_alert_index = 0;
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
            g_config.extra_cameras = j.value("extra_cameras", "");
            g_config.telegram_chat_id = j.value("telegram_chat_id", "");
            g_config.telegram_configured = j.value("telegram_configured", false);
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
            }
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

static void draw_kpi_card(
    Graphics& g,
    float x,
    float y,
    float w,
    float h,
    Color accent,
    const wchar_t* label,
    const wchar_t* value,
    const wchar_t* sub,
    Font* fSub,
    Font* fBig,
    Font* fTiny
) {
    SolidBrush cardBg(Color(255, 17, 24, 39));
    Pen border(Color(255, 31, 41, 55), 1.0f);
    draw_rounded_rect(g, &cardBg, &border, x, y, w, h, 10);

    SolidBrush accentBrush(accent);
    draw_rounded_rect(g, &accentBrush, nullptr, x + 1, y + 10, 4, h - 20, 2);

    SolidBrush muted(Color(255, 148, 163, 184));
    SolidBrush white(Color(255, 248, 250, 252));
    StringFormat clipFmt;
    clipFmt.SetTrimming(StringTrimmingEllipsisCharacter);
    clipFmt.SetFormatFlags(StringFormatFlagsNoWrap);
    g.DrawString(label, -1, fSub, RectF(x + 14, y + 8, w - 20, 16), &clipFmt, &muted);
    g.DrawString(value, -1, fBig, RectF(x + 14, y + 25, w - 20, 24), &clipFmt, &white);
    if (sub && sub[0]) {
        g.DrawString(sub, -1, fTiny, RectF(x + 14, y + 50, w - 20, 16), &clipFmt, &accentBrush);
    }
}

// ---------------------------------------------------------------------------
// Main SOC Renderer (DPI-Safe, Zero-Overlap Responsive Layout)
// ---------------------------------------------------------------------------
static void render_ui(HWND hwnd, HDC hdc) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    int W = rc.right - rc.left;
    int H = rc.bottom - rc.top;
    if (W <= 0 || H <= 0) return;

    HDC memDC = CreateCompatibleDC(hdc);
    HBITMAP memBmp = CreateCompatibleBitmap(hdc, W, H);
    HGDIOBJ oldBmp = SelectObject(memDC, memBmp);

    {
        Graphics g(memDC);
        g.SetSmoothingMode(SmoothingModeAntiAlias);
        g.SetTextRenderingHint(TextRenderingHintClearTypeGridFit);

        SolidBrush bgBrush(Color(255, 9, 13, 22));
        g.FillRectangle(&bgBrush, 0, 0, W, H);

        FontFamily fontFam(L"Segoe UI");
        Font fBrand(&fontFam, 16, FontStyleBold, UnitPixel);
        Font fTitle(&fontFam, 14, FontStyleBold, UnitPixel);
        Font fBig(&fontFam, 18, FontStyleBold, UnitPixel);
        Font fBold(&fontFam, 12, FontStyleBold, UnitPixel);
        Font fSub(&fontFam, 11, FontStyleRegular, UnitPixel);
        Font fTiny(&fontFam, 10, FontStyleBold, UnitPixel);
        Font fAlertTitle(&fontFam, 21, FontStyleBold, UnitPixel);
        Font fAlertBody(&fontFam, 13, FontStyleRegular, UnitPixel);

        StringFormat centerFmt;
        centerFmt.SetAlignment(StringAlignmentCenter);
        centerFmt.SetLineAlignment(StringAlignmentCenter);
        centerFmt.SetFormatFlags(StringFormatFlagsNoWrap);

        SolidBrush whiteBrush(Color(255, 248, 250, 252));
        SolidBrush mutedBrush(Color(255, 148, 163, 184));
        SolidBrush cyanBrush(Color(255, 56, 189, 248));
        SolidBrush greenBrush(Color(255, 34, 197, 94));
        SolidBrush amberBrush(Color(255, 245, 158, 11));
        SolidBrush redBrush(Color(255, 225, 29, 72));
        SolidBrush cardBrush(Color(255, 15, 21, 35));
        SolidBrush btnSlate(Color(255, 30, 41, 59));
        Pen borderPen(Color(255, 30, 41, 59), 1.0f);

        std::vector<uint8_t> jpeg_copy;
        EngineStats stats_copy;
        std::vector<AlertItem> alerts_copy;
        int active_alert_idx = -1;
        std::wstring cam_name_w;
        std::string sel_cam_copy;
        std::wstring launch_err_copy;
        {
            std::lock_guard<std::mutex> lock(g_state_mutex);
            jpeg_copy = g_latest_jpeg;
            stats_copy = g_stats;
            alerts_copy = g_alerts;
            active_alert_idx = g_active_alert_index;
            cam_name_w = utf8_to_wide(g_config.camera_name);
            sel_cam_copy = g_selected_camera;
            launch_err_copy = g_runtime_launch_error;
        }

        int caught_count = 0;
        int pending_count = 0;
        for (const auto& a : alerts_copy) {
            if (a.status == L"caught") ++caught_count;
            else if (a.status == L"pending") ++pending_count;
        }
        bool pulse = ((g_anim_tick / 6) % 2) == 0;

        // ---------------- 1) TOP COMMAND BAR (Right-to-Left Non-Overlapping Layout) ----------------
        const int headerH = 60;
        SolidBrush headerBg(Color(255, 13, 18, 30));
        g.FillRectangle(&headerBg, 0, 0, W, headerH);
        g.DrawLine(&borderPen, 0, headerH, W, headerH);

        LinearGradientBrush shieldGrad(Point(14, 11), Point(50, 49), Color(255, 225, 29, 72), Color(255, 159, 18, 57));
        draw_rounded_rect(g, &shieldGrad, nullptr, 14, 11, 36, 36, 9);
        g.DrawString(L"G", -1, &fBig, RectF(14, 11, 36, 36), &centerFmt, &whiteBrush);

        g.DrawString(L"GHOST DETECTION v2.1.0", -1, &fBrand, PointF(60, 10), &whiteBrush);
        g.DrawString(L"Yari Otomatik Magaza Uyari & 30sn (15+15sn) Kanit Merkezi", -1, &fSub, PointF(60, 32), &mutedBrush);

        // Compute right-aligned buttons strictly right-to-left (zero overlap at any width >= 980)
        int curR = W - 14;
        auto place_btn = [&](int bw) -> RECT {
            RECT r = {curR - bw, 13, curR, 47};
            curR -= (bw + 6);
            return r;
        };

        g_rc_btn_about = place_btn(74);
        g_rc_btn_settings = place_btn(72);
        g_rc_btn_folder = place_btn(78);
        g_rc_btn_test = place_btn(92);
        g_rc_btn_cashier = place_btn(84);
        g_rc_btn_shelf = place_btn(84);

        // Status pill placed strictly left of g_rc_btn_shelf only if space permits
        int pillW_hdr = 152;
        int pillX_hdr = curR - pillW_hdr;
        if (pillX_hdr >= 350) {
            SolidBrush stBg(stats_copy.connected ? Color(35, 34, 197, 94) : Color(45, 225, 29, 72));
            Pen stPen(stats_copy.connected ? Color(180, 34, 197, 94) : Color(200, 225, 29, 72), 1.0f);
            draw_rounded_rect(g, &stBg, &stPen, (float)pillX_hdr, 15, (float)pillW_hdr, 30, 15);
            SolidBrush dot(stats_copy.connected ? Color(255, 34, 197, 94) : Color(255, 225, 29, 72));
            g.FillEllipse(&dot, pillX_hdr + 10, 25, 10, 10);
            const wchar_t* stTxt = !stats_copy.connected
                ? L"MOTOR KAPALI"
                : (stats_copy.model_loaded ? L"MOTOR AKTIF" : L"MODEL HAZIRLANIYOR");
            g.DrawString(stTxt, -1, &fTiny, PointF((float)(pillX_hdr + 25), 23), &whiteBrush);
        }

        SolidBrush shelfBrush(g_draw_mode == 1 ? Color(255, 14, 165, 233) : Color(255, 30, 41, 59));
        draw_rounded_rect(g, &shelfBrush, &borderPen, (float)g_rc_btn_shelf.left, (float)g_rc_btn_shelf.top, (float)(g_rc_btn_shelf.right - g_rc_btn_shelf.left), 34, 8);
        const wchar_t* shelfTxt = (g_draw_mode == 1) ? (g_poly_pts.empty() ? L"Raf: Ciz" : L"Sag tik") : L"Raf Ciz";
        g.DrawString(shelfTxt, -1, &fBold, RectF((float)g_rc_btn_shelf.left, (float)g_rc_btn_shelf.top, (float)(g_rc_btn_shelf.right - g_rc_btn_shelf.left), 34), &centerFmt, &whiteBrush);

        SolidBrush cashBrush(g_draw_mode == 2 ? Color(255, 16, 185, 129) : Color(255, 30, 41, 59));
        draw_rounded_rect(g, &cashBrush, &borderPen, (float)g_rc_btn_cashier.left, (float)g_rc_btn_cashier.top, (float)(g_rc_btn_cashier.right - g_rc_btn_cashier.left), 34, 8);
        const wchar_t* cashTxt = (g_draw_mode == 2) ? (g_poly_pts.empty() ? L"Kasa: Ciz" : L"Sag tik") : L"Kasa Ciz";
        g.DrawString(cashTxt, -1, &fBold, RectF((float)g_rc_btn_cashier.left, (float)g_rc_btn_cashier.top, (float)(g_rc_btn_cashier.right - g_rc_btn_cashier.left), 34), &centerFmt, &whiteBrush);

        draw_rounded_rect(g, &redBrush, nullptr, (float)g_rc_btn_test.left, (float)g_rc_btn_test.top, (float)(g_rc_btn_test.right - g_rc_btn_test.left), 34, 8);
        g.DrawString(L"Test Uyari", -1, &fBold, RectF((float)g_rc_btn_test.left, (float)g_rc_btn_test.top, (float)(g_rc_btn_test.right - g_rc_btn_test.left), 34), &centerFmt, &whiteBrush);

        draw_rounded_rect(g, &btnSlate, &borderPen, (float)g_rc_btn_folder.left, (float)g_rc_btn_folder.top, (float)(g_rc_btn_folder.right - g_rc_btn_folder.left), 34, 8);
        g.DrawString(L"Kanitlar", -1, &fBold, RectF((float)g_rc_btn_folder.left, (float)g_rc_btn_folder.top, (float)(g_rc_btn_folder.right - g_rc_btn_folder.left), 34), &centerFmt, &cyanBrush);

        draw_rounded_rect(g, &btnSlate, &borderPen, (float)g_rc_btn_settings.left, (float)g_rc_btn_settings.top, (float)(g_rc_btn_settings.right - g_rc_btn_settings.left), 34, 8);
        g.DrawString(L"Ayarlar", -1, &fBold, RectF((float)g_rc_btn_settings.left, (float)g_rc_btn_settings.top, (float)(g_rc_btn_settings.right - g_rc_btn_settings.left), 34), &centerFmt, &whiteBrush);

        draw_rounded_rect(g, &btnSlate, &borderPen, (float)g_rc_btn_about.left, (float)g_rc_btn_about.top, (float)(g_rc_btn_about.right - g_rc_btn_about.left), 34, 8);
        g.DrawString(L"Hakkinda", -1, &fBold, RectF((float)g_rc_btn_about.left, (float)g_rc_btn_about.top, (float)(g_rc_btn_about.right - g_rc_btn_about.left), 34), &centerFmt, &mutedBrush);

        // ---------------- 1b) RED ERROR / DISCONNECT RIBBON ----------------
        int topCursor = headerH + 10;
        g_rc_btn_retry = {};
        std::wstring banner_err = !stats_copy.connected
            ? (L"Yapay zeka motoru kapali" + (!stats_copy.health_error.empty() ? (L" - " + stats_copy.health_error) : (!launch_err_copy.empty() ? (L" - " + launch_err_copy) : L"")))
            : stats_copy.health_error;
        if (!banner_err.empty()) {
            const int banH = 38;
            SolidBrush errBg(Color(235, 159, 18, 57));
            draw_rounded_rect(g, &errBg, nullptr, 14, (float)topCursor, (float)(W - 28), (float)banH, 8);
            g_rc_btn_retry = {W - 134, topCursor + 5, W - 22, topCursor + banH - 5};
            SolidBrush retryBg(Color(255, 248, 250, 252));
            draw_rounded_rect(g, &retryBg, nullptr, (float)g_rc_btn_retry.left, (float)g_rc_btn_retry.top, 112, (float)(banH - 10), 6);
            SolidBrush darkTxt(Color(255, 15, 23, 42));
            g.DrawString(L"Yeniden Dene", -1, &fBold, RectF((float)g_rc_btn_retry.left, (float)g_rc_btn_retry.top, 112, (float)(banH - 10)), &centerFmt, &darkTxt);
            StringFormat clipFmt;
            clipFmt.SetTrimming(StringTrimmingEllipsisCharacter);
            clipFmt.SetFormatFlags(StringFormatFlagsNoWrap);
            g.DrawString(banner_err.c_str(), -1, &fBold, RectF(26, (float)(topCursor + 10), (float)(W - 172), 20), &clipFmt, &whiteBrush);
            topCursor += banH + 10;
        }

        // ---------------- 2) KPI METRICS STRIP ----------------
        const int pad = 14;
        const int kpiTop = topCursor;
        const int kpiH = 70;
        const int numKpi = 5;
        float kpiGap = 10.0f;
        float kpiW = (W - pad * 2.0f - kpiGap * (numKpi - 1)) / numKpi;

        wchar_t bFps[64], bLat[96], bPer[32], bAl[32], bCat[32], bRec[48], bRecSub[64];
        swprintf_s(bFps, L"%.1f FPS", stats_copy.fps);
        swprintf_s(bLat, L"Analiz: %.1f fps | %.0f ms", stats_copy.analyze_fps, stats_copy.latency_ms);
        swprintf_s(bPer, L"%d Kisi", stats_copy.person_count);
        swprintf_s(bAl, L"%zu Uyari", alerts_copy.size());
        swprintf_s(bCat, L"%d Kontrol", caught_count);
        swprintf_s(bRec, stats_copy.recording_clips > 0 ? L"KAYIT AKTIF (%d)" : L"Hazir (15+15sn)", stats_copy.recording_clips);
        if (stats_copy.clip_queue_pending > 0) {
            swprintf_s(bRecSub, L"15+15sn | Kuyruk: %d", stats_copy.clip_queue_pending);
        } else {
            swprintf_s(bRecSub, L"15sn once + 15sn sonra");
        }

        draw_kpi_card(g, pad + (kpiW + kpiGap) * 0, (float)kpiTop, kpiW, (float)kpiH, Color(255, 56, 189, 248), L"ONIZLEME / ANALIZ", bFps, bLat, &fTiny, &fBig, &fSub);
        draw_kpi_card(g, pad + (kpiW + kpiGap) * 1, (float)kpiTop, kpiW, (float)kpiH, Color(255, 168, 85, 247), L"SAHNEDEKI KISI", bPer, stats_copy.shelf_ready ? L"Raf alani cizili" : L"Beden mesafesi modu", &fTiny, &fBig, &fSub);
        draw_kpi_card(g, pad + (kpiW + kpiGap) * 2, (float)kpiTop, kpiW, (float)kpiH, Color(255, 225, 29, 72), L"CIKIS UYARILARI", bAl, pending_count > 0 ? L"Bekleyen uyari var" : L"Sistem hazir", &fTiny, &fBig, &fSub);
        draw_kpi_card(g, pad + (kpiW + kpiGap) * 3, (float)kpiTop, kpiW, (float)kpiH, Color(255, 34, 197, 94), L"KONTROL EDILEN", bCat, stats_copy.save_face_crops ? L"Yuz kaydi: ACIK" : L"KVKK: Yuz kaydi KAPALI", &fTiny, &fBig, &fSub);
        draw_kpi_card(g, pad + (kpiW + kpiGap) * 4, (float)kpiTop, kpiW, (float)kpiH, stats_copy.recording_clips > 0 ? Color(255, 239, 68, 68) : Color(255, 14, 165, 233), L"30SN VIDEO KANIT", bRec, bRecSub, &fTiny, &fTitle, &fSub);

        // ---------------- 3) MAIN CONTENT: CAMERA + SIDEBAR ----------------
        const int sidebarW = (std::min)(340, (std::max)(280, W / 4));
        const int contentTop = kpiTop + kpiH + 10;
        const int contentH = (std::max)(220, H - contentTop - pad);
        const int camW = (std::max)(340, W - sidebarW - pad * 3);

        draw_rounded_rect(g, &cardBrush, &borderPen, (float)pad, (float)contentTop, (float)camW, (float)contentH, 12);

        int camBottomReserved = 78;

        auto liveImg = image_from_bytes(jpeg_copy);
        if (liveImg) {
            draw_image_fit(g, liveImg.get(), (float)(pad + 8), (float)(contentTop + 8), (float)(camW - 16), (float)(contentH - camBottomReserved - 8), &g_live_fit);
        } else {
            g.DrawString(L"Kameralar otomatik taraniyor ve motor hazirlaniyor...", -1, &fTitle, RectF((float)pad, (float)contentTop, (float)camW, (float)contentH), &centerFmt, &mutedBrush);
        }

        // Camera Top-Left LIVE Pill
        SolidBrush hudBg(Color(200, 9, 13, 22));
        std::wstring activeCamDisplay = sel_cam_copy.empty() ? cam_name_w : utf8_to_wide(sel_cam_copy);
        wchar_t liveHud[180];
        if (stats_copy.camera_count > 1 && sel_cam_copy.empty()) {
            swprintf_s(liveHud, L"%d KAMERA (TUMU)", stats_copy.camera_count);
        } else {
            swprintf_s(liveHud, L"%s", activeCamDisplay.c_str());
        }
        int hudW = (std::min)(camW - 28, 340);
        draw_rounded_rect(g, &hudBg, &borderPen, (float)(pad + 12), (float)(contentTop + 12), (float)hudW, 28, 8);
        SolidBrush liveDot(stats_copy.camera_connected ? (pulse ? Color(255, 34, 197, 94) : Color(120, 34, 197, 94)) : Color(255, 225, 29, 72));
        g.FillEllipse(&liveDot, pad + 22, contentTop + 21, 10, 10);
        g.DrawString(liveHud, -1, &fBold, PointF((float)(pad + 38), (float)(contentTop + 18)), &whiteBrush);

        if (stats_copy.recording_clips > 0) {
            SolidBrush recBg(Color(220, 190, 18, 60));
            draw_rounded_rect(g, &recBg, nullptr, (float)(pad + camW - 224), (float)(contentTop + 12), 212, 28, 8);
            SolidBrush recDot(pulse ? Color(255, 255, 255, 255) : Color(255, 255, 180, 180));
            g.FillEllipse(&recDot, pad + camW - 212, contentTop + 21, 10, 10);
            g.DrawString(L"30sn KANIT KAYDEDILIYOR...", -1, &fTiny, PointF((float)(pad + camW - 196), (float)(contentTop + 20)), &whiteBrush);
        }

        // Camera Status & Selector Strip (always visible: Name + Bagli/Gelmiyor + Tekrar dene + Adres yapistir)
        g_cam_tab_hits.clear();
        int barY = contentTop + contentH - 72;
        int rightActX = pad + camW - 12;
        g_rc_btn_cam_paste = {rightActX - 118, barY, rightActX, barY + 26};
        rightActX -= 124;
        g_rc_btn_cam_retry = {rightActX - 92, barY, rightActX, barY + 26};
        rightActX -= 98;

        SolidBrush pasteBg(Color(255, 2, 132, 199));
        draw_rounded_rect(g, &pasteBg, nullptr, (float)g_rc_btn_cam_paste.left, (float)g_rc_btn_cam_paste.top, 118, 26, 6);
        g.DrawString(L"+ Adres yapistir", -1, &fTiny, RectF((float)g_rc_btn_cam_paste.left, (float)g_rc_btn_cam_paste.top, 118, 26), &centerFmt, &whiteBrush);

        draw_rounded_rect(g, &btnSlate, &borderPen, (float)g_rc_btn_cam_retry.left, (float)g_rc_btn_cam_retry.top, 92, 26, 6);
        g.DrawString(L"Tekrar dene", -1, &fTiny, RectF((float)g_rc_btn_cam_retry.left, (float)g_rc_btn_cam_retry.top, 92, 26), &centerFmt, &whiteBrush);

        int cx = pad + 12;
        auto draw_cam_chip = [&](const std::string& key, const std::wstring& lbl, int status_mode) {
            // status_mode: 0=neutral (Tumu), 1=Bagli (green), 2=Gelmiyor (red)
            bool sel = (sel_cam_copy == key);
            int cw = (std::min)(185, (std::max)(66, (int)lbl.size() * 7 + 26));
            if (cx + cw > rightActX) return;
            RECT cr = {cx, barY, cx + cw, barY + 26};
            g_cam_tab_hits.push_back({cr, key});
            SolidBrush cb(
                status_mode == 2 ? (sel ? Color(255, 190, 18, 60) : Color(190, 136, 19, 55))
                                 : (sel ? Color(255, 2, 132, 199) : Color(220, 22, 30, 48))
            );
            Pen cp(status_mode == 2 ? Color(255, 244, 63, 94) : (status_mode == 1 ? Color(180, 34, 197, 94) : Color(255, 30, 41, 59)), 1.0f);
            draw_rounded_rect(g, &cb, &cp, (float)cr.left, (float)cr.top, (float)cw, 26, 6);
            if (status_mode != 0) {
                SolidBrush d(status_mode == 1 ? Color(255, 34, 197, 94) : Color(255, 255, 120, 120));
                g.FillEllipse(&d, cr.left + 8, cr.top + 9, 8, 8);
                g.DrawString(lbl.c_str(), -1, &fTiny, RectF((float)(cr.left + 18), (float)cr.top, (float)(cw - 22), 26), &centerFmt, &whiteBrush);
            } else {
                g.DrawString(lbl.c_str(), -1, &fTiny, RectF((float)cr.left, (float)cr.top, (float)cw, 26), &centerFmt, sel ? &whiteBrush : &mutedBrush);
            }
            cx += cw + 6;
        };
        if (stats_copy.camera_statuses.size() > 1 || stats_copy.camera_names.size() > 1) {
            draw_cam_chip("", L"Tumu", 0);
        }
        if (!stats_copy.camera_statuses.empty()) {
            for (const auto& cs : stats_copy.camera_statuses) {
                std::wstring chipLbl = utf8_to_wide(cs.name + " (" + cs.status + ")");
                draw_cam_chip(cs.name, chipLbl, cs.connected ? 1 : 2);
            }
        } else {
            for (const auto& cname : stats_copy.camera_names) {
                draw_cam_chip(cname, utf8_to_wide(cname), stats_copy.camera_connected ? 1 : 2);
            }
        }

        // Camera Bottom Model Pill
        wchar_t modelHud[240];
        swprintf_s(modelHud, L"Model: %s  |  Motor: %s  |  Akis: %s", stats_copy.model_name.c_str(), stats_copy.infer_backend.c_str(), g_mjpeg_active.load() ? L"MJPEG" : L"Yedek HTTP");
        int pillW = (std::min)(camW - 24, 560);
        draw_rounded_rect(g, &hudBg, &borderPen, (float)(pad + 12), (float)(contentTop + contentH - 38), (float)pillW, 26, 7);
        g.DrawString(modelHud, -1, &fSub, PointF((float)(pad + 22), (float)(contentTop + contentH - 32)), &cyanBrush);

        if (g_dragging) {
            int x1 = (std::min)(g_drag_a.x, g_drag_b.x);
            int y1 = (std::min)(g_drag_a.y, g_drag_b.y);
            int x2 = (std::max)(g_drag_a.x, g_drag_b.x);
            int y2 = (std::max)(g_drag_a.y, g_drag_b.y);
            Pen shelfPen(Color(255, 251, 191, 36), 2.0f);
            g.DrawRectangle(&shelfPen, x1, y1, (std::max)(1, x2 - x1), (std::max)(1, y2 - y1));
        }
        if (!g_poly_pts.empty()) {
            Pen polyPen(Color(255, 251, 191, 36), 2.0f);
            SolidBrush ptBrush(Color(255, 56, 189, 248));
            for (size_t i = 0; i < g_poly_pts.size(); ++i) {
                g.FillEllipse(&ptBrush, g_poly_pts[i].x - 4, g_poly_pts[i].y - 4, 8, 8);
                if (i + 1 < g_poly_pts.size()) {
                    g.DrawLine(&polyPen, g_poly_pts[i].x, g_poly_pts[i].y, g_poly_pts[i + 1].x, g_poly_pts[i + 1].y);
                }
            }
            if (g_poly_pts.size() >= 3) {
                g.DrawLine(&polyPen, g_poly_pts.back().x, g_poly_pts.back().y, g_poly_pts.front().x, g_poly_pts.front().y);
            }
        }

        // ---------------- 4) RIGHT SIDEBAR: INCIDENT PANEL ----------------
        int sideX = pad * 2 + camW;
        draw_rounded_rect(g, &cardBrush, &borderPen, (float)sideX, (float)contentTop, (float)sidebarW, (float)contentH, 12);
        g.DrawString(L"Tespit & Kanit Gecmisi", -1, &fTitle, PointF((float)(sideX + 14), (float)(contentTop + 12)), &whiteBrush);

        int tabY = contentTop + 40;
        int tabW = (sidebarW - 36) / 3;
        g_rc_tab_all = {sideX + 12, tabY, sideX + 12 + tabW, tabY + 26};
        g_rc_tab_pending = {sideX + 18 + tabW, tabY, sideX + 18 + tabW * 2, tabY + 26};
        g_rc_tab_caught = {sideX + 24 + tabW * 2, tabY, sideX + sidebarW - 12, tabY + 26};

        auto draw_tab = [&](RECT r, const wchar_t* txt, bool active) {
            SolidBrush tb(active ? Color(255, 37, 99, 235) : Color(255, 22, 30, 48));
            draw_rounded_rect(g, &tb, nullptr, (float)r.left, (float)r.top, (float)(r.right - r.left), 26, 6);
            g.DrawString(txt, -1, &fTiny, RectF((float)r.left, (float)r.top, (float)(r.right - r.left), 26), &centerFmt, active ? &whiteBrush : &mutedBrush);
        };
        draw_tab(g_rc_tab_all, L"Tumu", g_filter_mode == 0);
        draw_tab(g_rc_tab_pending, L"Bekleyen", g_filter_mode == 1);
        draw_tab(g_rc_tab_caught, L"Yakalanan", g_filter_mode == 2);

        g.DrawLine(&borderPen, sideX, tabY + 34, sideX + sidebarW, tabY + 34);

        g_sidebar_item_hits.clear();
        int y = tabY + 42;
        int shown = 0;
        for (size_t i = 0; i < alerts_copy.size() && y + 84 < contentTop + contentH; ++i) {
            const auto& a = alerts_copy[i];
            if (g_filter_mode == 1 && a.status != L"pending") continue;
            if (g_filter_mode == 2 && a.status != L"caught") continue;
            ++shown;

            RECT itemRc = {sideX + 10, y, sideX + sidebarW - 10, y + 78};
            g_sidebar_item_hits.push_back({itemRc, (int)i});

            SolidBrush itemBg(Color(255, 22, 30, 48));
            Pen itemBorder(a.status == L"pending" ? Color(200, 225, 29, 72) : (a.status == L"caught" ? Color(180, 34, 197, 94) : Color(255, 38, 50, 74)), 1.5f);
            draw_rounded_rect(g, &itemBg, &itemBorder, (float)itemRc.left, (float)itemRc.top, (float)(itemRc.right - itemRc.left), 78, 9);

            SolidBrush thumbBg(Color(255, 0, 0, 0));
            draw_rounded_rect(g, &thumbBg, nullptr, (float)(itemRc.left + 8), (float)(y + 7), 64, 64, 7);
            const std::wstring& thumbPath = !a.face_image_path.empty() ? a.face_image_path : a.body_image_path;
            if (Image* thumb = get_cached_image(thumbPath)) {
                draw_image_fit(g, thumb, (float)(itemRc.left + 8), (float)(y + 7), 64, 64, nullptr);
            }

            int tx = itemRc.left + 78;
            g.DrawString(a.timestamp.c_str(), -1, &fTiny, PointF((float)tx, (float)(y + 7)), &mutedBrush);
            g.DrawString(a.reason.c_str(), -1, &fBold, RectF((float)tx, (float)(y + 22), (float)(sidebarW - 104), 30.0f), nullptr, &whiteBrush);

            wchar_t meta[110];
            const wchar_t* vtag = (a.video_status == L"ready")
                ? L"30sn MP4 Hazir"
                : ((a.video_status == L"queued_drop") ? L"Kuyruk Dolu" : L"30sn Video Kaydediliyor");
            swprintf_s(meta, L"%%%.0f  |  %s", a.confidence, vtag);
            g.DrawString(meta, -1, &fTiny, PointF((float)tx, (float)(y + 56)), a.video_status == L"ready" ? &cyanBrush : &amberBrush);

            y += 86;
        }
        if (shown == 0) {
            g.DrawString(L"Bu filtrede uyari bulunmuyor.", -1, &fSub, RectF((float)sideX, (float)(tabY + 80), (float)sidebarW, 40), &centerFmt, &mutedBrush);
        }

        // ---------------- 5) ALERT MODAL (30s 15+15s Video + Semi-Automatic Advisory) ----------------
        if (active_alert_idx >= 0 && active_alert_idx < (int)alerts_copy.size()) {
            const auto& al = alerts_copy[active_alert_idx];
            SolidBrush dimBrush(Color(210, 4, 7, 14));
            g.FillRectangle(&dimBrush, 0, 0, W, H);

            int pw = (std::min)(1000, W - 44);
            int ph = (std::min)(560, H - 44);
            int px = (W - pw) / 2;
            int py = (H - ph) / 2;

            SolidBrush popBg(Color(255, 16, 22, 36));
            Pen popBorder(pulse ? Color(255, 245, 158, 11) : Color(255, 217, 119, 6), 3.0f);
            draw_rounded_rect(g, &popBg, &popBorder, (float)px, (float)py, (float)pw, (float)ph, 16);

            LinearGradientBrush alertGrad(Point(px, py), Point(px + pw, py + 64), Color(255, 180, 83, 9), Color(255, 120, 53, 15));
            draw_rounded_rect(g, &alertGrad, nullptr, (float)px, (float)py, (float)pw, 64, 14);
            g.DrawString(L"Urun bedene alindi. Cikista kontrol edin.", -1, &fAlertTitle, PointF((float)(px + 22), (float)(py + 10)), &whiteBrush);
            g.DrawString(L"Yari otomatik uyari: Odeme ve cikis kontrolu guvenlige aittir. 30sn (15+15sn) kanit kaydi.", -1, &fSub, PointF((float)(px + 24), (float)(py + 40)), &whiteBrush);

            g_rc_popup_close = {px + pw - 44, py + 15, px + pw - 14, py + 45};
            g.DrawString(L"X", -1, &fTitle, RectF((float)g_rc_popup_close.left, (float)g_rc_popup_close.top, 30, 30), &centerFmt, &whiteBrush);

            int innerTop = py + 80;
            int innerH = ph - 98;
            int colGap = 14;
            int bodyW = (int)(pw * 0.34);
            int faceW = (int)(pw * 0.27);
            int infoW = pw - bodyW - faceW - colGap * 2 - 40;

            int bodyX = px + 20;
            int faceX = bodyX + bodyW + colGap;
            int infoX = faceX + faceW + colGap;

            SolidBrush blackBg(Color(255, 5, 8, 14));
            Pen imgBorder(Color(255, 51, 65, 85), 1.5f);

            g.DrawString(L"VUCUT FOTOGRAFI (TAM BOY)", -1, &fTiny, PointF((float)bodyX, (float)innerTop), &cyanBrush);
            draw_rounded_rect(g, &blackBg, &imgBorder, (float)bodyX, (float)(innerTop + 20), (float)bodyW, (float)(innerH - 20), 10);
            if (Image* bodyImg = get_cached_image(al.body_image_path)) {
                draw_image_fit(g, bodyImg, (float)(bodyX + 6), (float)(innerTop + 26), (float)(bodyW - 12), (float)(innerH - 32), nullptr);
            }

            g.DrawString(L"YUZ YAKIN CEKIM (KVKK)", -1, &fTiny, PointF((float)faceX, (float)innerTop), &amberBrush);
            draw_rounded_rect(g, &blackBg, &imgBorder, (float)faceX, (float)(innerTop + 20), (float)faceW, (float)(innerH - 20), 10);
            if (!al.face_image_path.empty()) {
                if (Image* faceImg = get_cached_image(al.face_image_path)) {
                    draw_image_fit(g, faceImg, (float)(faceX + 6), (float)(innerTop + 26), (float)(faceW - 12), (float)(innerH - 32), nullptr);
                }
            } else {
                StringFormat wrapC;
                wrapC.SetAlignment(StringAlignmentCenter);
                wrapC.SetLineAlignment(StringAlignmentCenter);
                g.DrawString(L"Yuz yakin cekimi\nKVKK varsayilani\ngeregi kapali.", -1, &fSub, RectF((float)(faceX + 12), (float)(innerTop + 24), (float)(faceW - 24), (float)(innerH - 28)), &wrapC, &mutedBrush);
            }

            int cy = innerTop;
            g.DrawString(L"KAMERA", -1, &fTiny, PointF((float)infoX, (float)cy), &mutedBrush);
            g.DrawString(al.camera_name.c_str(), -1, &fAlertBody, PointF((float)infoX, (float)(cy + 15)), &whiteBrush);
            cy += 44;

            g.DrawString(L"ZAMAN & GUVEN", -1, &fTiny, PointF((float)infoX, (float)cy), &mutedBrush);
            wchar_t tz[96];
            swprintf_s(tz, L"%s  |  %%%.1f", al.timestamp.c_str(), al.confidence);
            g.DrawString(tz, -1, &fAlertBody, PointF((float)infoX, (float)(cy + 15)), &cyanBrush);
            cy += 44;

            g.DrawString(L"TESPIT NEDENI", -1, &fTiny, PointF((float)infoX, (float)cy), &mutedBrush);
            g.DrawString(al.reason.c_str(), -1, &fAlertBody, RectF((float)infoX, (float)(cy + 15), (float)infoW, 44.0f), nullptr, &whiteBrush);
            cy += 64;

            bool vReady = (al.video_status == L"ready");
            bool vDrop = (al.video_status == L"queued_drop");
            SolidBrush vBg(vReady ? Color(40, 34, 197, 94) : Color(45, 245, 158, 11));
            Pen vPen(vReady ? Color(200, 34, 197, 94) : Color(200, 245, 158, 11), 1.0f);
            draw_rounded_rect(g, &vBg, &vPen, (float)infoX, (float)cy, (float)infoW, 36, 8);
            wchar_t vMsg[96];
            if (vReady) swprintf_s(vMsg, L"30sn Kanit Videosu Hazir (%.0fsn MP4)", al.video_duration_sec > 0 ? al.video_duration_sec : 30.0);
            else if (vDrop) swprintf_s(vMsg, L"Kayit kuyrugu dolu (video atlandi)");
            else swprintf_s(vMsg, L"30sn Kanit Videosu Kaydediliyor...");
            g.DrawString(vMsg, -1, &fBold, PointF((float)(infoX + 12), (float)(cy + 10)), vReady ? &greenBrush : &amberBrush);

            int bH = 36;
            int bGap = 8;
            int b4Y = py + ph - 18 - bH;
            int b3Y = b4Y - bH - bGap;
            int b2Y = b3Y - bH - bGap;
            int b1Y = b2Y - bH - bGap;

            g_rc_popup_video = {infoX, b1Y, infoX + infoW, b1Y + bH};
            g_rc_popup_caught = {infoX, b2Y, infoX + infoW, b2Y + bH};
            g_rc_popup_false = {infoX, b3Y, infoX + infoW, b3Y + bH};
            g_rc_popup_folder = {infoX, b4Y, infoX + infoW, b4Y + bH};

            SolidBrush blueBtn(vReady ? Color(255, 2, 132, 199) : Color(255, 51, 65, 85));
            draw_rounded_rect(g, &blueBtn, nullptr, (float)infoX, (float)b1Y, (float)infoW, (float)bH, 8);
            g.DrawString(vReady ? L"30sn Kanit Videosunu Izle (MP4)" : (vDrop ? L"Video Kaydi Atlandi" : L"30sn Video Kaydediliyor..."), -1, &fBold, RectF((float)infoX, (float)b1Y, (float)infoW, (float)bH), &centerFmt, &whiteBrush);

            draw_rounded_rect(g, &greenBrush, nullptr, (float)infoX, (float)b2Y, (float)infoW, (float)bH, 8);
            g.DrawString(L"Cikista Kontrol Edildi / Onayla", -1, &fBold, RectF((float)infoX, (float)b2Y, (float)infoW, (float)bH), &centerFmt, &whiteBrush);

            SolidBrush amberBtn(Color(255, 180, 83, 9));
            draw_rounded_rect(g, &amberBtn, nullptr, (float)infoX, (float)b3Y, (float)infoW, (float)bH, 8);
            g.DrawString(L"Yanlis Alarm Olarak Isaretle", -1, &fBold, RectF((float)infoX, (float)b3Y, (float)infoW, (float)bH), &centerFmt, &whiteBrush);

            draw_rounded_rect(g, &btnSlate, &borderPen, (float)infoX, (float)b4Y, (float)infoW, (float)bH, 8);
            g.DrawString(L"Kanit Klasorunu Ac", -1, &fBold, RectF((float)infoX, (float)b4Y, (float)infoW, (float)bH), &centerFmt, &cyanBrush);
        }
    }

    BitBlt(hdc, 0, 0, W, H, memDC, 0, 0, SRCCOPY);
    SelectObject(memDC, oldBmp);
    DeleteObject(memBmp);
    DeleteDC(memDC);
}

// ---------------------------------------------------------------------------
// About Dialog (Honest Measured Table + Local/KVKK Info)
// ---------------------------------------------------------------------------
static void open_about_dialog(HWND parent) {
    bool face_on = false;
    std::wstring alerts_dir;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        face_on = g_stats.save_face_crops;
        alerts_dir = g_stats.alerts_dir;
    }
    if (alerts_dir.empty()) alerts_dir = get_program_data_root() + L"\\alerts";

    std::wstring msg =
        L"Gelistirici hicbir hukuki sureci ustlenmez ve hicbir hukuki sorumlulugu kabul etmez.\n\n"
        L"Ghost Detection Pro — Surum " + std::wstring(kAppVersionW) + L"\n\n"
        L"• Yari otomatik calisir: Hirsiz ilan etmez; cikista kontrol uyarisi verir.\n"
        L"• Tamamen yerel calisir; buluta goruntu veya veri gitmez.\n"
        L"• Yuz yakin cekim kaydi (KVKK): " + std::wstring(face_on ? L"ACIK" : L"KAPALI (varsayilan)") + L"\n"
        L"• Kanit videosu: 30 saniye (15 sn once + 15 sn sonra MP4, 8 FPS)\n"
        L"• Kanit saklama: 14 gun veya 2 GB otomatik temizlik (feedback/ arsivi korunur)\n"
        L"• Kanit klasoru: " + alerts_dir + L"\n\n"
        L"Olculmus Gercek Performans (Canli Karar Yolu):\n"
        L"  - Kisa 182 klip: yakalama %89,1 | yanlis alarm %18,9\n"
        L"  - DCSASS 889 klip: yakalama %35,5 | yanlis alarm %8,4 | kesinlik %46,6\n"
        L"    (Siki zamansal esik: yakalama %5,3 | yanlis alarm %0,3)\n"
        L"  - Gorulmemis 256 klip: yakalama %34,7 | yanlis alarm %4,4\n"
        L"  - SD2 uzun 276 klip: yakalama %1,8 | yanlis alarm %0\n"
        L"  - 200 klip ham: yakalama %76 | yanlis alarm %27";

    MessageBoxW(parent, msg.c_str(), L"Ghost Detection Hakkinda (v2.1.0)", MB_OK | MB_ICONINFORMATION);
}

// ---------------------------------------------------------------------------
// Single-Box Camera Paste & 3s Preview Dialog ("Adres yapistir")
// ---------------------------------------------------------------------------
static HWND g_paste_hwnd = nullptr;
static HWND g_paste_edit = nullptr;
static HWND g_paste_name = nullptr;
static HWND g_paste_status = nullptr;
static std::wstring g_paste_status_msg;

static LRESULT CALLBACK PasteCamWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            CreateWindowW(L"STATIC", L"Adres yapistir (0, rtsp://kullanici:sifre@ip:554/... veya video dosyasi):", WS_VISIBLE | WS_CHILD, 16, 14, 440, 20, hwnd, nullptr, nullptr, nullptr);
            g_paste_edit = CreateWindowW(L"EDIT", L"", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL, 16, 38, 434, 26, hwnd, nullptr, nullptr, nullptr);
            CreateWindowW(L"STATIC", L"Kamera Adi (bos birakilirsa otomatik atanir):", WS_VISIBLE | WS_CHILD, 16, 74, 440, 20, hwnd, nullptr, nullptr, nullptr);
            g_paste_name = CreateWindowW(L"EDIT", L"", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL, 16, 96, 434, 26, hwnd, nullptr, nullptr, nullptr);
            g_paste_status = CreateWindowW(L"STATIC", L"Kaydedince 3 sn onizleme denenir. Gelmezse eski yayin bozulmaz.", WS_VISIBLE | WS_CHILD, 16, 134, 434, 34, hwnd, nullptr, nullptr, nullptr);
            CreateWindowW(L"BUTTON", L"Baglan ve Ekle (3sn)", WS_VISIBLE | WS_CHILD | BS_DEFPUSHBUTTON, 16, 178, 175, 34, hwnd, (HMENU)3001, nullptr, nullptr);
            CreateWindowW(L"BUTTON", L"Kapat", WS_VISIBLE | WS_CHILD, 204, 178, 100, 34, hwnd, (HMENU)3002, nullptr, nullptr);
            return 0;
        }
        case WM_PROBE_RESULT: {
            bool ok = (wp != 0);
            if (g_paste_status) {
                SetWindowTextW(g_paste_status, g_paste_status_msg.c_str());
            }
            if (ok) {
                g_mjpeg_restart.store(true);
                DestroyWindow(hwnd);
            }
            return 0;
        }
        case WM_COMMAND: {
            if (LOWORD(wp) == 3001) {
                wchar_t bsrc[512], bname[256];
                GetWindowTextW(g_paste_edit, bsrc, 512);
                GetWindowTextW(g_paste_name, bname, 256);
                std::string s_src = wide_to_utf8(bsrc);
                std::string s_name = wide_to_utf8(bname);
                if (s_src.empty()) {
                    SetWindowTextW(g_paste_status, L"Lutfen 0, rtsp://... veya dosya yolu yapistirin.");
                    return 0;
                }
                SetWindowTextW(g_paste_status, L"3 saniye onizleme deneniyor...");
                HWND target_wnd = hwnd;
                std::thread([target_wnd, s_src, s_name]() {
                    json body = {{"source", s_src}, {"camera_name", s_name}, {"save_if_ok", true}};
                    auto resp = ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/probe", body.dump(), 4500);
                    bool ok = false;
                    if (resp.ok) {
                        try {
                            json rj = json::parse(resp.text());
                            ok = rj.value("ok", false);
                        } catch (...) {
                        }
                    }
                    g_paste_status_msg = ok ? L"Goruntu alindi ve kamera eklendi." : L"Goruntu gelmedi";
                    if (IsWindow(target_wnd)) {
                        PostMessageW(target_wnd, WM_PROBE_RESULT, ok ? 1 : 0, 0);
                    }
                }).detach();
                return 0;
            }
            if (LOWORD(wp) == 3002) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_DESTROY:
            g_paste_hwnd = nullptr;
            g_paste_status = nullptr;
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_paste_camera_window(HWND parent) {
    if (g_paste_hwnd) {
        SetForegroundWindow(g_paste_hwnd);
        return;
    }
    static bool registered = false;
    if (!registered) {
        WNDCLASSW wc = {};
        wc.lpfnWndProc = PasteCamWndProc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"GhostPasteCamWnd";
        wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
        RegisterClassW(&wc);
        registered = true;
    }
    g_paste_hwnd = CreateWindowExW(
        WS_EX_DLGMODALFRAME,
        L"GhostPasteCamWnd",
        L"Kamera Adresi Yapistir",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, 480, 265,
        parent, nullptr, GetModuleHandleW(nullptr), nullptr
    );
}

// ---------------------------------------------------------------------------
// Native Settings Window (3-Tier Sensitivity, KVKK Face-Off, Telegram — NO model/imgsz/step)
// ---------------------------------------------------------------------------
static HWND g_settings_hwnd = nullptr;
static HWND g_combo_tier = nullptr;
static HWND g_chk_sound = nullptr;
static HWND g_chk_face = nullptr;
static HWND g_edit_tg_token = nullptr;
static HWND g_edit_tg_chat = nullptr;

static LRESULT CALLBACK SettingsWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            AppConfig snap;
            {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                snap = g_config;
            }
            CreateWindowW(L"STATIC", L"Hassasiyet Seviyesi (Varsayilan: Orta):", WS_VISIBLE | WS_CHILD, 16, 14, 240, 20, hwnd, nullptr, nullptr, nullptr);
            g_combo_tier = CreateWindowW(L"COMBOBOX", nullptr, WS_VISIBLE | WS_CHILD | CBS_DROPDOWNLIST | WS_VSCROLL, 16, 36, 210, 110, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(g_combo_tier, CB_ADDSTRING, 0, (LPARAM)L"Dusuk (Az uyari)");
            SendMessageW(g_combo_tier, CB_ADDSTRING, 0, (LPARAM)L"Orta (Varsayilan)");
            SendMessageW(g_combo_tier, CB_ADDSTRING, 0, (LPARAM)L"Yuksek (Daha hassas)");
            int tier_idx = (snap.sensitivity_tier == "low") ? 0 : (snap.sensitivity_tier == "high" ? 2 : 1);
            SendMessageW(g_combo_tier, CB_SETCURSEL, tier_idx, 0);

            CreateWindowW(L"STATIC", L"Raf cizilirse sadece rafa uzanan el sayilir.", WS_VISIBLE | WS_CHILD, 16, 70, 434, 20, hwnd, nullptr, nullptr, nullptr);

            g_chk_sound = CreateWindowW(L"BUTTON", L"Sesli Uyari Aktif", WS_VISIBLE | WS_CHILD | BS_AUTOCHECKBOX, 16, 102, 230, 22, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(g_chk_sound, BM_SETCHECK, snap.sound_enabled ? BST_CHECKED : BST_UNCHECKED, 0);

            g_chk_face = CreateWindowW(L"BUTTON", L"Yuz yakin cekimini kaydet (KVKK - varsayilan kapali)", WS_VISIBLE | WS_CHILD | BS_AUTOCHECKBOX, 16, 132, 434, 22, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(g_chk_face, BM_SETCHECK, snap.save_face_crops ? BST_CHECKED : BST_UNCHECKED, 0);

            CreateWindowW(L"STATIC", snap.telegram_configured ? L"Telegram Bot Token (kayitli; degistirmek icin yeni token girin):" : L"Telegram Bot Token (istege bagli, yalniz govde fotografi gider):", WS_VISIBLE | WS_CHILD, 16, 170, 440, 20, hwnd, nullptr, nullptr, nullptr);
            g_edit_tg_token = CreateWindowW(L"EDIT", L"", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL | ES_PASSWORD, 16, 192, 250, 26, hwnd, nullptr, nullptr, nullptr);

            CreateWindowW(L"STATIC", L"Telegram Sohbet ID:", WS_VISIBLE | WS_CHILD, 278, 170, 175, 20, hwnd, nullptr, nullptr, nullptr);
            g_edit_tg_chat = CreateWindowW(L"EDIT", utf8_to_wide(snap.telegram_chat_id).c_str(), WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL, 278, 192, 172, 26, hwnd, nullptr, nullptr, nullptr);

            CreateWindowW(L"BUTTON", L"Kaydet ve Uygula", WS_VISIBLE | WS_CHILD | BS_DEFPUSHBUTTON, 16, 238, 165, 34, hwnd, (HMENU)1001, nullptr, nullptr);
            CreateWindowW(L"BUTTON", L"+ Kamera Ekle", WS_VISIBLE | WS_CHILD, 192, 238, 135, 34, hwnd, (HMENU)1003, nullptr, nullptr);
            CreateWindowW(L"BUTTON", L"Iptal", WS_VISIBLE | WS_CHILD, 338, 238, 112, 34, hwnd, (HMENU)1002, nullptr, nullptr);
            return 0;
        }
        case WM_COMMAND: {
            if (LOWORD(wp) == 1003) {
                open_paste_camera_window(g_hwnd);
                return 0;
            }
            if (LOWORD(wp) == 1001) {
                wchar_t b_tgtok[256], b_tgchat[128];
                GetWindowTextW(g_edit_tg_token, b_tgtok, 256);
                GetWindowTextW(g_edit_tg_chat, b_tgchat, 128);

                int sel_t = (int)SendMessageW(g_combo_tier, CB_GETCURSEL, 0, 0);
                std::string tier = (sel_t == 0) ? "low" : (sel_t == 2 ? "high" : "medium");
                bool snd = (SendMessageW(g_chk_sound, BM_GETCHECK, 0, 0) == BST_CHECKED);
                bool face = (SendMessageW(g_chk_face, BM_GETCHECK, 0, 0) == BST_CHECKED);

                std::string s_tgtok = wide_to_utf8(b_tgtok);
                std::string s_tgchat = wide_to_utf8(b_tgchat);

                json patch = {
                    {"first_run_done", true},
                    {"sensitivity_tier", tier},
                    {"sound_enabled", snd},
                    {"save_face_crops", face},
                    {"telegram_chat_id", s_tgchat}
                };
                if (!s_tgtok.empty()) patch["telegram_bot_token"] = s_tgtok;

                {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    g_config.sensitivity_tier = tier;
                    g_config.sound_enabled = snd;
                    g_config.save_face_crops = face;
                    g_config.telegram_chat_id = s_tgchat;
                    if (!s_tgtok.empty()) g_config.telegram_configured = true;
                    g_stats.save_face_crops = face;
                }

                std::string body = patch.dump();
                std::thread([body]() {
                    ghost::http_post_json(L"127.0.0.1", 8765, L"/config", body);
                }).detach();

                DestroyWindow(hwnd);
                return 0;
            } else if (LOWORD(wp) == 1002) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_DESTROY:
            g_settings_hwnd = nullptr;
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_settings_window(HWND parent) {
    if (g_settings_hwnd) {
        SetForegroundWindow(g_settings_hwnd);
        return;
    }
    static bool registered = false;
    if (!registered) {
        WNDCLASSW wc = {};
        wc.lpfnWndProc = SettingsWndProc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"GhostSettingsWnd";
        wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
        RegisterClassW(&wc);
        registered = true;
    }
    g_settings_hwnd = CreateWindowExW(
        WS_EX_DLGMODALFRAME,
        L"GhostSettingsWnd",
        L"Guvenlik Ayarlari (v2.1.0)",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, 482, 330,
        parent, nullptr, GetModuleHandleW(nullptr), nullptr
    );
}

static void open_alerts_folder() {
    std::wstring dir;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        dir = g_stats.alerts_dir;
    }
    if (dir.empty()) dir = get_program_data_root() + L"\\alerts";
    CreateDirectoryW(dir.c_str(), nullptr);
    ShellExecuteW(nullptr, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

static void post_alert_feedback(const std::string& alert_id, const std::string& verdict) {
    if (alert_id.empty()) return;
    std::wstring path = L"/alerts/" + utf8_to_wide(alert_id) + L"/feedback";
    json body = {{"verdict", verdict}};
    ghost::http_post_json(L"127.0.0.1", 8765, path, body.dump());
}

static void post_drawn_polygon(std::vector<POINT> pts, int mode) {
    RECT fit = g_live_fit;
    int w = fit.right - fit.left;
    int h = fit.bottom - fit.top;
    if (w < 2 || h < 2 || pts.size() < 3) return;
    auto clamp01 = [](double v) { return (std::max)(0.0, (std::min)(1.0, v)); };
    std::string name;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        name = g_selected_camera.empty() ? g_config.camera_name : g_selected_camera;
    }
    json jpts = json::array();
    for (const auto& p : pts) {
        jpts.push_back({clamp01((double)(p.x - fit.left) / w), clamp01((double)(p.y - fit.top) / h)});
    }
    if (mode == 2) {
        json body = {{"camera_name", name}, {"kind", "cashier"}, {"polygons", json::array({jpts})}};
        ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
    } else {
        json body = {{"camera_name", name}, {"points", jpts}};
        ghost::http_post_json(L"127.0.0.1", 8765, L"/shelf", body.dump());
    }
}

static void post_drawn_rect(int mode) {
    RECT fit = g_live_fit;
    int w = fit.right - fit.left;
    int h = fit.bottom - fit.top;
    if (w < 2 || h < 2) return;
    auto clamp01 = [](double v) { return (std::max)(0.0, (std::min)(1.0, v)); };
    std::string name;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        name = g_selected_camera.empty() ? g_config.camera_name : g_selected_camera;
    }
    double x1 = clamp01((double)((std::min)(g_drag_a.x, g_drag_b.x) - fit.left) / w);
    double y1 = clamp01((double)((std::min)(g_drag_a.y, g_drag_b.y) - fit.top) / h);
    double x2 = clamp01((double)((std::max)(g_drag_a.x, g_drag_b.x) - fit.left) / w);
    double y2 = clamp01((double)((std::max)(g_drag_a.y, g_drag_b.y) - fit.top) / h);
    if (mode == 2) {
        json poly = json::array({{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}});
        json body = {{"camera_name", name}, {"kind", "cashier"}, {"polygons", json::array({poly})}};
        ghost::http_post_json(L"127.0.0.1", 8765, L"/zones", body.dump());
    } else {
        json body = {{"camera_name", name}, {"x1", x1}, {"y1", y1}, {"x2", x2}, {"y2", y2}};
        ghost::http_post_json(L"127.0.0.1", 8765, L"/shelf", body.dump());
    }
}

// ---------------------------------------------------------------------------
// Main Window Procedure
// ---------------------------------------------------------------------------
static LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
            mmi->ptMinTrackSize.x = 980;
            mmi->ptMinTrackSize.y = 620;
            return 0;
        }
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            render_ui(hwnd, hdc);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_ERASEBKGND:
            return 1;
        case WM_LBUTTONDOWN: {
            POINT pt = {(short)LOWORD(lp), (short)HIWORD(lp)};
            int active_idx = -1;
            {
                std::lock_guard<std::mutex> lock(g_state_mutex);
                active_idx = g_active_alert_index;
            }

            if (active_idx >= 0) {
                if (PtInRect(&g_rc_popup_video, pt)) {
                    std::wstring vpath, vstatus;
                    {
                        std::lock_guard<std::mutex> lock(g_state_mutex);
                        if (g_active_alert_index >= 0 && g_active_alert_index < (int)g_alerts.size()) {
                            vpath = g_alerts[g_active_alert_index].video_path;
                            vstatus = g_alerts[g_active_alert_index].video_status;
                        }
                    }
                    if (vstatus == L"ready" && !vpath.empty()) {
                        ShellExecuteW(nullptr, L"open", vpath.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    }
                } else if (PtInRect(&g_rc_popup_caught, pt)) {
                    std::string aid;
                    {
                        std::lock_guard<std::mutex> lock(g_state_mutex);
                        if (g_active_alert_index >= 0 && g_active_alert_index < (int)g_alerts.size()) {
                            g_alerts[g_active_alert_index].status = L"caught";
                            aid = g_alerts[g_active_alert_index].id;
                        }
                        g_active_alert_index = -1;
                    }
                    if (!aid.empty()) std::thread([aid]() { post_alert_feedback(aid, "confirmed"); }).detach();
                } else if (PtInRect(&g_rc_popup_false, pt)) {
                    std::string aid;
                    {
                        std::lock_guard<std::mutex> lock(g_state_mutex);
                        if (g_active_alert_index >= 0 && g_active_alert_index < (int)g_alerts.size()) {
                            g_alerts[g_active_alert_index].status = L"false_alarm";
                            aid = g_alerts[g_active_alert_index].id;
                        }
                        g_active_alert_index = -1;
                    }
                    if (!aid.empty()) std::thread([aid]() { post_alert_feedback(aid, "false_alarm"); }).detach();
                } else if (PtInRect(&g_rc_popup_folder, pt)) {
                    open_alerts_folder();
                } else if (PtInRect(&g_rc_popup_close, pt)) {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    g_active_alert_index = -1;
                }
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }

            if (g_rc_btn_retry.right > g_rc_btn_retry.left && PtInRect(&g_rc_btn_retry, pt)) {
                std::thread([]() {
                    start_ai_engine(true);
                    load_local_api_token();
                    fetch_server_config_once();
                    g_mjpeg_restart.store(true);
                }).detach();
                return 0;
            }
            if (PtInRect(&g_rc_btn_about, pt)) {
                open_about_dialog(hwnd);
                return 0;
            }
            if (PtInRect(&g_rc_btn_shelf, pt)) {
                g_draw_mode = (g_draw_mode == 1) ? 0 : 1;
                g_dragging = false;
                g_poly_pts.clear();
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            if (PtInRect(&g_rc_btn_cashier, pt)) {
                g_draw_mode = (g_draw_mode == 2) ? 0 : 2;
                g_dragging = false;
                g_poly_pts.clear();
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            if (g_draw_mode > 0 && PtInRect(&g_live_fit, pt)) {
                g_dragging = true;
                g_drag_a = pt;
                g_drag_b = pt;
                SetCapture(hwnd);
                return 0;
            }
            if (PtInRect(&g_rc_btn_cam_paste, pt)) {
                open_paste_camera_window(hwnd);
                return 0;
            }
            if (PtInRect(&g_rc_btn_cam_retry, pt)) {
                std::string cam;
                {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    cam = g_selected_camera;
                }
                std::thread([cam]() {
                    json body = {{"camera_name", cam}};
                    ghost::http_post_json(L"127.0.0.1", 8765, L"/cameras/retry", body.dump());
                    g_mjpeg_restart.store(true);
                }).detach();
                return 0;
            }
            if (PtInRect(&g_rc_btn_test, pt)) {
                std::thread([]() {
                    ghost::http_post_json(L"127.0.0.1", 8765, L"/test-alert", "{}");
                }).detach();
                return 0;
            }
            if (PtInRect(&g_rc_btn_folder, pt)) {
                open_alerts_folder();
                return 0;
            }
            if (PtInRect(&g_rc_btn_settings, pt)) {
                open_settings_window(hwnd);
                return 0;
            }
            for (const auto& ch : g_cam_tab_hits) {
                if (PtInRect(&ch.first, pt)) {
                    {
                        std::lock_guard<std::mutex> lock(g_state_mutex);
                        g_selected_camera = ch.second;
                    }
                    g_mjpeg_restart.store(true);
                    InvalidateRect(hwnd, nullptr, FALSE);
                    return 0;
                }
            }
            if (PtInRect(&g_rc_tab_all, pt)) { g_filter_mode = 0; InvalidateRect(hwnd, nullptr, FALSE); return 0; }
            if (PtInRect(&g_rc_tab_pending, pt)) { g_filter_mode = 1; InvalidateRect(hwnd, nullptr, FALSE); return 0; }
            if (PtInRect(&g_rc_tab_caught, pt)) { g_filter_mode = 2; InvalidateRect(hwnd, nullptr, FALSE); return 0; }

            for (const auto& hit : g_sidebar_item_hits) {
                if (PtInRect(&hit.first, pt)) {
                    std::lock_guard<std::mutex> lock(g_state_mutex);
                    if (hit.second >= 0 && hit.second < (int)g_alerts.size()) {
                        g_active_alert_index = hit.second;
                    }
                    InvalidateRect(hwnd, nullptr, FALSE);
                    return 0;
                }
            }
            return 0;
        }
        case WM_MOUSEMOVE:
            if (g_dragging) {
                g_drag_b = {(short)LOWORD(lp), (short)HIWORD(lp)};
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_LBUTTONUP:
            if (g_dragging) {
                g_drag_b = {(short)LOWORD(lp), (short)HIWORD(lp)};
                g_dragging = false;
                ReleaseCapture();
                int dx = abs(g_drag_b.x - g_drag_a.x);
                int dy = abs(g_drag_b.y - g_drag_a.y);
                if (dx < 12 && dy < 12) {
                    g_poly_pts.push_back(g_drag_b);
                } else {
                    int mode = g_draw_mode;
                    g_poly_pts.clear();
                    g_draw_mode = 0;
                    std::thread([mode]() { post_drawn_rect(mode); }).detach();
                }
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_RBUTTONDOWN:
            if (g_draw_mode > 0) {
                if (g_poly_pts.size() >= 3) {
                    auto pts = g_poly_pts;
                    int mode = g_draw_mode;
                    g_poly_pts.clear();
                    g_draw_mode = 0;
                    std::thread([pts, mode]() { post_drawn_polygon(pts, mode); }).detach();
                } else {
                    g_poly_pts.clear();
                    g_draw_mode = 0;
                }
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            return 0;
        case WM_DESTROY:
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

    GdiplusStartupInput gdiInput;
    ULONG_PTR gdiToken = 0;
    GdiplusStartup(&gdiToken, &gdiInput, nullptr);

    WNDCLASSW wc = {};
    wc.lpfnWndProc = MainWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"GhostDetectionMainWnd";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassW(&wc);

    // Responsive initial size fitted & centered inside current monitor work area
    RECT wa = {0, 0, 1280, 760};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int waW = wa.right - wa.left;
    int waH = wa.bottom - wa.top;
    int winW = (std::min)(1320, (std::max)(980, waW - 48));
    int winH = (std::min)(800, (std::max)(620, waH - 48));
    int winX = wa.left + (waW - winW) / 2;
    int winY = wa.top + (waH - winH) / 2;

    g_hwnd = CreateWindowExW(
        0,
        L"GhostDetectionMainWnd",
        L"Ghost Detection Pro v2.1.0 - Yerel Magaza Guvenlik Sistemi",
        WS_OVERLAPPEDWINDOW,
        winX, winY, winW, winH,
        nullptr, nullptr, hInst, nullptr
    );

    ShowWindow(g_hwnd, nCmdShow);
    UpdateWindow(g_hwnd);

    std::thread t_health(health_worker_loop);
    std::thread t_ws(ws_worker_loop);
    std::thread t_mjpeg(mjpeg_worker_loop);

    MSG msg = {};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    g_running.store(false);
    g_mjpeg_restart.store(true);
    stop_ai_engine();
    if (t_health.joinable()) t_health.join();
    if (t_ws.joinable()) t_ws.join();
    if (t_mjpeg.joinable()) t_mjpeg.join();
    g_img_cache.clear();
    GdiplusShutdown(gdiToken);
    return 0;
}
