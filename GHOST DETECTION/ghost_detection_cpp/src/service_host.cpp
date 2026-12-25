// Ghost Detection Pro — Windows Background Service Host (core_engine.exe)
// Runs ai_engine/server.py (port 8080) as a real Windows Service (`GhostDetectionService`),
// auto-restarting within 5 seconds on unexpected crash, with clean /shutdown on stop.

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shlwapi.h>
#include <winhttp.h>
#include <wtsapi32.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "http_client.h"

#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "wtsapi32.lib")

static constexpr const wchar_t* kServiceName = L"GhostDetectionService";
static constexpr int kDefaultPort = 8080;
// Exit code of the engine after "Programi kapat" in the panel (health_router.py): the service stops with it. The desktop
// icon (updater_service.exe) or the next start of Windows starts it again.
static constexpr DWORD kExitClosedByUser = 64;

static SERVICE_STATUS_HANDLE g_svc_handle = nullptr;
static SERVICE_STATUS g_svc_status = {};
static std::atomic<bool> g_stop_req{false};
static HANDLE g_stop_event = nullptr;
static HANDLE g_child_proc = nullptr;
static HANDLE g_job_obj = nullptr;
static HANDLE g_singleton_mutex = nullptr;
static DWORD g_child_session = 0;

static std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    PathRemoveFileSpecW(buf);
    return std::wstring(buf);
}

static std::wstring get_data_root() {
    wchar_t buf[MAX_PATH] = {};
    if (GetEnvironmentVariableW(L"GHOST_DATA_DIR", buf, MAX_PATH) > 0) return std::wstring(buf);
    DWORD n = GetEnvironmentVariableW(L"PROGRAMDATA", buf, MAX_PATH);
    std::wstring base = (n > 0 && n < MAX_PATH) ? std::wstring(buf) : L"C:\\ProgramData";
    return base + L"\\Ghost Detection";
}

static void svc_log(const std::string& msg) {
    std::wstring root = get_data_root();
    std::wstring ldir = root + L"\\logs";
    CreateDirectoryW(root.c_str(), nullptr);
    CreateDirectoryW(ldir.c_str(), nullptr);
    std::ofstream ofs((ldir + L"\\service.log").c_str(), std::ios::app);
    if (!ofs.is_open()) return;
    SYSTEMTIME st = {};
    GetLocalTime(&st);
    char ts[32];
    snprintf(ts, sizeof(ts), "%04u-%02u-%02u %02u:%02u:%02u", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    ofs << ts << " [SERVICE] " << msg << "\n";
}

static void report_status(DWORD state, DWORD win32_exit = NO_ERROR, DWORD wait_hint = 0) {
    if (!g_svc_handle) return;
    g_svc_status.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
    g_svc_status.dwCurrentState = state;
    g_svc_status.dwWin32ExitCode = win32_exit;
    g_svc_status.dwWaitHint = wait_hint;
    g_svc_status.dwControlsAccepted = (state == SERVICE_RUNNING) ? (SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN) : 0;
    SetServiceStatus(g_svc_handle, &g_svc_status);
}

static void ensure_job_object() {
    if (g_job_obj) return;
    g_job_obj = CreateJobObjectW(nullptr, nullptr);
    if (!g_job_obj) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli = {};
    jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(g_job_obj, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
}

static void stop_child_gracefully(int port) {
    std::wstring tok = ghost::read_dpapi_token_file(get_data_root() + L"\\config\\api_token.dpapi");
    if (!tok.empty()) {
        ghost::set_api_token(tok);
        ghost::http_post_json(L"127.0.0.1", port, L"/shutdown", "{}", 1200);
    }
    if (g_child_proc) {
        if (WaitForSingleObject(g_child_proc, 2200) != WAIT_OBJECT_0) {
            svc_log("Motor 2.2 sn icinde durmadi; TerminateProcess/Job uygulaniyor.");
            TerminateProcess(g_child_proc, 0);
            if (g_job_obj) TerminateJobObject(g_job_obj, 0);
            WaitForSingleObject(g_child_proc, 1000);
        }
        CloseHandle(g_child_proc);
        g_child_proc = nullptr;
    }
    if (g_job_obj) {
        CloseHandle(g_job_obj);
        g_job_obj = nullptr;
    }
}

// USB webcams cannot be opened from session 0. When the engine asks for it (flag written by
// camera_adapter.py) and a user is signed in, the engine runs in that user's session, still as
// LocalSystem, so DPAPI secrets and ProgramData permissions are unchanged.
static bool wants_desktop_session() {
    return GetFileAttributesW((get_data_root() + L"\\config\\needs_desktop_session.flag").c_str()) != INVALID_FILE_ATTRIBUTES;
}

static DWORD signed_in_console_session() {
    DWORD sid = WTSGetActiveConsoleSessionId();
    if (sid == 0xFFFFFFFF || sid == 0) return 0;
    HANDLE user_tok = nullptr;
    if (!WTSQueryUserToken(sid, &user_tok)) return 0;  // logon screen: nobody signed in
    CloseHandle(user_tok);
    return sid;
}

static DWORD desired_session() {
    return wants_desktop_session() ? signed_in_console_session() : 0;
}

static bool create_in_session(DWORD session, wchar_t* cmd, const wchar_t* cwd, STARTUPINFOW* si, PROCESS_INFORMATION* pi) {
    HANDLE self_tok = nullptr, prim = nullptr;
    bool ok = false;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT | TOKEN_ADJUST_SESSIONID, &self_tok) &&
        DuplicateTokenEx(self_tok, MAXIMUM_ALLOWED, nullptr, SecurityImpersonation, TokenPrimary, &prim) &&
        SetTokenInformation(prim, TokenSessionId, &session, sizeof(session))) {
        si->lpDesktop = const_cast<wchar_t*>(L"winsta0\\default");
        ok = CreateProcessAsUserW(prim, nullptr, cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, cwd, si, pi) != FALSE;
    }
    if (prim) CloseHandle(prim);
    if (self_tok) CloseHandle(self_tok);
    return ok;
}

static bool launch_engine_child(int port) {
    std::wstring exe_dir = get_exe_dir();
    std::vector<std::wstring> eng_cands = {exe_dir + L"\\ai_engine", exe_dir + L"\\..\\ai_engine", exe_dir + L"\\..\\..\\ai_engine"};
    std::wstring eng_dir;
    for (const auto& d : eng_cands) {
        if (GetFileAttributesW((d + L"\\server.py").c_str()) != INVALID_FILE_ATTRIBUTES) { eng_dir = d; break; }
    }
    if (eng_dir.empty()) { svc_log("HATA: ai_engine\\server.py bulunamadi."); return false; }

    std::vector<std::wstring> py_cands = {
        exe_dir + L"\\runtime\\python.exe",
        eng_dir + L"\\runtime\\python.exe",
        eng_dir + L"\\..\\runtime\\python.exe",
        eng_dir + L"\\.venv\\Scripts\\python.exe",
    };
    std::wstring py_exe;
    for (const auto& p : py_cands) {
        if (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) { py_exe = p; break; }
    }
    if (py_exe.empty()) { svc_log("HATA: runtime\\python.exe bulunamadi."); return false; }

    std::wstring port_s = std::to_wstring(port);
    std::wstring cmd = (py_exe.find(L".venv") != std::wstring::npos)
        ? (L"\"" + py_exe + L"\" \"" + eng_dir + L"\\server.py\" " + port_s)
        : (L"\"" + py_exe + L"\" -I \"" + eng_dir + L"\\server.py\" " + port_s);

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');

    DWORD session = desired_session();
    bool started = false;
    if (session != 0) {
        started = create_in_session(session, cmd_buf.data(), eng_dir.c_str(), &si, &pi);
        if (!started) svc_log("Kullanici oturumunda baslatilamadi (hata " + std::to_string(GetLastError()) + "); oturum 0 kullaniliyor.");
    }
    if (!started) {
        session = 0;
        si.lpDesktop = nullptr;
        if (!CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, eng_dir.c_str(), &si, &pi)) {
            svc_log("HATA: CreateProcessW basarisiz.");
            return false;
        }
    }
    g_child_session = session;
    ensure_job_object();
    if (g_job_obj) AssignProcessToJobObject(g_job_obj, pi.hProcess);
    g_child_proc = pi.hProcess;
    CloseHandle(pi.hThread);
    svc_log("AI motoru baslatildi (port=" + std::to_string(port) + ", oturum=" + std::to_string(session) + ").");
    return true;
}

static void supervisor_loop(int port) {
    svc_log("GhostDetectionService gozetmen dongusu basladi.");
    while (!g_stop_req.load()) {
        if (!launch_engine_child(port)) {
            if (WaitForSingleObject(g_stop_event, 5000) == WAIT_OBJECT_0) break;
            continue;
        }
        HANDLE waits[2] = {g_stop_event, g_child_proc};
        DWORD wr;
        // Every 3 s: move the engine when a user signs in (USB webcam) or out.
        while ((wr = WaitForMultipleObjects(2, waits, FALSE, 3000)) == WAIT_TIMEOUT) {
            if (desired_session() != g_child_session) {
                svc_log("Oturum degisti; motor uygun oturumda yeniden baslatiliyor.");
                break;
            }
        }
        if (wr == WAIT_OBJECT_0 || g_stop_req.load()) {
            stop_child_gracefully(port);
            break;
        }
        if (wr == WAIT_TIMEOUT) {
            stop_child_gracefully(port);
            continue;
        }
        DWORD code = 0;
        if (g_child_proc) {
            GetExitCodeProcess(g_child_proc, &code);
            CloseHandle(g_child_proc);
            g_child_proc = nullptr;
        }
        if (code == kExitClosedByUser) {
            svc_log("Program panelden kapatildi.");
            break;
        }
        // Unexpected exit -> wait 5 seconds and restart automatically
        svc_log("AI motoru beklenmedik sekilde kapandi; 5 sn sonra otomatik yeniden baslatilacak.");
        if (WaitForSingleObject(g_stop_event, 5000) == WAIT_OBJECT_0) break;
    }
    svc_log("GhostDetectionService durdu.");
}

static void WINAPI ServiceCtrlHandler(DWORD ctrl) {
    if (ctrl == SERVICE_CONTROL_STOP || ctrl == SERVICE_CONTROL_SHUTDOWN) {
        report_status(SERVICE_STOP_PENDING, NO_ERROR, 5000);
        g_stop_req.store(true);
        if (g_stop_event) SetEvent(g_stop_event);
    }
}

static void WINAPI ServiceMain(DWORD, LPWSTR*) {
    g_svc_handle = RegisterServiceCtrlHandlerW(kServiceName, ServiceCtrlHandler);
    if (!g_svc_handle) return;
    report_status(SERVICE_START_PENDING, NO_ERROR, 3000);
    g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    report_status(SERVICE_RUNNING);
    supervisor_loop(kDefaultPort);
    if (g_stop_event) { CloseHandle(g_stop_event); g_stop_event = nullptr; }
    report_status(SERVICE_STOPPED);
}

int wmain(int argc, wchar_t** argv) {
    bool console_mode = false;
    int port = kDefaultPort;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--console") == 0) console_mode = true;
        else if (wcscmp(argv[i], L"--port") == 0 && i + 1 < argc) port = _wtoi(argv[++i]);
    }
    if (console_mode) {
        g_singleton_mutex = CreateMutexW(nullptr, TRUE, L"Global\\GhostDetectionCoreSupervisor");
        if (!g_singleton_mutex) g_singleton_mutex = CreateMutexW(nullptr, TRUE, L"Local\\GhostDetectionCoreSupervisor");
        if (g_singleton_mutex && GetLastError() == ERROR_ALREADY_EXISTS) {
            CloseHandle(g_singleton_mutex);
            return 0;
        }
        auto h = ghost::http_get(L"127.0.0.1", port, L"/health", 400);
        if (h.ok) {
            if (g_singleton_mutex) CloseHandle(g_singleton_mutex);
            return 0;
        }
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        supervisor_loop(port);
        if (g_stop_event) CloseHandle(g_stop_event);
        if (g_singleton_mutex) CloseHandle(g_singleton_mutex);
        return 0;
    }

    SERVICE_TABLE_ENTRYW tbl[] = {
        {const_cast<LPWSTR>(kServiceName), ServiceMain},
        {nullptr, nullptr},
    };
    if (!StartServiceCtrlDispatcherW(tbl)) {
        // Fallback if double-clicked directly outside SCM: run foreground supervisor
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        supervisor_loop(port);
        if (g_stop_event) CloseHandle(g_stop_event);
    }
    return 0;
}
