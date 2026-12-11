// Ghost Detection Pro — Health Watchdog, Service Launcher & Browser Opener (updater_service.exe)
// Usage:
//   updater_service.exe --open-setup   -> ensures service running, waits for /health, opens http://localhost:8080/setup
//   updater_service.exe --open-panel   -> ensures service running, waits for /health, opens http://localhost:8080/
//   updater_service.exe --health       -> exits 0 if 127.0.0.1:8080/health is OK, else 1

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shellapi.h>
#include <shlwapi.h>

#include <string>
#include <vector>

#include "http_client.h"

#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "winhttp.lib")

static constexpr int kPort = 8080;

static void try_start_service_or_fallback() {
    auto h = ghost::http_get(L"127.0.0.1", kPort, L"/health", 450);
    if (h.ok) return;

    // 1) Check if Windows Service GhostDetectionService is installed / running (works even without admin rights!)
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (scm) {
        SC_HANDLE svc_q = OpenServiceW(scm, L"GhostDetectionService", SERVICE_QUERY_STATUS);
        if (svc_q) {
            SERVICE_STATUS st = {};
            bool installed_running = false;
            if (QueryServiceStatus(svc_q, &st)) {
                if (st.dwCurrentState == SERVICE_RUNNING || st.dwCurrentState == SERVICE_START_PENDING) {
                    installed_running = true;
                }
            }
            CloseServiceHandle(svc_q);
            if (installed_running) {
                CloseServiceHandle(scm);
                return;
            }
            SC_HANDLE svc_s = OpenServiceW(scm, L"GhostDetectionService", SERVICE_START);
            if (svc_s) {
                StartServiceW(svc_s, 0, nullptr);
                CloseServiceHandle(svc_s);
                CloseServiceHandle(scm);
                return;
            }
            // Service exists (stopped) but caller lacks admin rights to start it -> avoid duplicate console clash
            CloseServiceHandle(scm);
            return;
        }
        CloseServiceHandle(scm);
    }

    // 2) Fallback: launch core_engine.exe --console silently next to this exe
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    PathRemoveFileSpecW(buf);
    std::wstring core = std::wstring(buf) + L"\\core_engine.exe";
    if (GetFileAttributesW(core.c_str()) != INVALID_FILE_ATTRIBUTES) {
        std::wstring cmd = L"\"" + core + L"\" --console";
        std::vector<wchar_t> cbuf(cmd.begin(), cmd.end());
        cbuf.push_back(L'\0');
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi = {};
        if (CreateProcessW(nullptr, cbuf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, buf, &si, &pi)) {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
    }
}

static bool wait_for_health(int max_wait_ms) {
    int waited = 0;
    while (waited < max_wait_ms) {
        auto h = ghost::http_get(L"127.0.0.1", kPort, L"/health", 450);
        if (h.ok) return true;
        Sleep(300);
        waited += 300;
    }
    return false;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR lpCmdLine, int) {
    std::wstring args = lpCmdLine ? std::wstring(lpCmdLine) : L"";
    if (args.find(L"--health") != std::wstring::npos) {
        auto h = ghost::http_get(L"127.0.0.1", kPort, L"/health", 800);
        return h.ok ? 0 : 1;
    }

    bool open_setup = (args.find(L"--open-setup") != std::wstring::npos);
    try_start_service_or_fallback();
    wait_for_health(15000);

    std::wstring url = open_setup ? L"http://localhost:8080/setup" : L"http://localhost:8080/";
    ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return 0;
}
