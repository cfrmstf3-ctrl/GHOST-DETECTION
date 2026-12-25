// Ghost Detection Pro — Health Watchdog, Service Launcher & Browser Opener (updater_service.exe)
// Usage:
//   updater_service.exe --open-setup   -> starts the service if needed, waits for /health, opens http://localhost:8080/setup
//   updater_service.exe --open-panel   -> the same, opens http://localhost:8080/ (desktop icon, start menu)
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
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "winhttp.lib")

static constexpr int kPort = 8080;
static constexpr const wchar_t* kServiceName = L"GhostDetectionService";

static bool engine_answers() {
    return ghost::http_get(L"127.0.0.1", kPort, L"/health", 450).ok;
}

enum class Engine { Starting, NeedsPermission, NoService };

// Starts the installed Windows service if it stands still ("Programi kapat" in the panel stops it). The installer lets
// every signed-in user start it; on older installations Windows has to ask for permission.
static Engine start_service() {
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!scm) return Engine::NoService;
    Engine result = Engine::NoService;
    if (SC_HANDLE svc = OpenServiceW(scm, kServiceName, SERVICE_QUERY_STATUS)) {
        result = Engine::Starting;
        SERVICE_STATUS st = {};
        if (QueryServiceStatus(svc, &st) && st.dwCurrentState == SERVICE_STOPPED) {
            SC_HANDLE starter = OpenServiceW(scm, kServiceName, SERVICE_START);
            if (starter) {
                StartServiceW(starter, 0, nullptr);
                CloseServiceHandle(starter);
            } else {
                result = Engine::NeedsPermission;
            }
        }
        CloseServiceHandle(svc);
    }
    CloseServiceHandle(scm);
    return result;
}

// Without an installed service: core_engine.exe next to this program, without a window.
static void start_console_engine() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    PathRemoveFileSpecW(buf);
    std::wstring core = std::wstring(buf) + L"\\core_engine.exe";
    if (GetFileAttributesW(core.c_str()) == INVALID_FILE_ATTRIBUTES) return;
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

// The first start after an installation searches the cameras and reads the models from a cold disk.
static bool wait_for_engine(DWORD max_wait_ms) {
    const ULONGLONG end = GetTickCount64() + max_wait_ms;
    bool asked = false;
    while (!engine_answers()) {
        if (GetTickCount64() >= end) return false;
        // Looked at every time: right after "Programi kapat" the service still needs a moment to stop.
        Engine state = start_service();
        if (state != Engine::Starting && !asked) {
            asked = true;
            if (state == Engine::NoService) start_console_engine();
            else ShellExecuteW(nullptr, L"runas", L"sc.exe", (std::wstring(L"start ") + kServiceName).c_str(), nullptr, SW_HIDE);
        }
        Sleep(300);
    }
    return true;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR lpCmdLine, int) {
    std::wstring args = lpCmdLine ? std::wstring(lpCmdLine) : L"";
    if (args.find(L"--health") != std::wstring::npos) {
        auto h = ghost::http_get(L"127.0.0.1", kPort, L"/health", 800);
        return h.ok ? 0 : 1;
    }

    bool open_setup = (args.find(L"--open-setup") != std::wstring::npos);
    if (!wait_for_engine(90000)) {
        MessageBoxW(nullptr, L"Ghost Detection ba\u015flat\u0131lamad\u0131. Bilgisayar\u0131 yeniden ba\u015flat\u0131p tekrar deneyin.",
                    L"Ghost Detection Pro", MB_OK | MB_ICONWARNING | MB_SETFOREGROUND);
        return 1;
    }

    std::wstring url = open_setup ? L"http://localhost:8080/setup" : L"http://localhost:8080/";
    ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return 0;
}
