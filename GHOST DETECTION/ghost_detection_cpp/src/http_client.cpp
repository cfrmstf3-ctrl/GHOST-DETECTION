#include "http_client.h"

#include <windows.h>
#include <wincrypt.h>
#include <winhttp.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "crypt32.lib")

namespace ghost {

static std::mutex g_tok_mutex;
static std::wstring g_api_token;

void set_api_token(const std::wstring& token) {
    std::lock_guard<std::mutex> lock(g_tok_mutex);
    g_api_token = token;
}

std::wstring get_api_token() {
    std::lock_guard<std::mutex> lock(g_tok_mutex);
    return g_api_token;
}

std::wstring read_dpapi_token_file(const std::wstring& path) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs.is_open()) return L"";
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string raw = ss.str();
    while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n' || raw.back() == ' ')) {
        raw.pop_back();
    }
    if (raw.rfind("dpapi:", 0) != 0) {
        return L"";
    }
    std::string b64 = raw.substr(6);
    DWORD bin_len = 0;
    if (!CryptStringToBinaryA(b64.c_str(), (DWORD)b64.size(), CRYPT_STRING_BASE64, nullptr, &bin_len, nullptr, nullptr)) {
        return L"";
    }
    std::vector<BYTE> bin(bin_len);
    if (!CryptStringToBinaryA(b64.c_str(), (DWORD)b64.size(), CRYPT_STRING_BASE64, bin.data(), &bin_len, nullptr, nullptr)) {
        return L"";
    }
    DATA_BLOB in_blob = {};
    in_blob.cbData = bin_len;
    in_blob.pbData = bin.data();
    DATA_BLOB out_blob = {};
    if (!CryptUnprotectData(&in_blob, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
        return L"";
    }
    std::string dec(reinterpret_cast<const char*>(out_blob.pbData), out_blob.cbData);
    LocalFree(out_blob.pbData);
    if (dec.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, dec.c_str(), (int)dec.size(), nullptr, 0);
    std::wstring out(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, dec.c_str(), (int)dec.size(), &out[0], n);
    return out;
}

std::wstring url_encode_utf8(const std::string& utf8) {
    std::wstring out;
    wchar_t hex[8];
    for (unsigned char c : utf8) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back((wchar_t)c);
        } else {
            swprintf_s(hex, L"%%%02X", (unsigned int)c);
            out += hex;
        }
    }
    return out;
}

static std::wstring build_headers(bool has_json_body, const std::wstring& path) {
    std::wstring hdrs;
    if (has_json_body) {
        hdrs += L"Content-Type: application/json\r\n";
    }
    if (path != L"/health") {
        std::wstring tok = get_api_token();
        if (!tok.empty()) {
            hdrs += L"X-Ghost-Token: " + tok + L"\r\n";
        }
    }
    return hdrs;
}

static HttpResponse do_request(
    const std::wstring& method,
    const std::wstring& host,
    int port,
    const std::wstring& path,
    const std::string* body,
    int timeout_ms
) {
    HttpResponse res;

    HINTERNET hSession = WinHttpOpen(
        L"GhostDetectionCpp/2.3.0",
        WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
    );
    if (!hSession) return res;

    WinHttpSetTimeouts(hSession, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return res;
    }

    HINTERNET hRequest = WinHttpOpenRequest(
        hConnect,
        method.c_str(),
        path.c_str(),
        NULL,
        WINHTTP_NO_REFERER,
        WINHTTP_DEFAULT_ACCEPT_TYPES,
        0
    );
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return res;
    }

    std::wstring hdr_str = build_headers(body != nullptr, path);
    LPCWSTR headers = hdr_str.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : hdr_str.c_str();
    DWORD headers_len = hdr_str.empty() ? 0 : static_cast<DWORD>(hdr_str.size());
    LPVOID payload = body ? const_cast<char*>(body->data()) : WINHTTP_NO_REQUEST_DATA;
    DWORD payload_len = body ? static_cast<DWORD>(body->size()) : 0;

    BOOL sent = WinHttpSendRequest(hRequest, headers, headers_len, payload, payload_len, payload_len, 0);
    if (sent && WinHttpReceiveResponse(hRequest, NULL)) {
        DWORD status_code = 0;
        DWORD status_size = sizeof(status_code);
        WinHttpQueryHeaders(
            hRequest,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX,
            &status_code,
            &status_size,
            WINHTTP_NO_HEADER_INDEX
        );
        res.status_code = static_cast<int>(status_code);
        res.ok = (status_code >= 200 && status_code < 300);

        DWORD available = 0;
        while (WinHttpQueryDataAvailable(hRequest, &available) && available > 0) {
            size_t old_size = res.body.size();
            res.body.resize(old_size + available);
            DWORD read_bytes = 0;
            if (WinHttpReadData(hRequest, res.body.data() + old_size, available, &read_bytes)) {
                res.body.resize(old_size + read_bytes);
            } else {
                res.body.resize(old_size);
                break;
            }
        }
    }

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return res;
}

HttpResponse http_get(const std::wstring& host, int port, const std::wstring& path, int timeout_ms) {
    return do_request(L"GET", host, port, path, nullptr, timeout_ms);
}

HttpResponse http_post_json(const std::wstring& host, int port, const std::wstring& path, const std::string& json_body, int timeout_ms) {
    return do_request(L"POST", host, port, path, &json_body, timeout_ms);
}

bool stream_mjpeg(
    const std::wstring& host,
    int port,
    const std::wstring& path,
    std::atomic<bool>& running,
    std::atomic<bool>& abort_stream,
    const std::function<void(std::vector<uint8_t>&&)>& on_frame
) {
    HINTERNET hSession = WinHttpOpen(
        L"GhostDetectionCpp/2.3.0",
        WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
    );
    if (!hSession) return false;
    WinHttpSetTimeouts(hSession, 1500, 1500, 1500, 3000);

    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }

    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path.c_str(), NULL, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    std::wstring hdr_str = build_headers(false, path);
    LPCWSTR headers = hdr_str.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : hdr_str.c_str();
    DWORD headers_len = hdr_str.empty() ? 0 : static_cast<DWORD>(hdr_str.size());

    bool ok_stream = false;
    if (WinHttpSendRequest(hRequest, headers, headers_len, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
        WinHttpReceiveResponse(hRequest, NULL)) {
        DWORD status_code = 0;
        DWORD status_size = sizeof(status_code);
        WinHttpQueryHeaders(
            hRequest,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX,
            &status_code,
            &status_size,
            WINHTTP_NO_HEADER_INDEX
        );
        if (status_code == 200) {
            ok_stream = true;
            std::vector<uint8_t> buf;
            buf.reserve(512 * 1024);
            std::vector<uint8_t> chunk(32768);
            const char* kMarker = "\r\n\r\n";

            while (running.load() && !abort_stream.load()) {
                DWORD read_bytes = 0;
                if (!WinHttpReadData(hRequest, chunk.data(), (DWORD)chunk.size(), &read_bytes) || read_bytes == 0) {
                    break;
                }
                buf.insert(buf.end(), chunk.begin(), chunk.begin() + read_bytes);
                if (buf.size() > 8 * 1024 * 1024) {
                    buf.clear();
                    continue;
                }

                // Extract complete JPEG frames delimited by SOI (FF D8) .. EOI (FF D9) or Content-Length
                while (true) {
                    auto it_hdr = std::search(buf.begin(), buf.end(), kMarker, kMarker + 4);
                    if (it_hdr == buf.end()) break;
                    size_t hdr_end = static_cast<size_t>(it_hdr - buf.begin());
                    std::string hdr_text(reinterpret_cast<const char*>(buf.data()), hdr_end);
                    size_t content_len = 0;
                    size_t cl_pos = hdr_text.find("Content-Length:");
                    if (cl_pos == std::string::npos) cl_pos = hdr_text.find("content-length:");
                    if (cl_pos != std::string::npos) {
                        content_len = (size_t)std::strtoull(hdr_text.c_str() + cl_pos + 15, nullptr, 10);
                    }
                    size_t payload_start = hdr_end + 4;
                    if (content_len > 0) {
                        if (buf.size() < payload_start + content_len) break;
                        std::vector<uint8_t> frame(buf.begin() + payload_start, buf.begin() + payload_start + content_len);
                        buf.erase(buf.begin(), buf.begin() + payload_start + content_len);
                        if (!frame.empty()) on_frame(std::move(frame));
                    } else {
                        // Fallback boundary search for JPEG EOI
                        static const uint8_t kEoi[2] = {0xFF, 0xD9};
                        auto it_eoi = std::search(buf.begin() + payload_start, buf.end(), kEoi, kEoi + 2);
                        if (it_eoi == buf.end()) break;
                        size_t end_pos = static_cast<size_t>(it_eoi - buf.begin()) + 2;
                        std::vector<uint8_t> frame(buf.begin() + payload_start, buf.begin() + end_pos);
                        buf.erase(buf.begin(), buf.begin() + end_pos);
                        if (!frame.empty()) on_frame(std::move(frame));
                    }
                }
            }
        }
    }

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok_stream;
}

bool ws_listen(
    const std::wstring& host,
    int port,
    const std::wstring& path,
    std::atomic<bool>& running,
    const std::function<void(const std::string&)>& on_message
) {
    HINTERNET hSession = WinHttpOpen(
        L"GhostDetectionCpp/2.3.0",
        WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
    );
    if (!hSession) return false;
    WinHttpSetTimeouts(hSession, 2000, 2000, 2000, 5000);

    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }

    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path.c_str(), NULL, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    if (!WinHttpSetOption(hRequest, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, NULL, 0)) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    std::wstring hdr_str = build_headers(false, path);
    LPCWSTR headers = hdr_str.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : hdr_str.c_str();
    DWORD headers_len = hdr_str.empty() ? 0 : static_cast<DWORD>(hdr_str.size());

    bool ok_ws = false;
    if (WinHttpSendRequest(hRequest, headers, headers_len, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
        WinHttpReceiveResponse(hRequest, NULL)) {
        HINTERNET hWs = WinHttpWebSocketCompleteUpgrade(hRequest, 0);
        WinHttpCloseHandle(hRequest);
        hRequest = nullptr;
        if (hWs) {
            ok_ws = true;
            std::string accum;
            std::vector<char> chunk(16384);
            while (running.load()) {
                DWORD read_bytes = 0;
                WINHTTP_WEB_SOCKET_BUFFER_TYPE buf_type = WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE;
                DWORD err = WinHttpWebSocketReceive(hWs, chunk.data(), (DWORD)chunk.size(), &read_bytes, &buf_type);
                if (err != ERROR_SUCCESS) {
                    break;
                }
                if (buf_type == WINHTTP_WEB_SOCKET_CLOSE_BUFFER_TYPE) {
                    break;
                }
                if (read_bytes > 0) {
                    accum.append(chunk.data(), read_bytes);
                }
                if (buf_type == WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE) {
                    if (!accum.empty()) {
                        on_message(accum);
                        accum.clear();
                    }
                }
                if (accum.size() > 8 * 1024 * 1024) {
                    accum.clear();
                }
            }
            WinHttpWebSocketClose(hWs, WINHTTP_WEB_SOCKET_SUCCESS_CLOSE_STATUS, nullptr, 0);
            WinHttpCloseHandle(hWs);
        }
    }

    if (hRequest) WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok_ws;
}

} // namespace ghost
