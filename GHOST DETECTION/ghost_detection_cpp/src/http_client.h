#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ghost {

struct HttpResponse {
    bool ok = false;
    int status_code = 0;
    std::vector<uint8_t> body;

    std::string text() const {
        return std::string(body.begin(), body.end());
    }
};

// Local API token (sent automatically as X-Ghost-Token on every request except /health)
void set_api_token(const std::wstring& token);
std::wstring get_api_token();

// Read DPAPI-protected token file (`dpapi:<base64>`) written by ai_engine/app_storage.py
std::wstring read_dpapi_token_file(const std::wstring& path);

// Standard HTTP helpers
HttpResponse http_get(const std::wstring& host, int port, const std::wstring& path, int timeout_ms = 1200);
HttpResponse http_post_json(const std::wstring& host, int port, const std::wstring& path, const std::string& json_body, int timeout_ms = 2000);

// URL query value percent-encoding (UTF-8)
std::wstring url_encode_utf8(const std::string& utf8);

// Persistent MJPEG stream reader for /video_feed (calls on_frame for each JPEG until stopped or disconnected)
bool stream_mjpeg(
    const std::wstring& host,
    int port,
    const std::wstring& path,
    std::atomic<bool>& running,
    std::atomic<bool>& abort_stream,
    const std::function<void(std::vector<uint8_t>&&)>& on_frame
);

// Persistent WinHTTP WebSocket listener for /ws/alerts (calls on_message for each UTF-8 JSON text frame)
bool ws_listen(
    const std::wstring& host,
    int port,
    const std::wstring& path,
    std::atomic<bool>& running,
    const std::function<void(const std::string&)>& on_message
);

} // namespace ghost
