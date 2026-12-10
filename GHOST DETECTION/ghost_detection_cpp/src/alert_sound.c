#include "alert_sound.h"
#include <windows.h>

static volatile LONG g_alarm_playing = 0;

static DWORD WINAPI alarm_thread_proc(LPVOID param) {
    (void)param;
    for (int i = 0; i < 2; ++i) {
        Beep(1350, 180);
        Sleep(40);
        Beep(1800, 220);
        Sleep(60);
    }
    InterlockedExchange(&g_alarm_playing, 0);
    return 0;
}

void ghost_play_alarm_async(void) {
    if (InterlockedCompareExchange(&g_alarm_playing, 1, 0) == 0) {
        HANDLE h = CreateThread(NULL, 0, alarm_thread_proc, NULL, 0, NULL);
        if (h != NULL) {
            CloseHandle(h);
        } else {
            InterlockedExchange(&g_alarm_playing, 0);
        }
    }
}
