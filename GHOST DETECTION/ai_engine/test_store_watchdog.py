"""Unit tests for CameraHealthWatchdog, PowerOutageWatchdog, DailyBossReporter, and VLM client auth."""

from __future__ import annotations

from datetime import datetime
import tempfile
from pathlib import Path

from app_storage import ConfigStore
from store_watchdog import CameraHealthWatchdog, DailyBossReporter, PowerOutageWatchdog


def test_camera_offline_and_recovery_telegram() -> None:
    sent_msgs: list[str] = []
    wd = CameraHealthWatchdog(lambda txt: (sent_msgs.append(txt), True)[1], offline_minutes=3.0)

    # t=0: camera disconnects -> should NOT alert before 3 min
    evs0 = wd.check([{"name": "Reyon 2", "connected": False, "error": "RTSP kopuk"}], store_name="Örnek Market", now=1000.0)
    assert evs0 == [] and len(sent_msgs) == 0

    # t=120s (2 min): still silent
    evs1 = wd.check([{"name": "Reyon 2", "connected": False, "error": "RTSP kopuk"}], store_name="Örnek Market", now=1120.0)
    assert evs1 == [] and len(sent_msgs) == 0

    # t=185s (>3 min): sends exactly 1 offline alert
    evs2 = wd.check([{"name": "Reyon 2", "connected": False, "error": "RTSP kopuk"}], store_name="Örnek Market", now=1185.0)
    assert len(evs2) == 1 and evs2[0]["type"] == "offline"
    assert "Reyon 2" in sent_msgs[0] and "3 dk" in sent_msgs[0]

    # t=240s: does NOT spam repeat offline alert
    evs3 = wd.check([{"name": "Reyon 2", "connected": False}], store_name="Örnek Market", now=1240.0)
    assert evs3 == [] and len(sent_msgs) == 1

    # t=420s: camera reconnects -> sends recovery notice with total downtime
    evs4 = wd.check([{"name": "Reyon 2", "connected": True, "last_frame_age_sec": 0.2}], store_name="Örnek Market", now=1420.0)
    assert len(evs4) == 1 and evs4[0]["type"] == "recovered"
    assert "GERİ GELDİ" in sent_msgs[1] and "7 dk" in sent_msgs[1]

    # Frozen stream (connected=True but last_frame_age_sec >= 180) alerts immediately
    evs5 = wd.check([{"name": "Kasa 1", "connected": True, "last_frame_age_sec": 195.0}], store_name="Örnek Market", now=1500.0)
    assert len(evs5) == 1 and evs5[0]["type"] == "offline" and "Kasa 1" in sent_msgs[2]
    print("OK test_camera_offline_and_recovery_telegram")


def test_power_outage_and_clean_shutdown_watchdog() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ghost_pwr_"))
    sent_msgs: list[str] = []
    pw = PowerOutageWatchdog(tmp / "last_alive.json", lambda txt: (sent_msgs.append(txt), True)[1], outage_minutes=3.0)

    # First boot: silent
    assert pw.on_startup("Örnek Market", now=1000.0) is None
    # Simulate unexpected power loss (no on_shutdown!) for 15 minutes
    ev = pw.on_startup("Örnek Market", now=1900.0)
    assert ev is not None and ev["type"] == "unexpected_outage" and ev["down_min"] == 15
    assert "ELEKTRİK" in sent_msgs[-1] and "15 dk" in sent_msgs[-1]

    # Clean shutdown sends shutdown notice and marks clean=True
    ev_down = pw.on_shutdown("Örnek Market", now=2000.0)
    assert ev_down["type"] == "clean_shutdown" and "KAPATILDI" in sent_msgs[-1]
    ev_up = pw.on_startup("Örnek Market", now=2600.0)
    assert ev_up is not None and ev_up["type"] == "restart_online" and "SERVİS AKTİF" in sent_msgs[-1]
    print("OK test_power_outage_and_clean_shutdown_watchdog")


def test_daily_boss_executive_summary() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ghost_boss_"))
    sent_msgs: list[str] = []
    rep = DailyBossReporter(tmp / "daily_metrics.json", lambda txt: (sent_msgs.append(txt), True)[1])

    # Accumulate traffic across hours: peak at 18:00 (250 visitors)
    rep.record_sample({"visitors_today": 100, "camera_statuses": [{"connected": True}, {"connected": True}]}, dt=datetime(2026, 12, 27, 14, 0))
    rep.record_sample({"visitors_today": 350, "camera_statuses": [{"connected": True}, {"connected": True}]}, dt=datetime(2026, 12, 27, 18, 15))
    rep.record_sample({"visitors_today": 412, "camera_statuses": [{"connected": True}, {"connected": True}]}, dt=datetime(2026, 12, 27, 21, 50))

    alerts = [
        {"timestamp": "27.12.2026 15:10:00", "level": "alarm", "status": "confirmed"},
        {"timestamp": "27.12.2026 18:22:00", "level": "alarm", "status": "confirmed"},
        {"timestamp": "27.12.2026 19:05:00", "level": "alarm", "status": "false_alarm"},
        {"timestamp": "27.12.2026 20:00:00", "level": "suspect", "status": "pending"},
    ]
    stats = {"camera_statuses": [{"connected": True}, {"connected": True}], "vlm_calls_today": 19}
    cfg = {"store_name": "Örnek Market", "closing_time": "22:00", "daily_summary_enabled": True}

    # Before 22:00 -> does not fire
    assert rep.maybe_send_evening_summary(cfg=cfg, alerts=alerts, stats=stats, dt=datetime(2026, 12, 27, 21, 55)) is None
    # At 22:02 -> fires ONCE with full Turkish executive metrics
    ev = rep.maybe_send_evening_summary(cfg=cfg, alerts=alerts, stats=stats, dt=datetime(2026, 12, 27, 22, 2))
    assert ev is not None and ev["sent"] is True
    msg = sent_msgs[0]
    assert "412 kişi" in msg and "18:00–19:00" in msg and "Kırmızı Alarm: 3" in msg and "2 onaylı" in msg and "19 klip" in msg
    # At 22:10 same day -> does NOT double-send even after restart
    rep2 = DailyBossReporter(tmp / "daily_metrics.json", lambda txt: (sent_msgs.append(txt), True)[1])
    assert rep2.maybe_send_evening_summary(cfg=cfg, alerts=alerts, stats=stats, dt=datetime(2026, 12, 27, 22, 10)) is None
    print("OK test_daily_boss_executive_summary")


def test_license_key_hidden_from_public_ui() -> None:
    pub = ConfigStore.public_view({"license_key": "GP2-PRO-SECRET-KEY", "license_key_masked": "GP2-PRO-****", "sensitivity": 0.65})
    assert "license_key" not in pub
    assert pub["license_key_masked"] == "GP2-PRO-****"
    print("OK test_license_key_hidden_from_public_ui")


if __name__ == "__main__":
    test_camera_offline_and_recovery_telegram()
    test_power_outage_and_clean_shutdown_watchdog()
    test_daily_boss_executive_summary()
    test_license_key_hidden_from_public_ui()
    print("ALL_STORE_WATCHDOG_TESTS_PASSED")
