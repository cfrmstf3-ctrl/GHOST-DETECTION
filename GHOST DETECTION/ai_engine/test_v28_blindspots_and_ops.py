"""Regression tests for v2.8 blindspots, AdaptiveMemoryGuard, S3/R2 SigV4 off-site backup, and video harness."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import numpy as np

AI_DIR = Path(__file__).resolve().parent
APP_ROOT = AI_DIR.parent
REPO_ROOT = APP_ROOT.parent
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))
if str(REPO_ROOT / "central_hub") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "central_hub"))


def _kps(
    lw: tuple[float, float],
    rw: tuple[float, float],
    *,
    l_sh=(200.0, 140.0),
    r_sh=(260.0, 140.0),
    l_hip=(205.0, 260.0),
    r_hip=(255.0, 260.0),
) -> tuple[np.ndarray, np.ndarray]:
    k = np.zeros((17, 2), dtype=np.float32)
    c = np.zeros((17,), dtype=np.float32)
    for idx, pt in {
        5: l_sh,
        6: r_sh,
        7: (l_sh[0] - 12.0, l_sh[1] + 65.0),
        8: (r_sh[0] + 12.0, r_sh[1] + 65.0),
        9: lw,
        10: rw,
        11: l_hip,
        12: r_hip,
    }.items():
        k[idx] = [pt[0], pt[1]]
        c[idx] = 0.92
    return k, c


def test_stroller_cart_drop_positive_and_store_basket_veto() -> None:
    from advanced_blindspots import StrollerAndCartDropDetector

    det = StrollerAndCartDropDetector(cooldown_sec=8.0)
    bbox = (180, 90, 280, 380)
    lw = (190.0, 320.0)

    # Positive: high carry -> downward plunge into low stroller/trolley zone (2 frames)
    ev1 = det.update("Cam1", 1, 10.0, bbox, *_kps(lw, (305.0, 200.0)), had_shelf_or_item=True, in_store_basket=False)
    assert ev1 is None
    ev2 = det.update("Cam1", 1, 10.2, bbox, *_kps(lw, (295.0, 305.0)), had_shelf_or_item=True, in_store_basket=False)
    assert ev2 is None
    ev3 = det.update("Cam1", 1, 10.4, bbox, *_kps(lw, (298.0, 315.0)), had_shelf_or_item=True, in_store_basket=False)
    assert ev3 is not None and ev3.side == "R" and ev3.drop_depth_th >= 0.38

    # Negative: open store shopping basket MUST NEVER trigger stroller concealment
    det2 = StrollerAndCartDropDetector(cooldown_sec=8.0)
    for i, y in enumerate((200.0, 305.0, 318.0)):
        ev_b = det2.update("Cam1", 2, 20.0 + i * 0.2, bbox, *_kps(lw, (298.0, y)), had_shelf_or_item=True, in_store_basket=True)
        assert ev_b is None


def test_glass_reflection_guard_suppresses_dim_mirror_ghost_only() -> None:
    import cv2
    from advanced_blindspots import GlassReflectionGuard

    rg = GlassReflectionGuard()
    frame = np.full((320, 480, 3), 50, dtype=np.uint8)
    rng = np.random.RandomState(9)
    frame[60:260, 70:150] = rng.randint(15, 240, (200, 80, 3), dtype=np.uint8)
    # Dim low-contrast reflection ghost on glass door at right
    frame[62:258, 240:318] = cv2.GaussianBlur(frame[62:258, 70:148], (15, 15), 5.0) // 2 + 30
    same_h = np.ones(24, dtype=np.float32) / float(np.sqrt(24.0))
    ghosts = rg.find_reflection_tids(frame, [(10, (70, 60, 150, 260), same_h), (11, (240, 62, 318, 258), same_h)])
    assert ghosts == {11}, f"Expected ghost tid 11 only, got {ghosts}"

    # Two real crisp shoppers with DIFFERENT clothing -> ZERO suppression
    frame[60:260, 240:320] = rng.randint(15, 240, (200, 80, 3), dtype=np.uint8)
    h1 = np.eye(24, dtype=np.float32)[0]
    h2 = np.eye(24, dtype=np.float32)[5]
    assert rg.find_reflection_tids(frame, [(10, (70, 60, 150, 260), h1), (11, (240, 60, 320, 260), h2)]) == set()


def test_seated_wheelchair_geometry_and_small_item_hd_grab() -> None:
    from advanced_blindspots import wants_small_item_hd_grab
    from own_item_shield import compute_body_geometry

    seated_bb = (160, 120, 270, 245)  # compact aspect ratio 1.14
    k, c = _kps((170.0, 215.0), (260.0, 215.0), l_sh=(185.0, 148.0), r_sh=(245.0, 148.0), l_hip=(190.0, 218.0), r_hip=(240.0, 218.0))
    g = compute_body_geometry(k, c, seated_bb)
    assert g.pocket_rect[3] <= seated_bb[3] + 6.0

    # Small-item RTSP sub-stream grab works even at mid-range (0.48 height)
    assert wants_small_item_hd_grab("item_vanish_conceal", distant_cctv=False, bbox_height_frac=0.48, cam_source="rtsp://192.168.1.5/stream2", frame_width=640)
    assert wants_small_item_hd_grab("stroller_cart_conceal", distant_cctv=False, bbox_height_frac=0.52, cam_source="rtsp://192.168.1.5/stream2", frame_width=640)
    assert not wants_small_item_hd_grab("vlm_candidate", distant_cctv=False, bbox_height_frac=0.48, cam_source="rtsp://192.168.1.5/stream2", frame_width=640)
    assert not wants_small_item_hd_grab("item_vanish_conceal", distant_cctv=False, bbox_height_frac=0.48, cam_source="0", frame_width=640)


def test_adaptive_memory_guard_trims_idle_preserves_alerting() -> None:
    from detector_models import PersonTrackState
    from pipeline_utils import AdaptiveMemoryGuard

    mg = AdaptiveMemoryGuard(warn_pct=75.0, high_pct=84.0, check_interval_sec=0.0)
    st_idle = PersonTrackState(track_id=1, last_alert_time=-1e9)
    st_alert = PersonTrackState(track_id=2, last_alert_time=95.0)
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    for i in range(30):
        st_idle.vlm_tube.append((float(i), dummy, None))
        st_alert.vlm_tube.append((float(i), dummy, None))
    lost = {99: PersonTrackState(track_id=99, last_seen=10.0)}

    res = mg.maybe_trim(now=100.0, tracks={1: st_idle, 2: st_alert}, lost_tracks=lost, ram_pct_override=88.5)
    assert res is not None and res["level"] == "high" and res["trimmed"] >= 20
    assert len(st_idle.vlm_tube) == 10
    assert len(st_alert.vlm_tube) == 30, "Actively alerting track must keep full VLM evidence!"
    assert len(lost) == 0


def test_backup_hub_s3_sigv4_offsite_upload() -> None:
    from backup_hub import _upload_s3_sigv4

    received = {}

    class _MockS3(BaseHTTPRequestHandler):
        def do_PUT(self):  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            received["path"] = self.path
            received["auth"] = self.headers.get("Authorization", "")
            received["sha"] = self.headers.get("x-amz-content-sha256", "")
            received["body"] = self.rfile.read(ln)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockS3)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "hub_pg_20270102.dump.gz.enc"
            f.write_bytes(b"ENCRYPTED_SNAPSHOT_BYTES_12345")
            ok, msg = _upload_s3_sigv4(
                f,
                endpoint_url=f"http://127.0.0.1:{port}",
                bucket="ghost-backups",
                access_key="AKIA_TEST",
                secret_key="SECRET_TEST_KEY",
                region="auto",
                prefix="prod",
            )
            assert ok and msg == "s3_sigv4_ok:ghost-backups/prod/hub_pg_20270102.dump.gz.enc", msg
            assert received["path"] == "/ghost-backups/prod/hub_pg_20270102.dump.gz.enc"
            assert received["auth"].startswith("AWS4-HMAC-SHA256 Credential=AKIA_TEST/")
            assert received["body"] == b"ENCRYPTED_SNAPSHOT_BYTES_12345"
    finally:
        srv.shutdown()
        srv.server_close()


def test_video_regression_eval_builtin_passes() -> None:
    sys.path.insert(0, str(APP_ROOT / "scripts"))
    import video_regression_eval as vre

    rows = vre._run_builtin_video_suite()
    summary = vre.summarize(rows)
    assert summary["all_passed"], summary
    assert summary["recall"] == 1.0 and summary["precision"] == 1.0 and summary["own_item_rejection"] == 1.0


if __name__ == "__main__":
    passed = 0
    for _name, _fn in sorted(list(globals().items())):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"[PASS] {_name}")
            passed += 1
    print(f"\nALL {passed} v2.8 BLINDSPOT & OPS TESTS PASSED!")
