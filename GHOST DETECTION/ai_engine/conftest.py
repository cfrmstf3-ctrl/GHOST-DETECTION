"""Pytest ayarı: yalnızca Windows sürüm paketinde bulunan ikili dosyalara / isteğe bağlı paketlere bağlı
testler, bunlar yoksa (Linux geliştirme makinesi, CI) hata yerine "atlandı" olarak raporlanır.

Sürüm kabulü (`scripts/run_quality_checks.ps1`) bu dosyaları `python test_x.py` ile doğrudan çalıştırdığı
için orada hiçbir test atlanmaz. Pytest'te de zorunlu tutmak için: GHOST_RELEASE_CHECK=1.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import tempfile

import pytest

# Tests must never write into the data of the program installed on the same PC (%ProgramData%\\Ghost Detection).
os.environ.setdefault("GHOST_DATA_DIR", tempfile.mkdtemp(prefix="ghost_test_data_"))

ENGINE_DIR = Path(__file__).resolve().parent
APP_ROOT = ENGINE_DIR.parent

_RELEASE_ARTIFACTS = (
    "skeleton_stgcn_action.onnx",
    "temporal_action_model_int8.onnx",
    "temporal_action_model_v3_int8.onnx",
    "multimodal_ensemble.joblib",
    "multimodal_ensemble.npz",
    "hand_look.onnx",
    "ghost_native_core.dll",
    "shoplifting_model_openvino_model/shoplifting_model.xml",
)


def _missing_release_artifacts() -> list[str]:
    return [fn for fn in _RELEASE_ARTIFACTS if not (ENGINE_DIR / fn).is_file()]


def _skip_reason(name: str) -> str | None:
    if name == "test_embedded_runtime_clean_path_and_api_auth" and not (APP_ROOT / "runtime" / "python.exe").is_file():
        return "gömülü Windows runtime (runtime/python.exe) yalnızca sürüm paketinde var"
    if name == "test_native_cpp_core" and (os.name != "nt" or not (ENGINE_DIR / "ghost_native_core.dll").is_file()):
        return "ghost_native_core.dll yalnızca Windows sürüm paketinde yüklenebilir"
    if name == "test_the_process_ends_with_the_program_however_that_ends" and os.name != "nt":
        return "klip sürecini programla birlikte kapatan koruma (Job Object) yalnızca Windows'ta var"
    if name == "test_the_running_program_asks_before_it_sends_and_opens_only_to_those_who_may" and os.name != "nt":
        return "programın gerçek açılışı ürünün çalıştığı sistemde, Windows'ta denenir"
    if name == "test_the_reader_is_there_and_answers" and not (ENGINE_DIR / "hand_look.onnx").is_file():
        return "hand_look.onnx depoda yok (yalnızca sürüm paketinde)"
    if name.startswith("test_real_cpu_fps") and os.environ.get("CI"):
        return "paylaşılan CI makinesinde FPS ölçümü güvenilir değil (sürüm kabulünde gerçek makinede çalışır)"
    if name == "test_compression_artifacts" and _missing_release_artifacts():
        return f"sürüm artefaktları eksik: {', '.join(_missing_release_artifacts())}"
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("GHOST_RELEASE_CHECK") == "1":
        return
    for item in items:
        reason = _skip_reason(item.name)
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True)
def _no_real_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    """Testler, çalıştıkları bilgisayarın kamerasını hiçbir koşulda açamaz (numarayla açılan kaynak yerel kameradır).

    Gerçek kamera araması yalnız `python test_v21_fast_rule.py` ile, yani sürüm kabulünde denenir.
    """
    import cv2

    real = cv2.VideoCapture
    monkeypatch.setattr(
        cv2, "VideoCapture", lambda source=-1, *args: real() if isinstance(source, int) else real(source, *args)
    )


_exit_status: int | None = None


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    global _exit_status
    _exit_status = int(session.exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    """CI'da testler ve özet bittikten sonra gerçek sonuç koduyla doğrudan çık.

    server.py'deki gibi: OpenVINO / ONNX Runtime iş parçacıkları yorumlayıcı sonlandırılırken süreci ara sıra
    SIGABRT ile düşürüyor ve tüm testler geçse de CI kırmızı oluyordu. Test hataları (kod 1) aynen korunur.
    """
    if _exit_status is None or not os.environ.get("CI"):
        return
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_exit_status)
