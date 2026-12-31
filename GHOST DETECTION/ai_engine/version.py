"""Single source of truth for Ghost Detection Pro version & schema metadata.

All Python modules, FastAPI metadata, heartbeat payloads, installer verification,
and backup/update manifests read version numbers from this module (which mirrors
the repository-level `VERSION` file).
"""

from __future__ import annotations

from pathlib import Path

_VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"


def _read_version() -> str:
    try:
        if _VERSION_FILE.is_file():
            val = _VERSION_FILE.read_text(encoding="utf-8").strip()
            if val:
                return val
    except OSError:
        pass
    return "2.5.0"


APP_VERSION: str = _read_version()
API_VERSION: str = "2.4"
CONFIG_SCHEMA_VERSION: int = 6  # 4 and 5 were written by builds of December 2026 (`ConfigStore.load`)
MODEL_MANIFEST_VERSION: str = "2026.12"
LICENSE_TEXT_VERSION: str = "2.1.0"  # Section 4 legal text hash binding (unchanged)
