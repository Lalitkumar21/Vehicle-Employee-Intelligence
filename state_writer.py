"""
Shared, atomic state file writer/reader.

Why this exists
----------------
The dashboard/API needs to show "what's happening right now" (which bays are
active, who's currently on shift, the latest plate read) without the
detection loops and the API server needing to share memory or run in the
same process. The simplest robust way to bridge that gap is a small JSON
file per pipeline that gets overwritten periodically -- as long as writes
are atomic, the API can read it at any time without ever seeing a
half-written file.

Usage from a detection loop (called occasionally, not every frame):

    from state_writer import write_state
    write_state("attendance", {
        "bays": bay_status_dict,
        "employees_present": [...],
        "last_updated": time.time(),
    })

Usage from the API:

    from state_writer import read_state
    data = read_state("attendance")  # -> dict, or {} if not written yet
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import config

STATE_DIR = Path(config.RUNTIME_STATE_DIR)
STATE_DIR.mkdir(parents=True, exist_ok=True)


def _path_for(name: str) -> Path:
    safe_name = "".join(c for c in name if c.isalnum() or c in ("_", "-"))
    return STATE_DIR / f"{safe_name}_state.json"


def write_state(name: str, data: Dict[str, Any]) -> None:
    """Atomically overwrite the state file for `name`. Safe to call from a
    hot detection loop occasionally (e.g. once per second or once every N
    frames) -- readers never see a partially-written file because we write
    to a temp file first and then rename (rename is atomic on POSIX and
    on Windows for files on the same volume)."""
    path = _path_for(name)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, default=str)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def read_state(name: str) -> Dict[str, Any]:
    path = _path_for(name)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
