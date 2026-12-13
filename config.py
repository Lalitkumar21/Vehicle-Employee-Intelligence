r"""
Central configuration for the petrol-pump vision system.

Why this file exists
---------------------
The original notebooks hardcoded absolute, OS-specific paths, e.g.:

    PLATE_MODEL_PATH = "D:/rf/anpr.pt"
    VIDEO_SOURCE = r"D:\ml\petrol pump\Dataset\anpr5.mp4"

That only works on one machine, breaks on Linux/Mac/servers, and breaks the
moment a folder gets renamed. Every script now imports its paths from here
instead of hardcoding them.

How it resolves paths (in order of priority)
----------------------------------------------
1. An environment variable, if set (e.g. PETROLPUMP_ANPR_MODEL=/path/to/anpr.pt).
   This is how you point at different files per-machine/per-deployment
   without touching code.
2. A file of the same name already sitting in this project's folders
   (models/, data/videos/, database/, zones/).
3. A sensible relative default (all paths are relative to PROJECT_ROOT, so
   the whole project folder can be moved/copied/zipped and still work).

Nothing here changes detection thresholds, model weights, or logic -- only
*where* files are found. Accuracy is unaffected.
"""

from __future__ import annotations

import os
from pathlib import Path


# ==================================================
# PROJECT ROOT (portable anchor point)
# ==================================================
# __file__ resolves relative to wherever this file physically lives, so the
# whole project can be moved to any drive/OS and every path below still
# resolves correctly.
PROJECT_ROOT = Path(__file__).resolve().parent


def _env_path(var_name: str, default: Path) -> Path:
    """Resolve a path: environment variable override, else a relative default."""
    override = os.getenv(var_name)
    return Path(override).expanduser().resolve() if override else default


# ==================================================
# STANDARD FOLDER LAYOUT
# ==================================================
MODELS_DIR = _env_path("PETROLPUMP_MODELS_DIR", PROJECT_ROOT / "models")
VIDEOS_DIR = _env_path("PETROLPUMP_VIDEOS_DIR", PROJECT_ROOT / "data" / "videos")
DATABASE_DIR = _env_path("PETROLPUMP_DATABASE_DIR", PROJECT_ROOT / "database")
ZONES_DIR = _env_path("PETROLPUMP_ZONES_DIR", PROJECT_ROOT / "zones")
OUTPUT_DIR = _env_path("PETROLPUMP_OUTPUT_DIR", PROJECT_ROOT / "outputs")
RUNTIME_STATE_DIR = _env_path("PETROLPUMP_RUNTIME_STATE_DIR", PROJECT_ROOT / "runtime_state")
LOGS_DIR = _env_path("PETROLPUMP_LOGS_DIR", PROJECT_ROOT / "logs")

for _d in (MODELS_DIR, VIDEOS_DIR, DATABASE_DIR, ZONES_DIR, OUTPUT_DIR, RUNTIME_STATE_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ==================================================
# VIDEO SOURCE HELPER
# ==================================================
# A "source" can be: an RTSP/HTTP stream URL, a webcam index ("0"), or a
# video filename. This makes VIDEO_PATH / VIDEO_SOURCE env-overridable and
# resolves bare filenames against data/videos/ automatically.
def resolve_video_source(env_var: str, default_filename: str):
    explicit_override = os.getenv(env_var)
    raw = explicit_override if explicit_override is not None else default_filename

    # Webcam index, e.g. "0"
    if raw.isdigit():
        return int(raw)

    # Network stream: RTSP / RTMP / HTTP(S) -- used verbatim
    if "://" in raw:
        return raw

    p = Path(raw)
    # An explicit env-var override that's already absolute is authoritative,
    # whether or not the file exists yet (e.g. mounting it in later).
    if explicit_override is not None and p.is_absolute():
        return str(p)
    # Otherwise (the built-in default, or a bare filename) resolve it under
    # the project's data/videos/ folder so the project stays portable.
    if p.is_absolute() and p.exists():
        return str(p)
    return str((VIDEOS_DIR / p.name).resolve())


def resolve_model_path(env_var: str, default_filename: str) -> str:
    explicit_override = os.getenv(env_var)
    raw = explicit_override if explicit_override is not None else default_filename
    p = Path(raw)
    if explicit_override is not None and p.is_absolute():
        return str(p)
    if p.is_absolute() and p.exists():
        return str(p)
    return str((MODELS_DIR / p.name).resolve())


# ==================================================
# ATTENDANCE PIPELINE (employee tracking + zones)
# ==================================================
EMPLOYEE_MODEL_PATH = resolve_model_path("PETROLPUMP_EMPLOYEE_MODEL", "employee.pt")
TRACKER_CFG_PATH = str((PROJECT_ROOT / os.getenv("PETROLPUMP_TRACKER_CFG", "custom_bytetrack.yaml")).resolve())
ZONE_FILE_PATH = str((ZONES_DIR / os.getenv("PETROLPUMP_ZONE_FILE", "zones.json")).resolve())
ATTENDANCE_VIDEO_SOURCE = resolve_video_source("PETROLPUMP_ATTENDANCE_VIDEO", "nozzle-video4.mp4")
ATTENDANCE_LOG_PATH = str((OUTPUT_DIR / os.getenv("PETROLPUMP_ATTENDANCE_LOG", "attendance_log.csv")).resolve())

CONF_THRES = float(os.getenv("PETROLPUMP_CONF_THRES", "0.40"))
IMGSZ = int(os.getenv("PETROLPUMP_IMGSZ", "1280"))

ACTIVE_THRESHOLD = float(os.getenv("PETROLPUMP_ACTIVE_THRESHOLD", "3"))
IDLE_THRESHOLD = float(os.getenv("PETROLPUMP_IDLE_THRESHOLD", "5"))
LEFT_TIMEOUT = float(os.getenv("PETROLPUMP_LEFT_TIMEOUT", "60"))


# ==================================================
# FACE RECOGNITION PIPELINE
# ==================================================
EMPLOYEES_PHOTOS_DIR = str((DATABASE_DIR / "employee_photos").resolve())
GALLERY_PATH = str((DATABASE_DIR / os.getenv("PETROLPUMP_GALLERY_FILE", "employee_gallery.pkl")).resolve())
MATCH_THRESHOLD = float(os.getenv("PETROLPUMP_MATCH_THRESHOLD", "0.45"))
FACE_RECOG_EVERY = int(os.getenv("PETROLPUMP_FACE_RECOG_EVERY", "10"))
HEAD_CROP_RATIO = float(os.getenv("PETROLPUMP_HEAD_CROP_RATIO", "0.38"))
HEAD_UPSCALE = float(os.getenv("PETROLPUMP_HEAD_UPSCALE", "3.0"))
NAME_CONFIRM_FRAMES = int(os.getenv("PETROLPUMP_NAME_CONFIRM_FRAMES", "5"))


# ==================================================
# ANPR PIPELINE
# ==================================================
# These two lines are the direct fix for the "ANPR contains absolute Windows
# paths" gap. D:/rf/anpr.pt and D:\ml\petrol pump\Dataset\anpr5.mp4 are gone;
# both are now resolved through the same portable logic as everything else.
ANPR_MODEL_PATH = resolve_model_path("PETROLPUMP_ANPR_MODEL", "anpr.pt")
ANPR_VIDEO_SOURCE = resolve_video_source("PETROLPUMP_ANPR_VIDEO", "anpr6.mp4")

ANPR_OUTPUT_VIDEO_PATH = str((OUTPUT_DIR / os.getenv("PETROLPUMP_ANPR_OUTPUT_VIDEO", "output_video.mp4")).resolve())
ANPR_FINAL_JSON_PATH = str((OUTPUT_DIR / os.getenv("PETROLPUMP_ANPR_FINAL_JSON", "best_plate_per_car.json")).resolve())

PLATE_CONF_THRESHOLD = float(os.getenv("PETROLPUMP_PLATE_CONF_THRESHOLD", "0.25"))
MIN_OCR_CONF = float(os.getenv("PETROLPUMP_MIN_OCR_CONF", "0.10"))
FRAME_RESIZE_WIDTH = int(os.getenv("PETROLPUMP_FRAME_RESIZE_WIDTH", "1500"))
ANPR_IMGSZ = int(os.getenv("PETROLPUMP_ANPR_IMGSZ", "640"))
ANPR_FRAME_STRIDE = max(1, int(os.getenv("PETROLPUMP_ANPR_FRAME_STRIDE", "4")))
ANPR_OCR_EVERY_N_FRAMES = max(1, int(os.getenv("PETROLPUMP_ANPR_OCR_EVERY_N_FRAMES", "8")))
ANPR_DEVICE = os.getenv("PETROLPUMP_ANPR_DEVICE", "cpu")
TRACK_DISTANCE_THRESHOLD = int(os.getenv("PETROLPUMP_TRACK_DISTANCE_THRESHOLD", "120"))
MAX_TRACK_MISS = int(os.getenv("PETROLPUMP_MAX_TRACK_MISS", "20"))

USE_FAST_PLATE_OCR = os.getenv("PETROLPUMP_USE_FAST_PLATE_OCR", "true").lower() == "true"
FAST_PLATE_OCR_MODEL = os.getenv("PETROLPUMP_FAST_PLATE_OCR_MODEL", "cct-s-v2-global-model")

SAVE_VIDEO = os.getenv("PETROLPUMP_SAVE_VIDEO", "true").lower() == "true"

# Below this confidence, a plate is flagged "needs_review" in the exported
# JSON rather than presented as a settled result. 0.70 is a reasonable
# starting point (comfortably above typical correct reads, which tend to
# score 0.79+, and above genuinely-wrong systematic misreads, which have
# been observed around 0.55) -- but this is a general default, not tuned
# to any one video. Recalibrate with real data via the env var below once
# you've benchmarked enough plates to know your own model's confidence
# distribution for correct vs. incorrect reads.
REVIEW_CONFIDENCE_THRESHOLD = float(os.getenv("PETROLPUMP_REVIEW_CONFIDENCE_THRESHOLD", "0.70"))
# Headless-safe: on a server with no display, cv2.imshow throws. Default the
# preview window off unless a display is actually available.
SHOW_WINDOW = os.getenv("PETROLPUMP_SHOW_WINDOW", "true" if os.getenv("DISPLAY") or os.name == "nt" else "false").lower() == "true"


# ==================================================
# RTSP / STREAM ROBUSTNESS
# ==================================================
# Force FFmpeg to use TCP for RTSP (UDP drops packets badly over Wi-Fi/long
# links and causes green-screen/corrupted-frame artifacts). Must be set
# before any cv2.VideoCapture(...) call touches an RTSP URL.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|buffer_size;1024000",
)

RTSP_MAX_RECONNECT_DELAY = float(os.getenv("PETROLPUMP_RTSP_MAX_RECONNECT_DELAY", "10"))
RTSP_INITIAL_RECONNECT_DELAY = float(os.getenv("PETROLPUMP_RTSP_INITIAL_RECONNECT_DELAY", "1"))


# ==================================================
# API / DASHBOARD
# ==================================================
API_HOST = os.getenv("PETROLPUMP_API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("PETROLPUMP_API_PORT", "8000"))


def summary() -> str:
    """Human-readable dump of resolved paths -- handy for a first-run sanity check."""
    lines = [
        "Resolved configuration (portable):",
        f"  PROJECT_ROOT           = {PROJECT_ROOT}",
        f"  EMPLOYEE_MODEL_PATH    = {EMPLOYEE_MODEL_PATH}",
        f"  ATTENDANCE_VIDEO_SOURCE= {ATTENDANCE_VIDEO_SOURCE}",
        f"  ZONE_FILE_PATH         = {ZONE_FILE_PATH}",
        f"  GALLERY_PATH           = {GALLERY_PATH}",
        f"  ANPR_MODEL_PATH        = {ANPR_MODEL_PATH}",
        f"  ANPR_VIDEO_SOURCE      = {ANPR_VIDEO_SOURCE}",
        f"  OUTPUT_DIR             = {OUTPUT_DIR}",
        f"  RUNTIME_STATE_DIR      = {RUNTIME_STATE_DIR}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
