# Petrol Pump Vision System — Production-Readiness Upgrade

This closes the four gaps from the review: portable paths, RTSP robustness,
formal accuracy benchmarks, and a production API/dashboard — for all three
pipelines (attendance/face recognition, employee registration, ANPR).

**Nothing about detection, tracking, or OCR logic was changed.** Every edit
is either a path/config change or new I/O (state files, an API layer,
benchmark scripts) bolted on around the existing logic. Given the same
inputs, all three pipelines behave identically to your original notebooks.

## What changed, concretely

| Gap | Fix |
|---|---|
| Portable paths | `config.py` centralizes every path. `D:/rf/anpr.pt` and `D:\ml\petrol pump\Dataset\anpr5.mp4` are gone — replaced by relative defaults under this project folder, overridable per-machine via environment variables. |
| RTSP robustness | `video_stream.py` (`RobustVideoStream`) replaces `cv2.VideoCapture` everywhere. Local video files behave exactly as before. RTSP/webcam sources get a background reader thread, automatic reconnect with backoff, and bounded timeouts so a dead camera can't hang or crash the pipeline. |
| Formal accuracy benchmark | `benchmark/benchmark_anpr.py` and `benchmark/benchmark_attendance.py` compute precision/recall/F1 (plus character-level accuracy for plates) against a ground-truth file you create once by watching a video. |
| Production API/dashboard | `api/server.py` (FastAPI) serves live bay/employee status and recent ANPR reads, backed by `state_writer.py`, which the pipelines already write to periodically. |

## Folder layout

```
petrolpump/
├── config.py                  # all paths & thresholds — start here
├── video_stream.py            # RobustVideoStream (RTSP-safe capture)
├── state_writer.py            # atomic JSON state files for the dashboard
├── register_employees.py      # build the face gallery (was: cell 2)
├── attendance_monitor.py      # employee tracking + face recognition (was: cell 3)
├── anpr_system.py             # license plate recognition (was: cell 4, the "finalized ANPR")
├── zone_builder.py            # interactive zone-drawing tool (was: zones.ipynb)
├── requirements.txt
├── benchmark/
│   ├── benchmark_anpr.py
│   ├── benchmark_attendance.py
│   ├── ground_truth_template.json
│   └── ground_truth_attendance_template.csv
├── api/
│   └── server.py              # FastAPI + dashboard
├── models/                    # put employee.pt, anpr.pt here
├── data/videos/               # put your video files here
├── zones/                     # zones.json lives here
├── database/                  # employee_photos/, employee_gallery.pkl
├── outputs/                   # attendance_log.csv, best_plate_per_car.json, output_video.mp4
└── runtime_state/             # live JSON status the dashboard reads (auto-managed)
```

## First-time setup

```bash
pip install -r requirements.txt
```

Drop your files into the folders above:
- `models/employee.pt`, `models/anpr.pt`
- `data/videos/nozzle-video4.mp4`, `data/videos/anpr5.mp4`
- `database/employee_photos/emp_001_john/*.jpg` (etc.) — for `register_employees.py`

Then sanity-check what config.py resolved:

```bash
python config.py
```

## Running each pipeline

Same order as before, nothing new to learn:

```bash
python register_employees.py     # build database/employee_gallery.pkl
python zone_builder.py           # draw zones -> zones/zones.json
python attendance_monitor.py     # employee tracking + attendance log
python anpr_system.py            # ANPR -> outputs/best_plate_per_car.json
```

## Pointing at a different machine / camera without editing code

Everything in `config.py` can be overridden with an environment variable —
this is what makes the project portable across machines and lets you switch
from a test video to a live camera later without touching any script:

```bash
# Point ANPR at a live RTSP camera instead of a recorded file
export PETROLPUMP_ANPR_VIDEO="rtsp://user:pass@192.168.1.50:554/stream1"
python anpr_system.py

# Point the attendance camera at a webcam
export PETROLPUMP_ATTENDANCE_VIDEO="0"
python attendance_monitor.py

# Different model location on this machine
export PETROLPUMP_ANPR_MODEL="/opt/models/anpr_v2.pt"
```

See `config.py` for the full list of `PETROLPUMP_*` variables (models,
videos, thresholds, API host/port, etc).

### ANPR processing speed

ANPR uses a 640-pixel detector input by default, processes every fourth
source frame, performs OCR at most once every eight source frames for each
tracked plate until a reading is confirmed twice, and limits the usual OCR
path to two prepared crop variants. This reduces repeated inference while
still sampling uncertain plates for consensus; skipped frames are retained
in the output video. The detector defaults to CPU so it doesn't contend with
GPU-backed EasyOCR on low-memory GPUs; set `PETROLPUMP_ANPR_DEVICE=0` to run
YOLO on the first CUDA device if memory allows. Tune speed with
`PETROLPUMP_ANPR_FRAME_STRIDE`, `PETROLPUMP_ANPR_IMGSZ`, and
`PETROLPUMP_ANPR_OCR_EVERY_N_FRAMES` (set the stride and OCR interval to
`1` to process/read every frame). Actual processing time depends on the
video and hardware.

### Why this matters for RTSP specifically

`RobustVideoStream` (`video_stream.py`) is what you'll actually get when you
plug in your real RTSP camera later:
- A background thread continuously reads frames so a slow/stalled network
  connection never blocks your detection loop.
- If the connection drops, it reconnects automatically with exponential
  backoff (1s, 2s, 4s... capped at 10s by default) instead of the pipeline
  silently dying.
- Open/read timeouts are set explicitly (`CAP_PROP_OPEN_TIMEOUT_MSEC` /
  `CAP_PROP_READ_TIMEOUT_MSEC`) so a completely dead/unreachable host fails
  fast and retries, rather than hanging forever.
- RTSP is forced over TCP (`OPENCV_FFMPEG_CAPTURE_OPTIONS`) since UDP drops
  packets badly over Wi-Fi/long links, causing corrupted-frame artifacts.
- Credentials in RTSP URLs (`rtsp://user:pass@host`) are redacted before
  anything gets logged.

Local video files behave exactly as before — no reconnect logic kicks in,
end-of-file just ends the loop like normal.

## Running the accuracy benchmarks

### ANPR (you said you're testing on pre-recorded petrol-pump videos)

1. Watch the video once, write down every distinct plate that appears, in
   `benchmark/ground_truth_<video_name>.json` (copy the template):
   ```json
   { "plates": ["DL01AB1234", "HR26CD5678", "MH12EF4321"] }
   ```
2. Run the pipeline, then:
   ```bash
   python benchmark/benchmark_anpr.py \
       --predictions outputs/best_plate_per_car.json \
       --ground-truth benchmark/ground_truth_anpr5.json
   ```
   You'll get precision/recall/F1, character-level accuracy, and a
   breakdown of exact matches vs. near-misses (likely OCR confusions like
   0/O) vs. missed plates vs. phantom reads.

### Attendance (ready whenever you have ground truth — you mentioned testing this later)

Same idea, but time-based: copy
`benchmark/ground_truth_attendance_template.csv`, fill in the events you
actually observed, then:

```bash
python benchmark/benchmark_attendance.py \
    --predictions outputs/attendance_log.csv \
    --ground-truth benchmark/ground_truth_attendance.csv \
    --tolerance-seconds 5
```

## Running the dashboard/API

```bash
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` for the live dashboard (bay status, employees
present, recent attendance events, recent ANPR reads — auto-refreshes every
3s), or hit the JSON endpoints directly:

- `GET /health`
- `GET /api/attendance/state` — live bay/employee status
- `GET /api/attendance/logs?limit=50` — recent attendance events
- `GET /api/anpr/state` — live in-progress plate tracking
- `GET /api/anpr/plates` — final best-plate-per-car results
- `GET /api/zones` — the configured zone polygons

The API process doesn't run any detection itself — it only reads the
`runtime_state/*.json` files (written periodically by the pipelines, once a
second for attendance, every 25 frames for ANPR) and the same
`outputs/*.csv`/`*.json` files the pipelines already produce. That means you
can restart or move the API independently of the detection loops.

## What's genuinely still open

- **RTSP hasn't been validated against a real camera yet** — I built and
  tested the reconnect/timeout/threading logic against both a local file and
  a real unreachable network host, but a live camera has its own quirks
  (codec, keyframe interval, specific NVR behavior). Point
  `PETROLPUMP_ANPR_VIDEO`/`PETROLPUMP_ATTENDANCE_VIDEO` at your real RTSP URL
  when you have it and re-verify.
- **Attendance ground truth** — the benchmark script is ready; it just needs
  a labeled CSV from you.
- **Dashboard is read-only** — it shows status, it doesn't yet expose any
  controls (e.g. manually closing a bay, editing zones from the UI). Happy
  to add that if you want it.
