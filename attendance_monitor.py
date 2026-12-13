# ==================================================
# PETROL PUMP - EMPLOYEE MONITORING + FACE RECOGNITION
# Integrates: YOLO + ByteTrack + SCRFD + ArcFace + Zones
# Detecting/ Marking attendance based on the face ananlysis with name
# ==================================================

from ultralytics import YOLO
from insightface.app import FaceAnalysis
import cv2
import json
import numpy as np
import time
import csv
import os
import sys
import pickle
from pathlib import Path
from datetime import datetime
from collections import deque, Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from video_stream import RobustVideoStream
from state_writer import write_state

# ==================================================
# CONFIG  (now resolved centrally in config.py -- see that file to
# override any of these via environment variable instead of editing code)
# ==================================================

EMPLOYEE_MODEL   = config.EMPLOYEE_MODEL_PATH
VIDEO_PATH       = config.ATTENDANCE_VIDEO_SOURCE   # file path, webcam index (int), or rtsp:// URL
ZONE_FILE        = config.ZONE_FILE_PATH
GALLERY_PATH     = config.GALLERY_PATH
TRACKER_CFG      = config.TRACKER_CFG_PATH
ATTENDANCE_FILE  = config.ATTENDANCE_LOG_PATH

CONF_THRES       = config.CONF_THRES
IMGSZ            = config.IMGSZ
MATCH_THRESHOLD  = config.MATCH_THRESHOLD     # face recognition confidence (raise if false matches)

# State machine thresholds
ACTIVE_THRESHOLD = config.ACTIVE_THRESHOLD
IDLE_THRESHOLD   = config.IDLE_THRESHOLD
LEFT_TIMEOUT     = config.LEFT_TIMEOUT

# Face recognition optimization
FACE_RECOG_EVERY = config.FACE_RECOG_EVERY       # re-identify face every N frames (saves GPU)
HEAD_CROP_RATIO  = config.HEAD_CROP_RATIO         # top 38% of body box = head region
HEAD_UPSCALE     = config.HEAD_UPSCALE            # upscale head crop for better detection
NAME_CONFIRM_FRAMES = config.NAME_CONFIRM_FRAMES  # need N consistent matches before assigning name

# How often to publish live status for the dashboard/API (seconds).
# Writing every frame would be wasteful; once a second is plenty for a UI.
STATE_PUBLISH_INTERVAL = 1.0

# ==================================================
# LOAD YOLO EMPLOYEE MODEL
# ==================================================

print("Loading YOLO employee model...")
employee_model = YOLO(EMPLOYEE_MODEL)
print("✅ YOLO loaded")

# ==================================================
# LOAD FACE RECOGNITION (SCRFD + ArcFace) ON GPU
# ==================================================

print("Loading face recognition model on GPU...")
face_app = FaceAnalysis(
    name='buffalo_sc',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=(320, 320))   # small det_size = fast
print("✅ Face recognition loaded on GPU")

# ==================================================
# LOAD EMPLOYEE GALLERY (face fingerprints)
# ==================================================

gallery = {}
if os.path.exists(GALLERY_PATH):
    with open(GALLERY_PATH, 'rb') as f:
        gallery = pickle.load(f)
    print(f"✅ Loaded {len(gallery)} employees from gallery")
else:
    print("⚠️  No gallery found at", GALLERY_PATH)
    print("   Run 1_register_employees.py first to build it")
    print("   Continuing in detection-only mode (no name recognition)")

# ==================================================
# FACE MATCHING FUNCTION
# ==================================================

def identify_face(embedding):
    """Compare face embedding against employee gallery."""
    if not gallery:
        return "Unknown", 0.0

    best_name  = "Unknown"
    best_score = -1.0

    for emp_name, ref_emb in gallery.items():
        score = float(np.dot(embedding, ref_emb))  # cosine similarity
        if score > best_score:
            best_score = score
            best_name  = emp_name

    if best_score >= MATCH_THRESHOLD:
        # "emp_001_john" → "John"
        display = best_name.split("_", 2)[-1].replace("_", " ").title()
        return display, best_score

    return "Unknown", best_score

# ==================================================
# CROP HEAD FROM BODY BBOX
# ==================================================

def crop_head_region(frame, x1, y1, x2, y2):
    """
    Extract head region from body bounding box.
    Takes the top HEAD_CROP_RATIO of the body box and upscales it.
    """
    h = y2 - y1
    head_y2 = y1 + int(h * HEAD_CROP_RATIO)

    # Add small padding
    pad = 10
    hx1 = max(0, x1 - pad)
    hy1 = max(0, y1 - pad)
    hx2 = min(frame.shape[1], x2 + pad)
    hy2 = min(frame.shape[0], head_y2 + pad)

    head_crop = frame[hy1:hy2, hx1:hx2]

    if head_crop.size == 0:
        return None

    # Upscale so face fills enough pixels for SCRFD to detect
    h_crop, w_crop = head_crop.shape[:2]
    new_w = int(w_crop * HEAD_UPSCALE)
    new_h = int(h_crop * HEAD_UPSCALE)
    head_crop = cv2.resize(head_crop, (new_w, new_h))

    return head_crop

# ==================================================
# LOAD ZONES
# ==================================================

print("Loading zones...")
with open(ZONE_FILE, "r") as f:
    zone_cfg = json.load(f)

FRAME_W = zone_cfg["frame_width"]
FRAME_H = zone_cfg["frame_height"]

forecourt_zone  = None
entry_gate_zone = None
nozzle_bays     = []

def point_inside_zone(point, polygon):
    return cv2.pointPolygonTest(polygon, point, False) >= 0

for z in zone_cfg["zones"]:
    polygon = np.array(
        [(int(p[0] * FRAME_W), int(p[1] * FRAME_H)) for p in z["polygon"]],
        dtype=np.int32
    )
    zone_obj = {"type": z["type"], "name": z["name"], "polygon": polygon}

    if z["type"] == "forecourt":
        forecourt_zone = zone_obj
    elif z["type"] == "entry_gate":
        entry_gate_zone = zone_obj
    elif z["type"] == "nozzle_bay":
        nozzle_bays.append(zone_obj)

print(f"✅ Zones loaded: {len(nozzle_bays)} bays")

# ==================================================
# ATTENDANCE LOGGER
# ==================================================

STATE_ARRIVED = "ARRIVED"
STATE_IDLE    = "IDLE"
STATE_ACTIVE  = "ACTIVE"
STATE_LEFT    = "LEFT"

def log_event(emp_id, name, event, zone=""):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    display   = name if name not in ["Unknown", "Detecting..."] else f"EMP-{emp_id}"
    print(f"[EVENT] {display} (ID:{emp_id}) → {event} {zone}")
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow([timestamp, emp_id, display, event, zone])

if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Timestamp", "Track_ID", "Name", "Event", "Zone"])

# ==================================================
# EMPLOYEE STATE STORE
# ==================================================

employees  = {}
# { track_id: {
#     state, arrival_time, last_seen, last_active, bay,
#     name, name_score,
#     name_history (deque),    ← for temporal smoothing
#     face_frame_counter,      ← count frames since last face check
#     last_recog_frame         ← frame number of last recognition
# }}

bay_status = {bay["name"]: [] for bay in nozzle_bays}

# ==================================================
# MAIN LOOP
# ==================================================

cap = RobustVideoStream(VIDEO_PATH).start()

WINDOW_NAME = "Petrol Pump — Employee Monitoring + Face Recognition"
if config.SHOW_WINDOW:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 980, 1200)

frame_count = 0
fps_timer   = time.time()
fps         = 0.0
last_state_publish = 0.0

print("🎥 Starting... Press Q to quit\n")

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    now   = time.time()

    # Reset bay status each frame
    for bay_name in bay_status:
        bay_status[bay_name] = []

    # ==========================================
    # STEP 1 — YOLO EMPLOYEE TRACKING
    # ==========================================

    results = employee_model.track(
        frame,
        tracker=TRACKER_CFG,
        persist=True,
        conf=CONF_THRES,
        iou=0.50,
        imgsz=IMGSZ,
        verbose=False
    )

    # ==========================================
    # STEP 2 — DRAW ZONES
    # ==========================================

    all_zones = []
    if forecourt_zone:  all_zones.append(forecourt_zone)
    if entry_gate_zone: all_zones.append(entry_gate_zone)
    all_zones.extend(nozzle_bays)

    zone_colors = {"forecourt": (255, 0, 0), "entry_gate": (0, 255, 255), "nozzle_bay": (0, 255, 0)}

    for zone in all_zones:
        color   = zone_colors.get(zone["type"], (255, 255, 255))
        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone["polygon"]], color)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [zone["polygon"]], True, color, 2)
        centroid = np.mean(zone["polygon"], axis=0).astype(int)
        cv2.putText(frame, zone["name"], tuple(centroid),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # ==========================================
    # STEP 3 — PROCESS EACH TRACKED EMPLOYEE
    # ==========================================

    if results and results[0].boxes is not None:

        for box in results[0].boxes:

            if box.id is None:
                continue

            track_id = int(box.id[0])
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Foot point for zone detection
            foot = ((x1 + x2) // 2, y2 - 15)

            # ── Zone checks ───────────────────────
            inside_forecourt = False
            if forecourt_zone:
                inside_forecourt = point_inside_zone(foot, forecourt_zone["polygon"])

            if not inside_forecourt:
                continue

            employee_zone = None
            for bay in nozzle_bays:
                if point_inside_zone(foot, bay["polygon"]):
                    employee_zone = bay["name"]
                    break

            # ── Register new employee ──────────────
            if track_id not in employees:
                employees[track_id] = {
                    "state":              STATE_ARRIVED,
                    "arrival_time":       now,
                    "last_seen":          now,
                    "last_active":        now,
                    "bay":                None,
                    "name":               "Detecting...",
                    "name_score":         0.0,
                    "name_history":       deque(maxlen=10),
                    "face_frame_counter": 0,
                }
                log_event(track_id, "Detecting...", "attendance_arrived")
            else:
                employees[track_id]["last_seen"] = now

            emp = employees[track_id]

            # ==========================================
            # STEP 4 — FACE RECOGNITION
            # Run every FACE_RECOG_EVERY frames for speed
            # ==========================================

            emp["face_frame_counter"] += 1

            if emp["face_frame_counter"] % FACE_RECOG_EVERY == 0:

                head_crop = crop_head_region(frame, x1, y1, x2, y2)

                if head_crop is not None and head_crop.shape[0] > 20:

                    try:
                        faces = face_app.get(head_crop)

                        if faces:
                            # Use the most confident face
                            best_face = max(
                                faces,
                                key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1])
                            )
                            candidate_name, score = identify_face(best_face.normed_embedding)

                            # Add to history for temporal smoothing
                            emp["name_history"].append(candidate_name)

                            # Confirm name only if consistent across frames
                            if len(emp["name_history"]) >= NAME_CONFIRM_FRAMES:
                                most_common, count = Counter(emp["name_history"]).most_common(1)[0]
                                if count >= NAME_CONFIRM_FRAMES and most_common != "Unknown":
                                    if emp["name"] != most_common:
                                        emp["name"]       = most_common
                                        emp["name_score"] = score
                                        print(f"✅ Identified EMP-{track_id} as {most_common} ({score:.2f})")

                    except Exception as e:
                        pass  # silently skip face errors

            # ==========================================
            # STEP 5 — STATE MACHINE (unchanged from original)
            # ==========================================

            if employee_zone:
                emp["bay"]         = employee_zone
                emp["last_active"] = now
                bay_status[employee_zone].append(track_id)

                if emp["state"] != STATE_ACTIVE:
                    emp["state"] = STATE_ACTIVE
                    log_event(track_id, emp["name"], "attendance_active", employee_zone)

            elif inside_forecourt:
                idle_time = now - emp["last_active"]
                if idle_time >= IDLE_THRESHOLD and emp["state"] != STATE_IDLE:
                    emp["state"] = STATE_IDLE
                    log_event(track_id, emp["name"], "attendance_idle")

            # ==========================================
            # STEP 6 — DRAW EMPLOYEE BOX + NAME
            # ==========================================

            box_color = (0, 255, 0) if employee_zone else (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Foot dot
            cv2.circle(frame, foot, 5, (255, 0, 0), -1)

            # Name label
            name        = emp["name"]
            score_str   = f"{emp['name_score']:.2f}" if emp["name_score"] > 0 else ""
            status      = emp["state"]
            label       = f"{name}  {score_str}  [{status}]"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 4, y1), box_color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Draw head crop box (visual debug)
            head_y2 = y1 + int((y2 - y1) * HEAD_CROP_RATIO)
            cv2.rectangle(frame, (x1, y1), (x2, head_y2), (255, 255, 0), 1)

    # ==========================================
    # ABSENCE CHECK
    # ==========================================

    for emp_id in list(employees.keys()):
        if now - employees[emp_id]["last_seen"] >= LEFT_TIMEOUT:
            log_event(emp_id, employees[emp_id]["name"], "attendance_left")
            del employees[emp_id]

    # ==========================================
    # BAY STATUS PANEL (top left)
    # ==========================================

    y = 35
    for bay_name, emp_list in bay_status.items():
        names = [employees[eid]["name"] for eid in emp_list if eid in employees]
        if emp_list:
            names_str = ", ".join(names) if names else f"{len(emp_list)} person(s)"
            txt   = f"{bay_name}: ACTIVE — {names_str}"
            color = (0, 255, 0)
        else:
            txt   = f"{bay_name}: EMPTY"
            color = (0, 0, 255)

        cv2.putText(frame, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
        y += 28

    # ==========================================
    # PUBLISH LIVE STATE FOR DASHBOARD/API
    # (throttled -- this is I/O, not detection, so it never touches
    # accuracy; it just lets api/server.py show current status)
    # ==========================================

    if now - last_state_publish >= STATE_PUBLISH_INTERVAL:
        last_state_publish = now
        try:
            write_state("attendance", {
                "bays": {
                    bay_name: ("active" if emp_list else "empty")
                    for bay_name, emp_list in bay_status.items()
                },
                "bay_occupants": {
                    bay_name: [employees[eid]["name"] for eid in emp_list if eid in employees]
                    for bay_name, emp_list in bay_status.items()
                },
                "employees_present": [
                    emp["name"] for emp in employees.values() if emp["name"] not in ("Detecting...",)
                ],
                "employee_count": len(employees),
                "fps": round(fps, 1),
                "last_updated": now,
            })
        except Exception:
            pass  # dashboard I/O must never crash the detection loop

    # ==========================================
    # FPS COUNTER
    # ==========================================

    elapsed = time.time() - fps_timer
    if elapsed >= 1.0:
        fps       = frame_count / elapsed
        fps_timer = time.time()
        frame_count = 0

    cv2.putText(frame, f"FPS: {fps:.1f}", (FRAME_W - 130, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Employees: {len(employees)}", (FRAME_W - 200, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    if config.SHOW_WINDOW:
        try:
            display_frame = cv2.resize(
                frame,
                (1400, 800),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(WINDOW_NAME, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        except cv2.error:
            # No display available (e.g. running on a headless server) --
            # keep processing and publishing to the dashboard/API instead.
            config.SHOW_WINDOW = False

cap.release()
if config.SHOW_WINDOW:
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass
print("\n✅ Session ended. Attendance saved to", ATTENDANCE_FILE)