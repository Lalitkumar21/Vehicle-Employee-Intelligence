#final zone defining
import cv2
import json
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# ==================================================
# CONFIG  (paths now resolved centrally in config.py -- override via
# PETROLPUMP_ATTENDANCE_VIDEO / PETROLPUMP_ZONE_FILE env vars instead of
# editing this file, so the same zones.json path is used consistently
# by this tool, attendance_monitor.py, and the dashboard API)
# ==================================================

VIDEO_PATH = config.ATTENDANCE_VIDEO_SOURCE
ZONES_OUTPUT_PATH = config.ZONE_FILE_PATH

FRAME_W = 1680
FRAME_H = 1080

# ==================================================
# LOAD FIRST FRAME
# ==================================================

cap = cv2.VideoCapture(VIDEO_PATH)

ret, frame = cap.read()

if not ret:
    print("Cannot read video")
    exit()

cap.release()

frame = cv2.resize(
    frame,
    (FRAME_W, FRAME_H)
)

base_frame = frame.copy()
display_frame = frame.copy()

# ==================================================
# GLOBALS
# ==================================================

points = []
zones = []

nozzle_id = 1

current_zone_type = "forecourt"
current_zone_name = "FORECOURT"

# ==================================================
# COLORS
# ==================================================

ZONE_COLORS = {
    "forecourt": (255, 0, 0),
    "entry_gate": (0, 255, 255),
    "nozzle_bay": (0, 255, 0)
}

# ==================================================
# REDRAW
# ==================================================

def redraw():

    global display_frame

    display_frame = base_frame.copy()

    # ------------------------------------------
    # DRAW SAVED ZONES
    # ------------------------------------------

    for zone in zones:

        polygon = np.array(
            [
                (
                    int(p[0] * FRAME_W),
                    int(p[1] * FRAME_H)
                )
                for p in zone["polygon"]
            ],
            dtype=np.int32
        )

        color = ZONE_COLORS.get(
            zone["type"],
            (255,255,255)
        )

        overlay = display_frame.copy()

        cv2.fillPoly(
            overlay,
            [polygon],
            color
        )

        cv2.addWeighted(
            overlay,
            0.15,
            display_frame,
            0.85,
            0,
            display_frame
        )

        cv2.polylines(
            display_frame,
            [polygon],
            True,
            color,
            2
        )

        centroid = np.mean(
            polygon,
            axis=0
        ).astype(int)

        cv2.putText(
            display_frame,
            zone["name"],
            tuple(centroid),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    # ------------------------------------------
    # CURRENT POLYGON
    # ------------------------------------------

    for i, p in enumerate(points):

        cv2.circle(
            display_frame,
            p,
            5,
            (0,255,0),
            -1
        )

        cv2.putText(
            display_frame,
            str(i+1),
            (p[0]+5, p[1]-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255,255,255),
            1
        )

        if i > 0:

            cv2.line(
                display_frame,
                points[i-1],
                points[i],
                (0,255,0),
                2
            )

    # show closing edge

    if len(points) >= 3:

        cv2.line(
            display_frame,
            points[-1],
            points[0],
            (100,255,100),
            1
        )

    # ------------------------------------------
    # MODE DISPLAY
    # ------------------------------------------

    cv2.putText(
        display_frame,
        f"MODE: {current_zone_name}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        3
    )

    cv2.imshow(
        "Zone Builder",
        display_frame
    )

# ==================================================
# MOUSE CALLBACK
# ==================================================

def mouse_callback(event, x, y, flags, param):

    global points
    global zones
    global nozzle_id
    global current_zone_name

    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x,y))

        print(
            f"Point ({x},{y}) "
            f"-> "
            f"({x/FRAME_W:.4f}, {y/FRAME_H:.4f})"
        )

        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN:

        if len(points) < 3:

            print(
                "Need at least 3 points"
            )

            return

        norm_points = [
            [
                px / FRAME_W,
                py / FRAME_H
            ]
            for px, py in points
        ]

        zone = {

            "type": current_zone_type,

            "name": current_zone_name,

            "polygon": norm_points
        }

        zones.append(zone)

        print(
            f"Saved {current_zone_name}"
        )

        if current_zone_type == "nozzle_bay":

            nozzle_id += 1

            globals()["current_zone_name"] = (
                f"NOZZLE_BAY_{nozzle_id}"
            )

        points.clear()

        redraw()

    elif event == cv2.EVENT_MBUTTONDOWN:

        if len(points):

            removed = points.pop()

            print(
                f"Removed {removed}"
            )

            redraw()

# ==================================================
# WINDOW
# ==================================================

cv2.namedWindow(
    "Zone Builder",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Zone Builder",
    1200,
    750
)

cv2.setMouseCallback(
    "Zone Builder",
    mouse_callback
)

redraw()

# ==================================================
# INSTRUCTIONS
# ==================================================

print("\n==============================")
print("ZONE BUILDER")
print("==============================")

print("\n1 -> FORECOURT")
print("2 -> ENTRY_GATE")
print("3 -> NOZZLE_BAY")

print("\nMouse:")
print("Left Click   -> Add Point")
print("Right Click  -> Save Zone")
print("Middle Click -> Undo Point")

print("\nKeyboard:")
print("D -> Delete Last Zone")
print("Q -> Save & Exit")

# ==================================================
# MAIN LOOP
# ==================================================

while True:

    key = cv2.waitKey(1) & 0xFF

    # -----------------------------
    # FORECOURT
    # -----------------------------

    if key == ord("1"):

        current_zone_type = "forecourt"
        current_zone_name = "FORECOURT"

        print(
            "\nMODE -> FORECOURT"
        )

        redraw()

    # -----------------------------
    # ENTRY
    # -----------------------------

    elif key == ord("2"):

        current_zone_type = "entry_gate"
        current_zone_name = "ENTRY_GATE"

        print(
            "\nMODE -> ENTRY_GATE"
        )

        redraw()

    # -----------------------------
    # NOZZLE
    # -----------------------------

    elif key == ord("3"):

        current_zone_type = "nozzle_bay"
        current_zone_name = (
            f"NOZZLE_BAY_{nozzle_id}"
        )

        print(
            f"\nMODE -> {current_zone_name}"
        )

        redraw()

    # -----------------------------
    # DELETE LAST
    # -----------------------------

    elif key == ord("d"):

        if len(zones):

            removed = zones.pop()

            print(
                f"Deleted {removed['name']}"
            )

            redraw()

    # -----------------------------
    # QUIT
    # -----------------------------

    elif key == ord("q"):

        break

cv2.destroyAllWindows()

# ==================================================
# SAVE JSON
# ==================================================

zone_config = {

    "camera_id": "pump_station_01",

    "frame_width": FRAME_W,

    "frame_height": FRAME_H,

    "zones": zones
}

with open(
    ZONES_OUTPUT_PATH,
    "w"
) as f:

    json.dump(
        zone_config,
        f,
        indent=4
    )

print("\nSaved Successfully")

print(
    f"Total Zones: {len(zones)}"
)

print(
    f"Output -> {ZONES_OUTPUT_PATH}"
)