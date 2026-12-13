## Project overview

This project is a **human activity and workspace utilization analysis system** for CCTV footage from a petrol station. It detects people, assigns persistent tracking IDs, determines whether they are inside predefined pump/workspace regions, classifies their activity, displays annotations, and generates activity logs.

The repository is small and has two implementations:

1. **Notebook implementation** — batch processing without a graphical UI.
2. **Streamlit implementation** — interactive web interface for uploading and analyzing videos.

---

## Repository structure

| File | Purpose |
|---|---|
| `with UI-design/station-model.py` | Streamlit application with upload controls, live video display, metrics, and CSV download |
| `station-model.ipynb` | Original notebook-based processing pipeline |
| `requirements.txt` | Python dependencies |
| `activity_log.csv` | Example/generated activity log |
| `petrol-pump_compress.mp4` | Main reference CCTV video |
| `Recording.mp4` | Sample/demo video |
| `README.md` | High-level project description |

---

# 1. Streamlit application

The main interactive application is `station-model.py`.

It is intended to be started with:

```powershell
streamlit run "with UI-design\station-model.py"
```

## Imports and technology choices

At the top of the file, the application imports:

- `streamlit` for the web UI
- `opencv-python` for video reading, drawing, color conversion, and ROI geometry
- `numpy` for polygon coordinates
- `pandas` for activity logs
- `ultralytics` for YOLO object detection and tracking
- `math` for movement-distance calculations
- `tempfile` for storing uploaded videos
- `datetime` for timestamps

The required packages are listed in `requirements.txt`.

---

## Model loading and caching

The application configures the Streamlit page and loads a YOLOv8 model:

```python
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')
```

This is important because loading a YOLO model is expensive. `st.cache_resource` ensures that the model is reused instead of being loaded again every time Streamlit reruns the script.

The model file `yolov8n.pt` is expected to be available locally or downloaded by the Ultralytics package when first used.

---

## Helper functions

### `calculate_movement`

```python
def calculate_movement(history):
    if len(history) < 2: return 0.0
    return math.dist(history[0], history[-1])
```

Each person has a history of tracked positions. The function calculates the Euclidean distance between:

- The oldest stored position
- The newest stored position

A small distance means the person has remained mostly stationary.

The application uses a configurable movement history controlled by `MAX_HISTORY`.

### `check_in_roi`

```python
def check_in_roi(point, rois):
    for roi in rois:
        if cv2.pointPolygonTest(roi, point, False) >= 0:
            return True
    return False
```

This determines whether a point is inside any configured polygonal region of interest.

The point used by the application is the **bottom-center of the person’s bounding box**, which approximates the person’s foot position. This is more useful than using the center of the bounding box because workspace membership is based on where the person is standing.

---

# 2. User interface flow

The sidebar provides:

- Video upload
- Stationary movement threshold
- Tracking history length

The upload control accepts:

```python
.mp4, .avi, .mov
```

The uploaded file is copied into a temporary file so OpenCV can open it:

```python
tfile = tempfile.NamedTemporaryFile(delete=False)
tfile.write(uploaded_file.read())
video_path = tfile.name
```

The video is processed only after the user presses:

```text
Start Processing Video
```

The main page contains:

- A video frame display
- Live working-person count
- Live idle-person count
- Recent activity/log placeholders

---

# 3. Region of interest configuration

The application uses two hardcoded rectangular polygons:

```python
ROI_PUMP_LEFT = np.array([
    [380, 150],
    [480, 150],
    [480, 350],
    [380, 350]
], np.int32)

ROI_PUMP_RIGHT = np.array([
    [550, 150],
    [680, 150],
    [680, 350],
    [550, 350]
], np.int32)
```

These represent the two petrol-pump workspace areas.

The ROIs are combined into:

```python
ROIS = [ROI_PUMP_LEFT, ROI_PUMP_RIGHT]
```

The coordinates are fixed to the expected camera resolution and camera viewpoint. If a different CCTV camera or resolution is used, these coordinates will need to be changed.

---

# 4. Detection and tracking pipeline

For each video frame, the application calls:

```python
results = model.track(
    frame,
    persist=True,
    tracker="botsort.yaml",
    verbose=False
)
```

This performs:

1. Person/object detection using YOLOv8
2. Multi-object tracking using BoT-SORT
3. Persistent IDs across frames

The code extracts:

```python
boxes = results[0].boxes.xyxy.cpu().numpy()
track_ids = results[0].boxes.id.cpu().numpy()
classes = results[0].boxes.cls.cpu().numpy()
```

These represent:

- Bounding-box coordinates
- Tracking IDs
- Detected object classes

Only class `0` is processed:

```python
if int(cls) != 0:
    continue
```

For the standard COCO YOLO model, class `0` represents a person.

---

# 5. Position history

For every tracked person, the code stores the bottom-center point:

```python
bottom_center = (int((x1 + x2) / 2), y2)
```

The history is stored in a dictionary:

```python
track_history = {}
```

The structure is conceptually:

```text
track_history = {
    4: [(x1, y1), (x2, y2), ...],
    8: [(x1, y1), (x2, y2), ...]
}
```

The history is limited to the configured number of frames:

```python
if len(track_history[track_id]) > MAX_HISTORY:
    track_history[track_id].pop(0)
```

This prevents memory usage from growing indefinitely.

---

# 6. Activity classification

The classification logic uses two inputs:

```python
is_in_workspace = check_in_roi(bottom_center, ROIS)
movement_distance = calculate_movement(track_history[track_id])
is_stationary = movement_distance < STATIONARY_THRESHOLD
```

The current Streamlit logic is:

```python
if is_in_workspace and is_stationary:
    state = "Working"
elif not is_in_workspace and not is_stationary:
    state = "Moving"
else:
    state = "Idle"
```

This creates the following behavior:

| Inside ROI | Stationary | Classification |
|---|---|---|
| Yes | Yes | Working |
| No | No | Moving |
| Yes | No | Idle |
| No | Yes | Idle |

The interpretation is:

- **Working**: person is inside a pump workspace and mostly stationary
- **Moving**: person is outside the workspace and actively moving
- **Idle**: all other combinations

The user can adjust:

- `STATIONARY_THRESHOLD`: movement distance below which a person is considered stationary
- `MAX_HISTORY`: number of frames used to calculate movement

A lower threshold makes the system more sensitive to small movements. A larger history window makes movement estimation smoother but slower to react.

---

# 7. Visualization

For each detected person, the application draws:

- Bounding box
- Tracking ID
- Activity state
- Color based on state

The colors are:

```text
Working -> Green
Moving  -> Orange
Idle    -> Red
```

The ROI polygons are drawn in blue.

The frame is converted from OpenCV’s BGR format to RGB before being displayed by Streamlit:

```python
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
stframe.image(frame_rgb, channels="RGB")
```

This conversion is necessary because OpenCV reads images in BGR order while Streamlit expects RGB ordering.

---

# 8. Live metrics

The application maintains counters for the current frame:

```python
current_working = 0
current_idle = 0
```

These are displayed through a Streamlit placeholder:

```python
st_metrics.markdown(
    f"""
    ### Live Status
    * **People Working:** {current_working}
    * **People Idle:** {current_idle}
    """
)
```

The counters are refreshed as each frame is processed.

There is no separate counter for the `Moving` state in the current UI, even though moving states are classified and displayed on the video.

---

# 9. Activity logging

The application logs activity approximately once per second:

```python
if frame_count % fps == 0:
    activity_logs.append({
        "Timestamp": current_time,
        "Person_ID": track_id,
        "State": state
    })
```

The resulting records are converted to a pandas DataFrame and shown in the UI.

Users can download the generated log as:

```text
activity_logs.csv
```

The example repository log is `activity_log.csv`. Its columns are:

```text
Timestamp
Person_ID
Activity_State
In_ROI
```

The Streamlit output currently contains only:

```text
Timestamp
Person_ID
State
```

So the notebook and Streamlit versions do not produce exactly the same CSV schema.

---

# 10. Notebook implementation

The notebook `station-model.ipynb` contains the original batch-processing workflow.

Its intended flow is:

```text
Load configuration
    ↓
Load YOLO model
    ↓
Define pump ROIs
    ↓
Open CCTV video
    ↓
Process every frame
    ↓
Detect and track people
    ↓
Classify activity
    ↓
Draw annotations
    ↓
Write output video
    ↓
Export CSV activity log
```

## Notebook configuration

The notebook defines:

```python
VIDEO_PATH = 'petrol-pump_compress.mp4'
OUTPUT_PATH = 'output_video.mp4'
LOG_FILE = 'activity_log.csv'
```

It also defines the same pump ROIs, movement history size, and stationary threshold as the Streamlit app.

## Video writer

The notebook reads the input video dimensions and frame rate:

```python
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
```

It creates an output writer:

```python
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)
```

Unlike the Streamlit app, the notebook saves an annotated output video.

## ROI filtering

The notebook checks whether a person is inside an ROI before updating their history:

```python
inside_roi = check_in_roi(bottom_center, ROIS)

if not inside_roi:
    continue
```

This means the notebook primarily analyzes people who are already inside the pump/workspace regions.

As a result, its `"Moving"` branch is effectively difficult or impossible to reach because people outside the ROI are skipped before classification.

## Movement trails

The notebook additionally draws movement trails:

```python
points = np.hstack(track_history[track_id])
cv2.polylines(
    frame,
    [points],
    isClosed=False,
    color=(255, 255, 0),
    thickness=1
)
```

This makes it possible to visually inspect the path followed by each tracked person.

## Notebook log format

The notebook records:

```python
{
    "Timestamp": current_time,
    "Person_ID": track_id,
    "Activity_State": state,
    "In_ROI": is_in_workspace
}
```

It writes these records using:

```python
df = pd.DataFrame(activity_logs)
df.to_csv(LOG_FILE, index=False)
```

---

# 11. Important implementation observations

## The notebook and UI are not completely identical

Although the README describes them as equivalent versions, there are meaningful differences:

- The notebook writes an annotated output video; the Streamlit app displays frames live but does not save a processed video.
- The notebook logs `Activity_State` and `In_ROI`; the Streamlit app logs `State`.
- The notebook skips people outside an ROI; the Streamlit app classifies people both inside and outside the ROI.
- The notebook draws movement trails; the Streamlit app does not.
- The Streamlit UI allows the user to change thresholds dynamically; the notebook uses fixed values.

## Potential file-path inconsistency

The notebook configuration uses:

```python
VIDEO_PATH = 'petrol-pump_compress.mp4'
```

but later opens:

```python
cap = cv2.VideoCapture('petrol-pump.mp4')
```

The repository contains `petrol-pump_compress.mp4`, not `petrol-pump.mp4`. Therefore, the notebook may fail to open the input video unless the filename is corrected.

## Unused imports

The notebook imports MediaPipe:

```python
import mediapipe as mp
```

but does not use it. The current project is based on YOLO detection and BoT-SORT tracking, not pose estimation.

## Hardcoded camera assumptions

The ROI coordinates are tied to a particular camera layout and resolution. For reliable deployment, the system would benefit from configurable ROI selection or normalized coordinates.

## Movement calculation limitation

Movement is measured as the straight-line distance between the oldest and newest points in the history. This does not measure the total path traveled.

For example, if a person moves in a circle and returns to the starting point, the calculated movement can be close to zero even though the person moved significantly. A path-length calculation could provide a more accurate movement measure.

## Timestamp behavior

The system uses the machine’s current time:

```python
datetime.now()
```

rather than deriving timestamps from the video frame position. This means log times represent processing time, not necessarily the actual time recorded in the CCTV footage.

---

# 12. End-to-end example

For a person detected at tracking ID `8`:

1. YOLO detects the person.
2. BoT-SORT assigns or maintains ID `8`.
3. The bottom-center of the bounding box is calculated.
4. The point is checked against both pump ROIs.
5. The point is added to `track_history[8]`.
6. Movement over the configured history window is calculated.
7. The person is classified as `Working`, `Moving`, or `Idle`.
8. The bounding box and label are drawn.
9. A live counter is updated.
10. Once per second, a log row may be added for ID `8`.
11. At the end, the logs can be viewed and downloaded as CSV.

---

## Overall architecture

```text
CCTV video / uploaded video
            ↓
       OpenCV reader
            ↓
       YOLOv8 detector
            ↓
       BoT-SORT tracker
            ↓
   Persistent person track IDs
            ↓
   Bottom-center position tracking
            ↓
       ROI membership test
            ↓
      Movement calculation
            ↓
       Activity classification
            ↓
 ┌──────────────────────────────┐
 │ Live annotated video display  │
 │ Live activity counters        │
 │ Activity DataFrame            │
 │ Downloadable CSV log          │
 └──────────────────────────────┘
```

In short, this is a computer-vision monitoring system that combines **object detection**, **multi-person tracking**, **geometric workspace detection**, and **simple rule-based activity classification**.

**Task completed:** Completed a code-based project overview covering the repository structure, Streamlit app, notebook pipeline, YOLO/BoT-SORT tracking, ROI logic, activity classification, logging, outputs, and important implementation differences/issues.