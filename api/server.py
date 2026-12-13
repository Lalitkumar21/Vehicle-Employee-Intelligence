"""
Production API + dashboard for the petrol-pump vision system.

Run it
------
    pip install fastapi uvicorn
    python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
    (or: python api/server.py)

Then open http://<host>:8000/ for the live dashboard, or hit the JSON
endpoints directly:

    GET /health
    GET /api/attendance/state          - live bay/employee status
    GET /api/attendance/logs?limit=50  - recent attendance events
    GET /api/anpr/state                - live in-progress plate tracking
    GET /api/anpr/plates               - final best-plate-per-car results
    GET /api/zones                     - the configured zone polygons

How it gets data
-----------------
This process does NOT run any detection itself -- it only reads:
  - runtime_state/*.json  (live status, written periodically by the
    detection loops via state_writer.write_state(...))
  - outputs/attendance_log.csv and outputs/best_plate_per_car.json
    (the same files the pipelines already produce)

That keeps the API decoupled from the detection loops: it can be restarted,
scaled, or moved to another machine without touching the CV pipelines, and
the CV pipelines have zero dependency on FastAPI even being installed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from state_writer import read_state  # noqa: E402

app = FastAPI(title="Petrol Pump Monitoring API", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/attendance/state")
def attendance_state():
    return JSONResponse(read_state("attendance"))


@app.get("/api/attendance/logs")
def attendance_logs(limit: int = Query(50, ge=1, le=1000)):
    path = Path(config.ATTENDANCE_LOG_PATH)
    if not path.exists():
        return JSONResponse([])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return JSONResponse(rows[-limit:][::-1])  # most recent first


@app.get("/api/anpr/state")
def anpr_state():
    return JSONResponse(read_state("anpr"))


@app.get("/api/anpr/plates")
def anpr_plates():
    path = Path(config.ANPR_FINAL_JSON_PATH)
    if not path.exists():
        return JSONResponse([])
    try:
        return JSONResponse(json.loads(path.read_text()))
    except json.JSONDecodeError:
        return JSONResponse([])


@app.get("/api/zones")
def zones():
    path = Path(config.ZONE_FILE_PATH)
    if not path.exists():
        return JSONResponse({"zones": []})
    try:
        return JSONResponse(json.loads(path.read_text()))
    except json.JSONDecodeError:
        return JSONResponse({"zones": []})


DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Petrol Pump Monitoring</title>
<style>
  body { font-family: -apple-system, Arial, sans-serif; margin: 0; background: #0f1115; color: #e6e6e6; }
  header { padding: 16px 24px; background: #171a21; border-bottom: 1px solid #2a2e37; }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; }
  main { padding: 20px 24px; display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .card { background: #171a21; border: 1px solid #2a2e37; border-radius: 10px; padding: 16px 18px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.04em; color: #9aa4b2; }
  .bay-row, .plate-row, .log-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid #22262f; font-size: 14px; }
  .bay-row:last-child, .plate-row:last-child, .log-row:last-child { border-bottom: none; }
  .badge { padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .badge.active { background: #1e4d2b; color: #7ee2a8; }
  .badge.idle { background: #4d3f1e; color: #e2c87e; }
  .badge.empty { background: #33373f; color: #9aa4b2; }
  .muted { color: #6b7280; font-size: 12px; }
  #err { color: #f87171; font-size: 13px; }
</style>
</head>
<body>
<header><h1>Petrol Pump Monitoring &mdash; Live Dashboard</h1></header>
<main>
  <div class="card"><h2>Bay Status</h2><div id="bays"></div></div>
  <div class="card"><h2>Employees Present</h2><div id="employees"></div></div>
  <div class="card"><h2>Recent Attendance Events</h2><div id="logs"></div></div>
  <div class="card"><h2>Recent ANPR Plates</h2><div id="plates"></div></div>
</main>
<div id="err"></div>
<script>
async function refresh() {
  try {
    const [attState, logs, anprPlates] = await Promise.all([
      fetch('/api/attendance/state').then(r => r.json()),
      fetch('/api/attendance/logs?limit=15').then(r => r.json()),
      fetch('/api/anpr/plates').then(r => r.json()),
    ]);

    const bays = attState.bays || {};
    document.getElementById('bays').innerHTML = Object.keys(bays).length
      ? Object.entries(bays).map(([name, status]) =>
          `<div class="bay-row"><span>${name}</span><span class="badge ${status}">${status}</span></div>`
        ).join('')
      : '<div class="muted">No data yet</div>';

    const emp = attState.employees_present || [];
    document.getElementById('employees').innerHTML = emp.length
      ? emp.map(e => `<div class="bay-row"><span>${e}</span></div>`).join('')
      : '<div class="muted">No one currently present</div>';

    document.getElementById('logs').innerHTML = logs.length
      ? logs.map(l => `<div class="log-row"><span>${l.Timestamp || l.timestamp}</span><span>${l.Name || l.name} &mdash; ${l.Event || l.event}</span></div>`).join('')
      : '<div class="muted">No events yet</div>';

    const plates = Array.isArray(anprPlates) ? anprPlates.slice(-15).reverse() : [];
    document.getElementById('plates').innerHTML = plates.length
      ? plates.map(p => `<div class="plate-row"><span>Car ${p.car_id ?? ''}</span><span>${p.plate ?? p.best_plate ?? ''}</span></div>`).join('')
      : '<div class="muted">No plates read yet</div>';

    document.getElementById('err').textContent = '';
  } catch (e) {
    document.getElementById('err').textContent = 'Could not reach API: ' + e;
  }
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
