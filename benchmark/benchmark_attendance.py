"""
Formal accuracy benchmark for the attendance / employee-monitoring pipeline.

Status: ready to use, waiting on ground truth
-----------------------------------------------
You mentioned attendance ground truth will be created later -- this script
is fully functional now; it just needs a labeled CSV to compare against.
Point it at attendance_log.csv (the pipeline's real output, columns:
Timestamp, Track_ID, Name, Event, Zone) and a ground-truth CSV you create by
watching the recorded video once and noting down what actually happened
(see ground_truth_attendance_template.csv).

What it measures
-----------------
Attendance events are timestamped, not exact-string, so instead of an
edit-distance match (like the ANPR benchmark) this matches events by
(event_type, employee_name) within a time-tolerance window (default: 5
seconds), using optimal bipartite matching so nearby-but-not-identical
timestamps still pair up correctly. It reports precision/recall/F1
per event type (arrived / active / idle / left) and overall.

Usage
-----
    python benchmark/benchmark_attendance.py \
        --predictions outputs/attendance_log.csv \
        --ground-truth benchmark/ground_truth_attendance.csv \
        --tolerance-seconds 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


def parse_timestamp(ts: str) -> float:
    """Accepts either an epoch-seconds number or 'YYYY-MM-DD HH:MM:SS'
    (matching the format written by log_event() in the attendance pipeline)."""
    ts = ts.strip()
    try:
        return float(ts)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt).timestamp()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized timestamp format: {ts!r}")


def load_predictions(path: Path) -> List[Dict]:
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "time": parse_timestamp(r["Timestamp"]),
                "name": (r.get("Name") or "").strip(),
                "event": (r.get("Event") or "").strip(),
                "zone": (r.get("Zone") or "").strip(),
            })
    return rows


def load_ground_truth(path: Path) -> List[Dict]:
    """Expected columns: timestamp, name, event[, zone]
    event values should match the pipeline's own vocabulary:
    attendance_arrived / attendance_active / attendance_idle / attendance_left"""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "time": parse_timestamp(r["timestamp"]),
                "name": (r.get("name") or "").strip(),
                "event": (r.get("event") or "").strip(),
                "zone": (r.get("zone") or "").strip(),
            })
    return rows


def match_events(gt: List[Dict], pred: List[Dict], tolerance_seconds: float):
    """Match ground-truth events to predicted events of the same
    (name, event) pair, minimizing total time difference, subject to a
    max tolerance window. Uses optimal assignment (scipy) per (name, event)
    group so nearby events don't get mismatched."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def group_key(e):
        return (e["name"].lower(), e["event"])

    gt_groups = defaultdict(list)
    pred_groups = defaultdict(list)
    for i, e in enumerate(gt):
        gt_groups[group_key(e)].append(i)
    for j, e in enumerate(pred):
        pred_groups[group_key(e)].append(j)

    matched_gt, matched_pred = set(), set()
    matches: List[Tuple[int, int, float]] = []

    all_keys = set(gt_groups) | set(pred_groups)
    for key in all_keys:
        gt_idx = gt_groups.get(key, [])
        pred_idx = pred_groups.get(key, [])
        if not gt_idx or not pred_idx:
            continue

        cost = np.full((len(gt_idx), len(pred_idx)), fill_value=1e6)
        for a, gi in enumerate(gt_idx):
            for b, pj in enumerate(pred_idx):
                dt = abs(gt[gi]["time"] - pred[pj]["time"])
                if dt <= tolerance_seconds:
                    cost[a, b] = dt

        row_ind, col_ind = linear_sum_assignment(cost)
        for a, b in zip(row_ind, col_ind):
            if cost[a, b] <= tolerance_seconds:
                matches.append((gt_idx[a], pred_idx[b], cost[a, b]))
                matched_gt.add(gt_idx[a])
                matched_pred.add(pred_idx[b])

    unmatched_gt = [gt[i] for i in range(len(gt)) if i not in matched_gt]
    unmatched_pred = [pred[j] for j in range(len(pred)) if j not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def run_benchmark(predictions_path: Path, ground_truth_path: Path, tolerance_seconds: float) -> Dict:
    pred = load_predictions(predictions_path)
    gt = load_ground_truth(ground_truth_path)
    matches, unmatched_gt, unmatched_pred = match_events(gt, pred, tolerance_seconds)

    tp = len(matches)
    fn = len(unmatched_gt)
    fp = len(unmatched_pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Per-event-type breakdown
    per_event = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0})
    for gi, pj, _ in matches:
        per_event[gt[gi]["event"]]["tp"] += 1
    for e in unmatched_gt:
        per_event[e["event"]]["fn"] += 1
    for e in unmatched_pred:
        per_event[e["event"]]["fp"] += 1

    per_event_report = {}
    for ev, c in per_event.items():
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        per_event_report[ev] = {"precision": round(p, 4), "recall": round(r, 4), **c}

    return {
        "tolerance_seconds": tolerance_seconds,
        "ground_truth_events": len(gt),
        "predicted_events": len(pred),
        "matched": tp,
        "missed (in ground truth, not detected)": [
            {"time": e["time"], "name": e["name"], "event": e["event"]} for e in unmatched_gt
        ],
        "false_positives (detected, not in ground truth)": [
            {"time": e["time"], "name": e["name"], "event": e["event"]} for e in unmatched_pred
        ],
        "overall_precision": round(precision, 4),
        "overall_recall": round(recall, 4),
        "overall_f1": round(f1, 4),
        "per_event_type": per_event_report,
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark attendance pipeline output against ground truth.")
    ap.add_argument("--predictions", type=Path, required=True, help="Path to attendance_log.csv")
    ap.add_argument("--ground-truth", type=Path, required=True, help="Path to a ground-truth events CSV")
    ap.add_argument("--tolerance-seconds", type=float, default=5.0, help="Max time difference to count as a match")
    args = ap.parse_args()

    if not args.predictions.exists():
        print(f"Predictions file not found: {args.predictions}", file=sys.stderr)
        sys.exit(1)
    if not args.ground_truth.exists():
        print(f"Ground truth file not found: {args.ground_truth}", file=sys.stderr)
        sys.exit(1)

    report = run_benchmark(args.predictions, args.ground_truth, args.tolerance_seconds)

    print("\n=== ATTENDANCE ACCURACY BENCHMARK ===")
    print(f"Tolerance window     : ±{report['tolerance_seconds']}s")
    print(f"Ground truth events  : {report['ground_truth_events']}")
    print(f"Predicted events     : {report['predicted_events']}")
    print(f"Matched              : {report['matched']}")
    print(f"Overall precision    : {report['overall_precision']:.2%}")
    print(f"Overall recall       : {report['overall_recall']:.2%}")
    print(f"Overall F1           : {report['overall_f1']:.2%}")

    print("\nPer event type:")
    for ev, stats in report["per_event_type"].items():
        print(f"  {ev:<20} precision={stats['precision']:.2%}  recall={stats['recall']:.2%}  "
              f"(tp={stats['tp']} fp={stats['fp']} fn={stats['fn']})")

    if report["missed (in ground truth, not detected)"]:
        print("\nMissed events:")
        for e in report["missed (in ground truth, not detected)"]:
            print(f"  {e}")
    if report["false_positives (detected, not in ground truth)"]:
        print("\nFalse positive events:")
        for e in report["false_positives (detected, not in ground truth)"]:
            print(f"  {e}")


if __name__ == "__main__":
    main()
