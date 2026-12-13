"""
Formal accuracy benchmark for the ANPR pipeline.

What it measures
-----------------
The ANPR system already writes one JSON file per run: best_plate_per_car.json
(the highest-confidence plate string picked per tracked vehicle). This script
compares that output against a small ground-truth file you create once by
watching the recorded video and writing down the plates that actually appear.

It reports:
  - Precision / Recall / F1 at the *vehicle* level (exact plate string match,
    via optimal bipartite matching so out-of-order detections still match
    correctly)
  - Character-level accuracy (1 - CER) using Levenshtein edit distance,
    which tells you "how close" wrong reads are, not just right/wrong
  - A breakdown of exact matches, near-misses (1-2 characters off, usually an
    OCR confusion like 0/O or 1/I), and misses/false positives

Since you're testing on pre-recorded petrol-pump videos, ground truth is a
simple JSON list of the plate numbers that actually appear in that video
(see ground_truth_template.json). No timestamps or bounding boxes needed --
one clean pass through the video with your own eyes is enough.

Usage
-----
    python benchmark/benchmark_anpr.py \
        --predictions outputs/best_plate_per_car.json \
        --ground-truth benchmark/ground_truth_anpr5.json

Nothing here touches the ANPR pipeline itself -- this only reads its output
after the fact, so running it has zero effect on detection accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple


# ==================================================
# STRING DISTANCE (pure python, no extra dependency)
# ==================================================

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def normalize_plate(plate: str) -> str:
    """Uppercase, strip whitespace/dashes so formatting differences (e.g.
    'DL 01 AB 1234' vs 'DL01AB1234') don't count as OCR errors."""
    return "".join(ch for ch in plate.upper() if ch.isalnum())


# ==================================================
# LOADING
# ==================================================

def load_predictions(path: Path) -> List[str]:
    """Load the ANPR pipeline's output. Supports both the
    best_plate_per_car.json list-of-dicts shape (with a 'plate' field)
    and a flat list-of-strings, so it works even if the export format
    changes slightly."""
    data = json.loads(path.read_text())
    plates = []
    if isinstance(data, dict) and "cars" in data:
        data = data["cars"]
    for item in data:
        if isinstance(item, str):
            plates.append(item)
        elif isinstance(item, dict):
            plate = item.get("plate") or item.get("plate_number") or item.get("best_plate")
            if plate:
                plates.append(plate)
    return [normalize_plate(p) for p in plates if p]


def load_ground_truth(path: Path) -> List[str]:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "plates" in data:
        data = data["plates"]
    return [normalize_plate(p) for p in data if p]


# ==================================================
# MATCHING
# ==================================================

def match_predictions(gt: List[str], pred: List[str], near_miss_threshold: int = 2):
    """Globally-optimal matching between ground truth and predictions,
    minimizing total edit distance (Hungarian algorithm via scipy). This
    avoids the classic greedy-matching bug where an earlier ground-truth
    plate "steals" the prediction that really belongs to a later one.
    Falls back to greedy nearest-neighbor if scipy isn't installed."""
    if not gt:
        return [], [], list(pred)
    if not pred:
        return [], list(gt), []

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = np.zeros((len(gt), len(pred)), dtype=float)
        for i, g in enumerate(gt):
            for j, p in enumerate(pred):
                cost[i, j] = levenshtein(g, p)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_gt_idx = set(row_ind.tolist())
        matched_pred_idx = set(col_ind.tolist())

        matches = [(gt[i], pred[j], int(cost[i, j])) for i, j in zip(row_ind, col_ind)]
        unmatched_gt = [g for i, g in enumerate(gt) if i not in matched_gt_idx]
        unmatched_pred = [p for j, p in enumerate(pred) if j not in matched_pred_idx]
        return matches, unmatched_gt, unmatched_pred

    except ImportError:
        # Greedy fallback -- only used if scipy is unavailable.
        remaining_pred = list(enumerate(pred))
        matches = []
        unmatched_gt = []
        for gt_plate in gt:
            if not remaining_pred:
                unmatched_gt.append(gt_plate)
                continue
            best_idx, best_plate, best_dist = None, None, None
            for idx, (_, p) in enumerate(remaining_pred):
                d = levenshtein(gt_plate, p)
                if best_dist is None or d < best_dist:
                    best_idx, best_plate, best_dist = idx, p, d
            matches.append((gt_plate, best_plate, best_dist))
            remaining_pred.pop(best_idx)
        unmatched_pred = [p for _, p in remaining_pred]
        return matches, unmatched_gt, unmatched_pred


# ==================================================
# REPORT
# ==================================================

def run_benchmark(predictions_path: Path, ground_truth_path: Path) -> Dict:
    pred = load_predictions(predictions_path)
    gt = load_ground_truth(ground_truth_path)

    matches, unmatched_gt, unmatched_pred = match_predictions(gt, pred)

    exact = [m for m in matches if m[2] == 0]
    near_miss = [m for m in matches if 0 < m[2] <= 2]
    far_miss = [m for m in matches if m[2] > 2]

    true_positives = len(exact)
    false_negatives = len(unmatched_gt) + len(far_miss)  # far misses effectively missed the plate
    false_positives = len(unmatched_pred) + len(far_miss)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Character-level accuracy across all matched pairs (near + exact),
    # which is informative even when exact-match recall is imperfect.
    total_chars = sum(len(g) for g, _, _ in matches) or 1
    total_edits = sum(d for _, _, d in matches)
    char_accuracy = max(0.0, 1 - total_edits / total_chars)

    report = {
        "ground_truth_count": len(gt),
        "prediction_count": len(pred),
        "exact_matches": len(exact),
        "near_misses_1_2_chars": len(near_miss),
        "far_misses": len(far_miss),
        "unmatched_ground_truth": unmatched_gt,
        "unmatched_predictions (false positives / phantom reads)": unmatched_pred,
        "near_miss_detail": [{"expected": g, "got": p, "edit_distance": d} for g, p, d in near_miss],
        "vehicle_level_precision": round(precision, 4),
        "vehicle_level_recall": round(recall, 4),
        "vehicle_level_f1": round(f1, 4),
        "character_level_accuracy": round(char_accuracy, 4),
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Benchmark ANPR pipeline output against ground truth.")
    ap.add_argument("--predictions", type=Path, required=True, help="Path to best_plate_per_car.json")
    ap.add_argument("--ground-truth", type=Path, required=True, help="Path to a ground-truth plates JSON file")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write the full report as JSON")
    args = ap.parse_args()

    if not args.predictions.exists():
        print(f"Predictions file not found: {args.predictions}", file=sys.stderr)
        sys.exit(1)
    if not args.ground_truth.exists():
        print(f"Ground truth file not found: {args.ground_truth}", file=sys.stderr)
        sys.exit(1)

    report = run_benchmark(args.predictions, args.ground_truth)

    print("\n=== ANPR ACCURACY BENCHMARK ===")
    print(f"Ground truth vehicles : {report['ground_truth_count']}")
    print(f"Predicted vehicles    : {report['prediction_count']}")
    print(f"Exact matches         : {report['exact_matches']}")
    print(f"Near-misses (1-2 chr) : {report['near_misses_1_2_chars']}")
    print(f"Far misses            : {report['far_misses']}")
    print(f"Precision             : {report['vehicle_level_precision']:.2%}")
    print(f"Recall                : {report['vehicle_level_recall']:.2%}")
    print(f"F1                    : {report['vehicle_level_f1']:.2%}")
    print(f"Character accuracy    : {report['character_level_accuracy']:.2%}")

    if report["unmatched_ground_truth"]:
        print(f"\nMissed plates (in video, not detected): {report['unmatched_ground_truth']}")
    if report["unmatched_predictions (false positives / phantom reads)"]:
        print(f"Phantom reads (detected, not in video): {report['unmatched_predictions (false positives / phantom reads)']}")
    if report["near_miss_detail"]:
        print("\nNear-misses (likely OCR confusions):")
        for nm in report["near_miss_detail"]:
            print(f"  expected={nm['expected']}  got={nm['got']}  edit_distance={nm['edit_distance']}")

    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2))
        print(f"\nFull report written to {args.json_out}")


if __name__ == "__main__":
    main()
