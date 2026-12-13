# =======================================
# Finalized ANPR system
# =======================================

import os
os.environ["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"

import cv2
import re
import json
import math
import sys
import itertools
import numpy as np
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import easyocr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from video_stream import RobustVideoStream
from state_writer import write_state

# =========================================================
# CONFIG  (now resolved centrally in config.py -- this is the direct fix
# for the "ANPR contains absolute Windows paths" gap: D:/rf/anpr.pt and
# D:\ml\petrol pump\Dataset\anpr5.mp4 are gone. Override via environment
# variables (PETROLPUMP_ANPR_MODEL, PETROLPUMP_ANPR_VIDEO, etc.) instead
# of editing this file.)
# =========================================================
PLATE_MODEL_PATH = config.ANPR_MODEL_PATH
VIDEO_SOURCE = config.ANPR_VIDEO_SOURCE   # file path, webcam index (int), or rtsp:// URL
OUTPUT_VIDEO_PATH = config.ANPR_OUTPUT_VIDEO_PATH
FINAL_JSON_PATH = config.ANPR_FINAL_JSON_PATH

PLATE_CONF_THRESHOLD = config.PLATE_CONF_THRESHOLD
MIN_OCR_CONF = config.MIN_OCR_CONF
FRAME_RESIZE_WIDTH = config.FRAME_RESIZE_WIDTH

SAVE_VIDEO = config.SAVE_VIDEO
SHOW_WINDOW = config.SHOW_WINDOW
REVIEW_CONFIDENCE_THRESHOLD = config.REVIEW_CONFIDENCE_THRESHOLD
ANPR_IMGSZ = config.ANPR_IMGSZ
ANPR_FRAME_STRIDE = config.ANPR_FRAME_STRIDE
ANPR_OCR_EVERY_N_FRAMES = config.ANPR_OCR_EVERY_N_FRAMES
ANPR_DEVICE = config.ANPR_DEVICE


TRACK_DISTANCE_THRESHOLD = config.TRACK_DISTANCE_THRESHOLD
MAX_TRACK_MISS = config.MAX_TRACK_MISS

# ---------------------------------------------------------
# Use a dedicated plate-OCR model instead of relying on a
# generic scene-text OCR (EasyOCR). This is the single
# biggest accuracy lever for plate recognition.
# pip install fast_plate_ocr
# For GPU: pip install fast_plate_ocr[inference_gpu]
# ---------------------------------------------------------
USE_FAST_PLATE_OCR = config.USE_FAST_PLATE_OCR
FAST_PLATE_OCR_MODEL = config.FAST_PLATE_OCR_MODEL  # global alnum model

# How often to publish live status for the dashboard/API (in frames --
# ANPR doesn't have a natural "1 real second" cadence during a fast
# batch run over a pre-recorded video, so this is frame-based instead).
STATE_PUBLISH_EVERY_N_FRAMES = 25

VALID_STATES = {
    "AP","AR","AS","BR","CG","CH","DD","DL","DN","GA","GJ","HP","HR","JH",
    "JK","KA","KL","LA","LD","MH","ML","MN","MP","MZ","NL","OD","PB","PY",
    "RJ","SK","TN","TR","TS","UK","UP","WB"
}

# =========================================================
# LOAD MODELS
# =========================================================
plate_model = YOLO(PLATE_MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=True)

fast_plate_reader = None
if USE_FAST_PLATE_OCR:
    try:
        try:
            from fast_plate_ocr import LicensePlateRecognizer as _FPOClass
        except ImportError:
            from fast_plate_ocr import ONNXPlateRecognizer as _FPOClass
        fast_plate_reader = _FPOClass(FAST_PLATE_OCR_MODEL)
    except Exception as e:
        print(f"[WARN] fast_plate_ocr unavailable, falling back to EasyOCR only: {e}")
        fast_plate_reader = None

tracks = {}
next_track_id = 1

# =========================================================
# TEXT / FORMAT HELPERS
# =========================================================
def normalize_plate_text(text):
    text = text.upper().replace(" ", "").replace("-", "")
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def is_valid_image(img, min_h=10, min_w=30):
    if img is None:
        return False
    if not hasattr(img, "shape"):
        return False
    if img.size == 0:
        return False
    if len(img.shape) < 2:
        return False
    h, w = img.shape[:2]
    return h >= min_h and w >= min_w


LETTER_TO_DIGIT = {
    'O': '0',
    'Q': '0',
    'D': '0',
    'I': '1',
    'L': '1',
    'Z': '2',
    'S': '5',
    'B': '8',
    'G': '6',
    'A': '4',
    'H': 'W'
}

DIGIT_TO_LETTER = {
    '0': 'O',
    '1': 'I',
    '2': 'Z',
    '4': 'A',
    '5': 'S',
    '6': 'G',
    '8': 'B'
}

MAX_COERCIONS = 2

VALID_STATES = {
    "AP","AR","AS","BR","CG","CH","DD","DL","DN","GA","GJ","HP","HR","JH",
    "JK","KA","KL","LA","LD","MH","ML","MN","MP","MZ","NL","OD","PB","PY",
    "RJ","SK","TN","TR","TS","UK","UP","WB"
}

STANDARD_RE = re.compile(r'^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$')
BH_RE = re.compile(r'^(\d{2})BH(\d{4})([A-Z]{1,2})$')


def _pad_rto(rto):
    return rto


def _normalize_std_match(m):
    state = m.group(1)
    rto = m.group(2)
    series = m.group(3)
    number = m.group(4)
    return {
        "state": state,
        "rto": rto,
        "series": series,
        "number": number,
        "normalized": state + rto + series + number
    }


def _force_type(ch, want_digit):
    if want_digit:
        if ch.isdigit():
            return ch, False
        mapped = LETTER_TO_DIGIT.get(ch)
        return (mapped, True) if mapped else (ch, False)
    else:
        if ch.isalpha():
            return ch, False
        mapped = DIGIT_TO_LETTER.get(ch)
        return (mapped, True) if mapped else (ch, False)


def _coerce_slots(text, slot_types):
    out = []
    edits = 0
    for ch, want_digit in zip(text, slot_types):
        c, changed = _force_type(ch, want_digit)
        if changed:
            edits += 1
        out.append(c)
    return "".join(out), edits


def _try_standard(text):
    best = None
    best_edits = MAX_COERCIONS + 1

    m = STANDARD_RE.match(text)
    if m and m.group(1) in VALID_STATES:
        return _normalize_std_match(m)

    # Try common Indian plate layouts:
    # 1) DL03CBD3885
    # 2) HR36AO8011
    # 3) DL3CBD3885
    for rto_len in (1, 2):
        for series_len in (2, 3, 1):
            total_len = 2 + rto_len + series_len + 4
            if len(text) != total_len:
                continue

            slot_types = [False, False] + [True] * rto_len + [False] * series_len + [True] * 4
            candidate, edits = _coerce_slots(text, slot_types)

            if edits > MAX_COERCIONS or edits >= best_edits:
                continue

            m = STANDARD_RE.match(candidate)
            if m and m.group(1) in VALID_STATES:
                best_edits = edits
                best = _normalize_std_match(m)

    return best


def _try_bh(text):
    if len(text) not in (9, 10):
        return None
    if text[2:4] != "BH":
        return None

    series_len = len(text) - 8
    year_part, e1 = _coerce_slots(text[0:2], [True, True])
    number_part, e2 = _coerce_slots(text[4:8], [True, True, True, True])
    series_part, e3 = _coerce_slots(text[8:], [False] * series_len)
    edits = e1 + e2 + e3

    if edits > MAX_COERCIONS:
        return None

    candidate = year_part + "BH" + number_part + series_part
    m = BH_RE.match(candidate)
    if m:
        return {
            "state": "BH",
            "rto": m.group(1),
            "series": m.group(3),
            "number": m.group(2),
            "normalized": candidate
        }
    return None


def _try_with_trim(text, parser_fn, expected_lengths):
    if len(text) - 1 not in expected_lengths:
        return None
    for trimmed in (text[1:], text[:-1]):
        result = parser_fn(trimmed)
        if result:
            return result
    return None


def parse_indian_plate(text, allow_trim=True):
    text = normalize_plate_text(text)
    if not text:
        return None

    m = STANDARD_RE.match(text)
    if m and m.group(1) in VALID_STATES:
        return _normalize_std_match(m)

    m = BH_RE.match(text)
    if m:
        return {
            "state": "BH",
            "rto": m.group(1),
            "series": m.group(3),
            "number": m.group(2),
            "normalized": text
        }

    result = _try_standard(text)
    if result:
        return result

    result = _try_bh(text)
    if result:
        return result

    if allow_trim:
        result = _try_with_trim(
            text,
            lambda t: parse_indian_plate(t, allow_trim=False),
            expected_lengths=(9, 10, 11)
        )
        if result:
            return result

    return None

# =========================================================
# IMAGE HELPERS
# =========================================================
def expand_box(x1, y1, x2, y2, frame_w, frame_h, pad_ratio=0.18):
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)
    nx1 = max(0, x1 - pad_x)
    ny1 = max(0, y1 - pad_y)
    nx2 = min(frame_w - 1, x2 + pad_x)
    ny2 = min(frame_h - 1, y2 + pad_y)
    return nx1, ny1, nx2, ny2


def resize_frame(frame, width):
    if width is None:
        return frame
    h, w = frame.shape[:2]
    if w == width:
        return frame
    scale = width / w
    new_h = int(h * scale)
    return cv2.resize(frame, (width, new_h))


def upscale_image(img, scale=2.0):
    h, w = img.shape[:2]
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def sharpen_image(img):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)


def enhance_low_light(gray):
    """Handles the exact failure mode in your screenshot: a plate lit
    unevenly by overhead forecourt lighting with a dark background."""
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    # gamma correction to lift shadow detail without blowing out highlights
    gamma = 1.4
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    gray = cv2.LUT(gray, table)
    return gray


def split_two_line_plate(gray):
    h, w = gray.shape[:2]
    if h < 20 or w < 20:
        return [gray]

    ar = w / float(h)
    if ar > 2.3:
        return [gray]

    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    row_energy = np.abs(sobel_y).sum(axis=1)
    if row_energy.max() <= 0:
        return [gray]

    row_energy = row_energy / row_energy.max()
    lo, hi = int(h * 0.30), int(h * 0.75)
    if hi <= lo:
        return [gray]

    split_row = lo + int(np.argmin(row_energy[lo:hi]))
    split_row = max(10, min(split_row, h - 10))

    top = gray[0:split_row, :]
    bottom = gray[split_row:h, :]

    if not is_valid_image(top) or not is_valid_image(bottom):
        return [gray]

    return [top, bottom]


def deskew_plate(gray):
    """Corrects small rotational skew from the plate being photographed at
    an angle (common with front-quarter camera views, like your example
    images). This is the one preprocessing step the pipeline was missing --
    everything else (CLAHE, gamma, bilateral filtering, Otsu, 4x upscale,
    sharpening) was already in place. Skew distorts character strokes
    (e.g. a slanted 'W' can lose its middle-stroke separation and look like
    'H'), so straightening the plate before OCR should reduce exactly that
    class of error. Conservative by design: only corrects small, plausible
    skew angles and falls back to the original image on anything else, so
    it can't make a straight plate worse.
    """
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(th)
        if coords is None or len(coords) < 20:
            return gray

        angle = cv2.minAreaRect(coords)[-1]
        # OpenCV's angle convention differs across versions/rect orientations;
        # normalize into a small range around 0.
        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90

        # Only correct a plausible small skew. A large "angle" here usually
        # means the thresholded blob wasn't actually the plate text (e.g.
        # noise, a shadow, a partial crop) -- rotating based on that would
        # hurt more than it helps, so leave the image untouched.
        if abs(angle) < 1.0 or abs(angle) > 15.0:
            return gray

        h, w = gray.shape[:2]
        center = (w // 2, h // 2)
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return gray


def _process_scale(plate_bgr, scale):
    """Runs the full preprocessing chain at a given upscale factor and
    returns every OCR-ready variant for that scale. Pulled out into its own
    function so the crop can be prepared once and reused by the bounded OCR
    fallback path."""
    img = plate_bgr.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not is_valid_image(img):
        return []

    img = upscale_image(img, scale)
    if not is_valid_image(img):
        return []

    img = sharpen_image(img)
    if not is_valid_image(img):
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not is_valid_image(gray):
        return []

    gray = deskew_plate(gray)
    gray = enhance_low_light(gray)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    if not is_valid_image(gray):
        return []

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(otsu)

    # Adaptive threshold reacts to *local* brightness instead of one global
    # cutoff, which helps when light falls unevenly across the plate
    # (shadow on one half, glare on the other) -- a very common real-world
    # failure mode that a single global Otsu threshold can't handle well.
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10
    )

    # Morphological closing bridges small gaps in character strokes caused
    # by dirt, a mounting screw, glare, or a slightly-too-aggressive
    # threshold -- exactly the kind of damage that turns a clean letter
    # into a different-looking one (e.g. a broken middle stroke making a
    # 'W' read like an 'H'). A closed variant is added alongside the
    # originals rather than replacing them, so it only helps when it helps.
    close_kernel = np.ones((2, 2), np.uint8)
    otsu_closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, close_kernel)
    inv_closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, close_kernel)

    pieces = split_two_line_plate(gray)

    variants = []
    variants.append((f"full_gray_s{scale:g}", gray))
    variants.append((f"full_otsu_s{scale:g}", otsu))
    variants.append((f"full_inv_s{scale:g}", inv))
    variants.append((f"full_adaptive_s{scale:g}", adaptive))
    variants.append((f"full_otsu_closed_s{scale:g}", otsu_closed))
    variants.append((f"full_inv_closed_s{scale:g}", inv_closed))

    if len(pieces) == 2 and is_valid_image(pieces[0]) and is_valid_image(pieces[1]):
        variants.append(("lines_split", pieces))

    return variants


def build_variants(plate_bgr):
    if not is_valid_image(plate_bgr):
        return []

    return _process_scale(plate_bgr, 4.0)

def safe_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    return crop

# =========================================================
# OCR
# =========================================================
def _easyocr_read(gray_img):
    if reader is None:
        return []
    if not is_valid_image(gray_img):
        return []
    try:
        return reader.readtext(
            gray_img,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            contrast_ths=0.01,
            adjust_contrast=0.9,
            text_threshold=0.25,
            low_text=0.15,
            link_threshold=0.2,
            decoder="greedy"
        )
    except Exception:
        return []


def _easyocr_recognize(gray_img):
    if reader is None:
        return []
    if not is_valid_image(gray_img):
        return []
    try:
        return reader.recognize(
            gray_img,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            contrast_ths=0.01,
            adjust_contrast=0.9,
            decoder="greedy",
        )
    except Exception:
        return []


def get_box_metrics(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return {
        "cx": (min(xs) + max(xs)) / 2.0,
        "cy": (min(ys) + max(ys)) / 2.0,
        "h": max(ys) - min(ys)
    }


def merge_ocr_results_to_plate(results):
    entries = []
    for bbox, text, score in results:
        text = normalize_plate_text(text)
        if len(text) < 1 or float(score) < MIN_OCR_CONF:
            continue
        m = get_box_metrics(bbox)
        entries.append({"text": text, "score": float(score), **m})

    if not entries:
        return "", 0.0, []

    entries.sort(key=lambda e: e["cy"])
    avg_h = np.mean([e["h"] for e in entries])
    gap = max(12, avg_h * 0.8)

    lines = []
    for e in entries:
        placed = False
        for line in lines:
            if abs(e["cy"] - np.mean([x["cy"] for x in line])) <= gap:
                line.append(e)
                placed = True
                break
        if not placed:
            lines.append([e])

    for line in lines:
        line.sort(key=lambda e: e["cx"])
    lines.sort(key=lambda line: np.mean([x["cy"] for x in line]))

    ordered_lines, scores = [], []
    for line in lines:
        joined = "".join(x["text"] for x in line)
        if joined:
            ordered_lines.append(joined)
            scores.extend(x["score"] for x in line)

    final_text = normalize_plate_text("".join(ordered_lines))
    avg_score = sum(scores) / len(scores) if scores else 0.0
    return final_text, avg_score, ordered_lines


def score_candidate_text(text, score, ordered_lines):
    if not text:
        return -1
    bonus = 0.0
    if parse_indian_plate(text):
        bonus += 6.0
    if len(ordered_lines) == 2:
        bonus += 1.2
    if 7 <= len(text) <= 13:
        bonus += 1.0
    if any(c.isalpha() for c in text):
        bonus += 0.5
    if any(c.isdigit() for c in text):
        bonus += 0.5
    return score + bonus


def read_with_fast_plate_ocr(bgr_or_gray_variants):
    """Runs the dedicated plate-OCR CRNN model. It returns a single
    best string + confidence per image (no per-char boxes), so we
    wrap it into the same (text, score, ordered_lines) shape."""
    if fast_plate_reader is None:
        return []

    out = []
    for img in bgr_or_gray_variants:
        try:
            res = fast_plate_reader.run(img)
        except Exception:
            continue
        if not res:
            continue
        # API returns list[str] or list[(str, conf)] depending on version
        item = res[0]
        if isinstance(item, dict):
            text = item.get("text", "")
            conf = float(item.get("confidence", 0.8))
        elif isinstance(item, (list, tuple)):
            text = item[0] if len(item) > 0 else ""
            conf = float(item[1]) if len(item) > 1 else 0.8
        else:
            text, conf = str(item), 0.8
        text = normalize_plate_text(text)
        if text:
            out.append((text, conf, [text]))
    return out


def read_plate_candidates(plate_crop_bgr, top_k=3):
    if not is_valid_image(plate_crop_bgr):
        return []

    variants = build_variants(plate_crop_bgr)
    if not variants:
        return []

    candidates = []  # (text, score, ordered_lines)
    whole_crop_variants = [(name, data) for name, data in variants if name != "lines_split"]
    primary_variants = whole_crop_variants[:2]

    # Most plates are resolved by the dedicated recognizer using just one
    # or two variants; avoid running the slower general OCR ensemble then.
    candidates.extend(read_with_fast_plate_ocr([data for _, data in primary_variants]))
    valid_fast_candidates = [c for c in candidates if parse_indian_plate(c[0])]
    if valid_fast_candidates:
        return valid_fast_candidates[:top_k]

    # A plate crop is already localized, so recognize the whole image directly
    # before paying for EasyOCR's additional text-detection pass.
    direct_results = _easyocr_recognize(primary_variants[0][1])
    direct_text, direct_score, direct_lines = merge_ocr_results_to_plate(direct_results)
    if direct_text:
        candidates.append((direct_text, direct_score, direct_lines))
        if parse_indian_plate(direct_text):
            return candidates[:top_k]

    split_variant = next((data for name, data in variants if name == "lines_split"), None)
    if split_variant is not None:
        top, bottom = split_variant
        top_results = _easyocr_recognize(top)
        bottom_results = _easyocr_recognize(bottom)
        top_text = normalize_plate_text("".join(result[1] for result in top_results))
        bottom_text = normalize_plate_text("".join(result[1] for result in bottom_results))
        split_text = normalize_plate_text(top_text + bottom_text)
        split_score = np.mean(
            [float(result[2]) for result in top_results + bottom_results]
        ) if top_results or bottom_results else 0.0
        if split_text and parse_indian_plate(split_text):
            return [(split_text, float(split_score), [top_text, bottom_text])][:top_k]
        if split_text:
            candidates.append((split_text, float(split_score), [top_text, bottom_text]))

    # Keep EasyOCR as a fallback, but stop as soon as a valid plate is found.
    for _, data in primary_variants:
        results = _easyocr_read(data)
        text, score, ordered_lines = merge_ocr_results_to_plate(results)
        if text:
            candidates.append((text, score, ordered_lines))
            if parse_indian_plate(text):
                return candidates[:top_k]

    # Two-line plates are uncommon; use split crops only when whole-crop OCR
    # did not produce a structurally valid plate.
    if split_variant is not None and not any(parse_indian_plate(c[0]) for c in candidates):
        top, bottom = split_variant
        top_res = _easyocr_read(top)
        bot_res = _easyocr_read(bottom)
        top_text, top_score, _ = merge_ocr_results_to_plate(top_res)
        bot_text, bot_score, _ = merge_ocr_results_to_plate(bot_res)
        if top_text or bot_text:
            combined = normalize_plate_text(top_text + bot_text)
            avg_score = np.mean([s for s in (top_score, bot_score) if s]) if (top_text or bot_text) else 0.0
            candidates.append((combined, avg_score, [top_text, bot_text]))

    if not candidates:
        return []

    ranked = sorted(
        candidates,
        key=lambda c: score_candidate_text(c[0], c[1], c[2]),
        reverse=True,
    )

    # De-duplicate by text, keeping the highest-ranked occurrence of each
    # distinct string (multiple variants often agree on the same text --
    # no value in counting that as several different candidates).
    seen = set()
    deduped = []
    for text, score, ordered_lines in ranked:
        norm = normalize_plate_text(text)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append((norm, score, ordered_lines))

    return deduped[:top_k]


def read_plate_text(plate_crop_bgr):
    """Back-compat single-best wrapper around read_plate_candidates()."""
    candidates = read_plate_candidates(plate_crop_bgr, top_k=1)
    if not candidates:
        return "", 0.0, []
    return candidates[0]


# =========================================================
# TRACKING (unchanged logic)
# =========================================================
def center_of_box(x1, y1, x2, y2):
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def match_track(cx, cy):
    best_id, best_dist = None, 1e18
    for tid, tr in tracks.items():
        if tr["miss_count"] > MAX_TRACK_MISS:
            continue
        d = euclidean((cx, cy), tr["center"])
        if d < TRACK_DISTANCE_THRESHOLD and d < best_dist:
            best_dist, best_id = d, tid
    return best_id


MAX_RAW_READS_PER_TRACK = 500


def create_track(cx, cy, frame_no):
    global next_track_id
    tid = next_track_id
    next_track_id += 1
    tracks[tid] = {
        "track_id": tid, "center": (cx, cy),
        "first_frame": frame_no, "last_frame": frame_no, "miss_count": 0,
        "last_ocr_frame": None,
        "candidates": defaultdict(lambda: {"count": 0, "best_ocr_confidence": 0.0,
                                            "best_frame": None, "best_lines": []}),
        # Every non-empty OCR read for this track, whether or not it
        # parsed as a valid plate on its own. Used for cross-frame
        # consensus voting, since a single frame's OCR is unreliable
        # but noise tends to differ frame-to-frame while the real
        # characters stay consistent.
        "raw_reads": []
    }
    return tid


def update_track(track_id, cx, cy, frame_no, candidates):
    """candidates: ranked list of (text, score, ordered_lines) for this
    frame, best first -- see read_plate_candidates(). Storing more than
    just the single winner matters when the OCR model is *systematically*
    wrong (confidently picks the same incorrect character every frame):
    in that situation the correct reading, if the model ever produces it
    at all, usually shows up as a consistent runner-up rather than ever
    winning outright. Keeping runner-ups (at reduced weight) gives the
    consensus/voting step in _consensus_from_raw_reads() a chance to
    surface it instead of that information being discarded per-frame."""
    tr = tracks[track_id]
    tr["center"] = (cx, cy)
    tr["last_frame"] = frame_no
    tr["miss_count"] = 0

    if not candidates:
        return

    plate_text, ocr_conf, ordered_lines = candidates[0]

    if len(tr["raw_reads"]) < MAX_RAW_READS_PER_TRACK:
        for rank, (text, score, _lines) in enumerate(candidates):
            if not text:
                continue
            # Always keep the model's actual top choice. Only keep a
            # runner-up if it was itself a reasonably confident read --
            # otherwise we'd just be injecting noise. Critically, we do
            # NOT deflate its stored score: _consensus_from_raw_reads()
            # ranks candidate groups by (count, then avg score) -- if a
            # runner-up's score were artificially lowered, it could never
            # win a close count and would always lose the score tiebreak,
            # making it pointless to keep in the first place.
            if rank > 0 and score < 0.30:
                continue
            tr["raw_reads"].append({
                "text": text,
                "score": float(score),
                "frame": frame_no,
                "rank": rank,
            })

    parsed = parse_indian_plate(plate_text)
    if parsed is None:
        return
    key = parsed["normalized"]
    tr["candidates"][key]["count"] += 1
    if ocr_conf > tr["candidates"][key]["best_ocr_confidence"]:
        tr["candidates"][key]["best_ocr_confidence"] = float(ocr_conf)
        tr["candidates"][key]["best_frame"] = frame_no
        tr["candidates"][key]["best_lines"] = ordered_lines


def age_tracks(active_ids):
    for tid, tr in tracks.items():
        if tid not in active_ids:
            tr["miss_count"] += 1


# Minimum repeat count before we trust a single frame's already-parsed
# candidate on its own. Below this, fall back to consensus voting
# across ALL raw reads (parsed or not) for the track.
MIN_TRUSTED_COUNT = 2


def _plate_signature(parsed):
    """
    Returns the structural signature used for grouping similar reads.
    Format: state-rto-series-number
    """
    if not parsed:
        return None
    return (parsed["state"], parsed["rto"], parsed["series"], parsed["number"])


def _consensus_from_raw_reads(raw_reads):
    """
    Format-aware consensus:
    1) Parse each raw read if possible.
    2) Group reads by normalized plate and by structural signature.
    3) Prefer the candidate with the highest support.
    4) If no exact parsed consensus exists, fall back to slot-wise
       voting using the most common parsed layout length.
    """
    if not raw_reads:
        return None

    parsed_groups = defaultdict(list)
    signature_groups = defaultdict(list)

    for r in raw_reads:
        text = normalize_plate_text(r.get("text", ""))
        if not text:
            continue

        parsed = parse_indian_plate(text)
        if parsed:
            norm = parsed["normalized"]
            parsed_groups[norm].append(r)
            signature_groups[_plate_signature(parsed)].append(r)

    # 1) Strongest exact normalized vote
    if parsed_groups:
        best_norm = max(
            parsed_groups.items(),
            key=lambda kv: (len(kv[1]), np.mean([x["score"] for x in kv[1]]))
        )[0]
        group = parsed_groups[best_norm]
        return {
            "normalized": best_norm,
            "support_count": len(group),
            "avg_score": float(np.mean([x["score"] for x in group])),
        }

    # 2) If no exact parse, try signature clustering by a more flexible vote
    if signature_groups:
        best_sig = max(
            signature_groups.items(),
            key=lambda kv: (len(kv[1]), np.mean([x["score"] for x in kv[1]]))
        )[0]
        group = signature_groups[best_sig]
        if best_sig is not None:
            state, rto, series, number = best_sig
            normalized = state + str(rto).zfill(2) + series + number
            return {
                "normalized": normalized,
                "support_count": len(group),
                "avg_score": float(np.mean([x["score"] for x in group])),
            }

    # 3) Raw slot-wise fallback, but only for reads of same length
    length_counts = defaultdict(int)
    for r in raw_reads:
        txt = normalize_plate_text(r.get("text", ""))
        if txt:
            length_counts[len(txt)] += 1

    if not length_counts:
        return None

    target_len = max(length_counts.items(), key=lambda x: x[1])[0]
    same_len_reads = [r for r in raw_reads if len(normalize_plate_text(r.get("text", ""))) == target_len]
    if len(same_len_reads) < 2:
        return None

    votes = []
    for r in same_len_reads:
        votes.append((normalize_plate_text(r["text"]), float(r["score"])))

    consensus_chars = []
    for pos in range(target_len):
        tally = defaultdict(float)
        for txt, sc in votes:
            if pos < len(txt):
                tally[txt[pos]] += 0.5 + 1.5 * sc
        if not tally:
            return None
        best_char = max(tally.items(), key=lambda x: x[1])[0]
        consensus_chars.append(best_char)

    consensus_text = "".join(consensus_chars)
    parsed = parse_indian_plate(consensus_text)
    if not parsed:
        return None

    return {
        "normalized": parsed["normalized"],
        "support_count": len(same_len_reads),
        "avg_score": float(np.mean([r["score"] for r in same_len_reads])),
    }





def _edit_distance(a, b):
    if abs(len(a) - len(b)) > 2:
        return 99
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def _frame_gap(a, b):
    """0 if the two tracks' frame ranges overlap; otherwise the number
    of frames between them."""
    lo1, hi1 = a["first_frame"], a["last_frame"]
    lo2, hi2 = b["first_frame"], b["last_frame"]
    if hi1 < lo2:
        return lo2 - hi1
    if hi2 < lo1:
        return lo1 - hi2
    return 0


# Two tracker-level failure modes both show up as duplicate/split
# entries for one physical car:
#  - a jittery detection box briefly exceeds TRACK_DISTANCE_THRESHOLD,
#    spawning a second track ID that overlaps in time with the first
#    (e.g. DL02FO0053 as both track 16 and track 20)
#  - the car is briefly occluded/out of frame for longer than
#    MAX_TRACK_MISS, so it's re-acquired as a brand new track ID after
#    a gap (e.g. DL08CAH3756 -> DL08CAW3756 across a 48-frame gap)
# Both are recoverable after the fact by noticing the plate text is
# identical or near-identical AND the frame ranges are close in time.
MERGE_MAX_EDIT_DISTANCE = 2
MERGE_MAX_FRAME_GAP = 150


def merge_fragmented_tracks(final_plates, tracks_by_id):
    plates_sorted = sorted(final_plates, key=lambda x: x["first_frame"])
    used = set()
    merged = []

    for i, p in enumerate(plates_sorted):
        if p["track_id"] in used:
            continue
        group = [p]
        used.add(p["track_id"])
        for q in plates_sorted[i + 1:]:
            if q["track_id"] in used:
                continue
            if (p.get("plate_number") and q.get("plate_number") and _edit_distance(p["plate_number"], q["plate_number"]) <= MERGE_MAX_EDIT_DISTANCE and
                _frame_gap(p, q) <= MERGE_MAX_FRAME_GAP):
                group.append(q)
                used.add(q["track_id"])

        if len(group) == 1:
            merged.append(p)
            continue

        # Re-vote using every raw OCR read from every track in the
        # group, so the merged evidence -- not just whichever track
        # happened to have more frames -- decides the final text.
        combined_raw = []
        for g in group:
            combined_raw.extend(tracks_by_id[g["track_id"]]["raw_reads"])
        consensus = _consensus_from_raw_reads(combined_raw)

        best = max(group, key=lambda x: x["reads_count"])
        merged_entry = dict(best)
        merged_entry["track_id"] = [g["track_id"] for g in group]
        merged_entry["reads_count"] = sum(g["reads_count"] for g in group)
        merged_entry["first_frame"] = min(g["first_frame"] for g in group)
        merged_entry["last_frame"] = max(g["last_frame"] for g in group)
        merged_entry["method"] = "merged_fragmented_tracks"
        if consensus:
            merged_entry["plate_number"] = consensus["normalized"]
            merged_entry["ocr_confidence"] = round(consensus["avg_score"], 4)
        merged.append(merged_entry)

    return merged

def choose_best_plate_for_track(tr):
    """
    Format-aware selection:
    1) Prefer candidates that parse cleanly.
    2) Prefer the most repeated normalized plate.
    3) Prefer the strongest OCR confidence.
    4) Fall back to consensus if candidates are weak.
    """
    candidates = tr.get("candidates", {})
    raw_reads = tr.get("raw_reads", [])

    top1_result = None
    if candidates:
        scored = []
        for key, info in candidates.items():
            parsed = parse_indian_plate(key)
            if not parsed:
                continue

            count = int(info.get("count", 0))
            conf = float(info.get("best_ocr_confidence", 0.0))
            frame = info.get("best_frame")
            frame_val = int(frame) if frame is not None else -1

            # Strongly prefer valid Indian plate structure
            structural_bonus = 10.0

            # Extra tiny preference if normalized plate matches exact parse output
            normalized = parsed["normalized"]
            exact_bonus = 2.0 if key == normalized else 0.0

            rank = (count * 5.0) + (conf * 3.0) + structural_bonus + exact_bonus - (0.001 * frame_val)
            scored.append((rank, key, parsed, info, count))

        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            _, best_key, best_parsed, info, count = scored[0]
            top1_result = {
                "track_id": tr["track_id"],
                "plate_number": best_parsed["normalized"],
                "reads_count": count,
                "ocr_confidence": round(float(info.get("best_ocr_confidence", 0.0)), 4),
                "first_frame": tr["first_frame"],
                "last_frame": tr["last_frame"],
                "method": "candidate_vote",
                "best_frame": info.get("best_frame"),
                "best_lines": info.get("best_lines", []),
                "_support_count": count,
            }

    # The consensus pass sees every stored read, including qualifying
    # runner-up (non-top-1) candidates -- see update_track(). That matters
    # when the OCR model confidently picks a wrong character on every
    # single frame's *top* choice, but a correct alternative is present and
    # nearly as common as a runner-up: top1_result alone would never see
    # that alternative at all, since it only ever counts rank-0 votes.
    consensus = _consensus_from_raw_reads(raw_reads)
    consensus_result = None
    if consensus is not None:
        consensus_result = {
            "track_id": tr["track_id"],
            "plate_number": consensus["normalized"],
            "reads_count": int(consensus["support_count"]),
            "ocr_confidence": round(float(consensus["avg_score"]), 4),
            "first_frame": tr["first_frame"],
            "last_frame": tr["last_frame"],
            "method": "raw_consensus",
            "best_frame": None,
            "best_lines": [],
            "_support_count": int(consensus["support_count"]),
        }

    # Pick whichever has stronger support. Ties go to top1_result (it's
    # cheaper to compute and already the existing, proven default), so this
    # only overrides the old behavior when the consensus pass found
    # genuinely more corroborating evidence for a different reading.
    candidates_final = [r for r in (top1_result, consensus_result) if r is not None]
    if candidates_final:
        best = max(candidates_final, key=lambda r: r["_support_count"])
        best.pop("_support_count", None)
        return best

    return None

def export_final_json():
    final_plates = []
    for tid, tr in tracks.items():
        best = choose_best_plate_for_track(tr)
        if best is not None:
            final_plates.append(best)
    final_plates = merge_fragmented_tracks(final_plates, tracks)

    for p in final_plates:
        # Empirically, systematically-wrong reads (the model confidently
        # picking the same incorrect character every frame) show up with
        # noticeably lower confidence than correct ones -- this doesn't
        # catch every error, but it turns "silently wrong" into "flagged
        # for a human to glance at", which is the realistic ceiling for
        # cases where the OCR model itself is confidently mistaken.
        p["needs_review"] = p.get("ocr_confidence", 0.0) < REVIEW_CONFIDENCE_THRESHOLD

    final_plates.sort(key=lambda x: x["first_frame"])
    flagged = sum(1 for p in final_plates if p["needs_review"])
    output = {
        "total_cars_with_best_plate": len(final_plates),
        "flagged_for_review": flagged,
        "review_confidence_threshold": REVIEW_CONFIDENCE_THRESHOLD,
        "plates": final_plates,
    }
    with open(FINAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)


def draw_label(img, text, x1, y1, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.7, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    y1 = max(y1, th + 12)
    cv2.rectangle(img, (x1, y1 - th - 12), (x1 + tw + 10, y1), color, -1)
    cv2.putText(img, text, (x1 + 5, y1 - 5), font, scale, (0, 0, 0), thickness)


# =========================================================
# MAIN
# =========================================================
def process_video():
    global SHOW_WINDOW
    cap = RobustVideoStream(VIDEO_SOURCE).start()
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {VIDEO_SOURCE}")

    # Read the first frame to derive real dimensions, instead of trusting
    # cap.get(CAP_PROP_FRAME_WIDTH/HEIGHT) before any frame has arrived --
    # many RTSP cameras (and a stream that's still connecting) report 0 for
    # these properties until a frame has actually been decoded.
    first_frame = None
    for _ in range(50):  # brief bounded retry instead of crashing instantly
        ret, first_frame = cap.read()
        if ret:
            break
    if first_frame is None:
        raise ValueError(f"Cannot read any frame from video source: {VIDEO_SOURCE}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dummy = resize_frame(first_frame, FRAME_RESIZE_WIDTH)
    out_h, out_w = dummy.shape[:2]

    writer = None
    if SAVE_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (out_w, out_h))

    frame_no = 0
    pending_frame = first_frame
    while True:
        if pending_frame is not None:
            frame, pending_frame = pending_frame, None
        else:
            ret, frame = cap.read()
            if not ret:
                break
        frame_no += 1
        if (frame_no - 1) % ANPR_FRAME_STRIDE:
            if SAVE_VIDEO and writer is not None:
                writer.write(resize_frame(frame, FRAME_RESIZE_WIDTH))
            continue
        frame = resize_frame(frame, FRAME_RESIZE_WIDTH)
        display_frame = frame.copy()

        results = plate_model.predict(
            frame,
            imgsz=ANPR_IMGSZ,
            conf=PLATE_CONF_THRESHOLD,
            device=ANPR_DEVICE,
            verbose=False,
        )[0]
        active_ids = set()

        for box in results.boxes:
            det_conf = float(box.conf[0])
            if det_conf < PLATE_CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, frame.shape[1], frame.shape[0], pad_ratio=0.18)

            plate_crop = safe_crop(frame, x1, y1, x2, y2)
            if plate_crop is None or not is_valid_image(plate_crop):
                continue
            
            ph, pw = plate_crop.shape[:2]
            if ph < 12 or pw < 40:
                continue

            cx, cy = center_of_box(x1, y1, x2, y2)
            track_id = match_track(cx, cy)
            if track_id is None:
                track_id = create_track(cx, cy, frame_no)
            active_ids.add(track_id)


            track = tracks[track_id]
            last_ocr_frame = track["last_ocr_frame"]
            has_confirmed_plate = any(
                candidate["count"] >= 2
                for candidate in track["candidates"].values()
            )
            if not has_confirmed_plate and (
                last_ocr_frame is None
                or frame_no - last_ocr_frame >= ANPR_OCR_EVERY_N_FRAMES
            ):
                plate_candidates = read_plate_candidates(plate_crop, top_k=3)
                track["last_ocr_frame"] = frame_no
            else:
                plate_candidates = []
            update_track(track_id, cx, cy, frame_no, plate_candidates)

            plate_text = plate_candidates[0][0] if plate_candidates else ""
            if not plate_text and track["candidates"]:
                plate_text = max(
                    track["candidates"].items(),
                    key=lambda item: (
                        item[1]["count"],
                        item[1]["best_ocr_confidence"],
                    ),
                )[0]
            parsed = parse_indian_plate(plate_text)
            if parsed:
                label = f"T{track_id}: {plate_text}"
                color = (0, 255, 0)
            else:
                label = f"T{track_id}: reading..."
                color = (0, 165, 255)

            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            draw_label(display_frame, label, x1, y1, color)

        age_tracks(active_ids)

        if frame_no % STATE_PUBLISH_EVERY_N_FRAMES == 0:
            try:
                live_tracks = []
                for tid in active_ids:
                    tr = tracks.get(tid)
                    if not tr:
                        continue
                    best = choose_best_plate_for_track(tr)
                    live_tracks.append({
                        "track_id": tid,
                        "best_guess_plate": best["plate_number"] if best else None,
                        "reads_count": len(tr.get("raw_reads", [])),
                    })
                write_state("anpr", {
                    "frame_no": frame_no,
                    "active_tracks": live_tracks,
                    "total_tracks_seen": len(tracks),
                    "last_updated": frame_no,
                })
            except Exception:
                pass  # dashboard I/O must never crash the detection loop

        if SHOW_WINDOW:
            try:
                cv2.imshow("ANPR", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except cv2.error:
                SHOW_WINDOW = False

        if SAVE_VIDEO and writer is not None:
            writer.write(display_frame)

    cap.release()
    if writer is not None:
        writer.release()
    if SHOW_WINDOW:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    export_final_json()
    print(f"Saved output video to: {OUTPUT_VIDEO_PATH}")
    print(f"Saved final JSON to: {FINAL_JSON_PATH}")


if __name__ == "__main__":
    process_video()