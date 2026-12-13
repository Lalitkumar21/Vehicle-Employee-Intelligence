"""
Robust video capture for petrol-pump camera feeds.

Why this exists
----------------
Plain `cv2.VideoCapture(...)` is fine for a local .mp4 during development,
but it is not production-safe for a live RTSP camera:

  - RTSP connections drop (network blips, camera reboots, DHCP renewals) and
    `cap.read()` just starts returning `False` forever -- the original loops
    (`while cap.isOpened(): ... if not ret: break`) would silently exit and
    the whole monitoring pipeline would stop with no recovery.
  - `cap.read()` blocks until a frame arrives. If the network stalls, your
    detection loop stalls with it, and frames queue up -- so by the time you
    process a frame it may already be stale ("frame lag").

`RobustVideoStream` fixes both, and is a drop-in replacement:

    cap = RobustVideoStream(source).start()
    while True:
        ret, frame = cap.read()
        if not ret:
            break          # only true for local files at genuine EOF
        ...
    cap.release()

Behavior by source type
------------------------
- Local video file / already-downloaded clip: behaves like normal
  VideoCapture. Reaching the end of the file returns (False, None) and the
  loop above should stop -- there is nothing to "reconnect" to.
- Webcam index (int) or RTSP/RTMP/HTTP stream (str URL with "://"): a
  background thread continuously grabs frames so `.read()` never blocks the
  detection loop, and it auto-reconnects with exponential backoff (capped)
  on any failure -- the loop keeps running indefinitely instead of dying.

This class does not touch detection/tracking logic in any way, so it has no
effect on accuracy -- it only changes how frames are fetched.
"""

from __future__ import annotations

import threading
import time
import logging
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger("video_stream")


def _is_live_stream(source: Union[int, str]) -> bool:
    """Webcam indices and network URLs are 'live' (reconnect on drop).
    Local file paths are not (EOF is expected, not a failure)."""
    if isinstance(source, int):
        return True
    return isinstance(source, str) and "://" in source


class RobustVideoStream:
    def __init__(
        self,
        source: Union[int, str],
        max_reconnect_delay: float = 10.0,
        initial_reconnect_delay: float = 1.0,
        read_timeout: float = 10.0,
    ):
        self.source = source
        self.is_live = _is_live_stream(source)
        self.max_reconnect_delay = max_reconnect_delay
        self.initial_reconnect_delay = initial_reconnect_delay
        self.read_timeout = read_timeout

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._has_frame = False
        self._eof = False           # true only for local files that finished
        self._stopped = False
        self._thread: Optional[threading.Thread] = None
        self._last_frame_time = 0.0
        self.reconnect_count = 0

    # ------------------------------------------------------------------
    # PUBLIC API (mirrors cv2.VideoCapture just enough to be a drop-in)
    # ------------------------------------------------------------------

    def start(self) -> "RobustVideoStream":
        if self.is_live:
            # Do NOT open synchronously here: an unreachable RTSP host can
            # hang a plain TCP connect attempt for a long time, and callers
            # must not block on that. The background thread performs the
            # (bounded-timeout) open itself.
            self._thread = threading.Thread(target=self._update_loop, daemon=True)
            self._thread.start()
        else:
            self._open()
        return self

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_live:
            # Local file: behave exactly like cv2.VideoCapture.read().
            if self._cap is None:
                return False, None
            ret, frame = self._cap.read()
            if not ret:
                self._eof = True
            return ret, frame

        # Live stream: serve the most recent frame the background thread
        # has fetched, rather than blocking the caller.
        if self._stopped:
            return False, None

        waited = 0.0
        poll = 0.05
        while not self._has_frame and not self._stopped and waited < self.read_timeout:
            time.sleep(poll)
            waited += poll

        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def isOpened(self) -> bool:  # noqa: N802 (matches cv2 API naming)
        if self.is_live:
            return not self._stopped
        return self._cap is not None and self._cap.isOpened() and not self._eof

    def get(self, prop_id):
        with self._lock:
            if self._cap is not None:
                return self._cap.get(prop_id)
        return 0.0

    def release(self):
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    # ------------------------------------------------------------------
    # INTERNALS
    # ------------------------------------------------------------------

    def _open(self) -> bool:
        cap = cv2.VideoCapture()
        if self.is_live:
            try:
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.read_timeout * 1000))
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.read_timeout * 1000))
            except Exception:
                pass
        if isinstance(self.source, str):
            cap.open(self.source, cv2.CAP_FFMPEG)
        else:
            cap.open(self.source)
        # Keep the OS/driver buffer shallow so we don't process stale frames
        # once we reconnect after a stall.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        opened = cap.isOpened()
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap if opened else None
        if opened:
            logger.info("Video source opened: %s", self._redact(self.source))
        return opened

    def _update_loop(self):
        delay = self.initial_reconnect_delay
        while not self._stopped:
            with self._lock:
                cap = self._cap
            if cap is None or not cap.isOpened():
                self._reconnect_with_backoff()
                continue

            ret, frame = cap.read()
            now = time.time()

            if not ret or frame is None:
                logger.warning(
                    "Stream read failed (source=%s) - reconnecting", self._redact(self.source)
                )
                self._has_frame_hint_stale()
                self._reconnect_with_backoff()
                delay = self.initial_reconnect_delay  # reset after a successful reconnect attempt cycle
                continue

            with self._lock:
                self._latest_frame = frame
                self._has_frame = True
                self._last_frame_time = now

            # Small sleep avoids pegging a CPU core reading faster than the
            # camera can produce frames; negligible impact on real streams.
            time.sleep(0.001)

    def _has_frame_hint_stale(self):
        # Frame is stale/missing until a fresh one arrives post-reconnect.
        pass

    def _reconnect_with_backoff(self):
        delay = self.initial_reconnect_delay
        while not self._stopped:
            self.reconnect_count += 1
            logger.info(
                "Attempting reconnect #%d to %s in %.1fs",
                self.reconnect_count, self._redact(self.source), delay,
            )
            time.sleep(delay)
            if self._open():
                logger.info("Reconnected to %s", self._redact(self.source))
                return
            delay = min(delay * 2, self.max_reconnect_delay)

    @staticmethod
    def _redact(source) -> str:
        """Don't leak RTSP credentials (rtsp://user:pass@host) into logs."""
        if isinstance(source, str) and "@" in source and "://" in source:
            scheme, rest = source.split("://", 1)
            if "@" in rest:
                _, host_part = rest.split("@", 1)
                return f"{scheme}://***:***@{host_part}"
        return str(source)
