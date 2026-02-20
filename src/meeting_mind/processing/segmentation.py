"""Temporal segmentation of long-form video content.

Strategy:
  1. Sample frames at regular intervals and detect slide changes via
     mean-absolute-pixel-difference between consecutive samples.
  2. Merge raw boundary timestamps so that each segment falls within
     [min_duration, max_duration].
  3. Return a list of empty Segment objects ready to be enriched by
     downstream ASR / visual processing steps.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from meeting_mind.models import Segment, TimeRange


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _frame_diff(prev: np.ndarray, curr: np.ndarray) -> float:
    """Mean absolute pixel difference between two BGR frames (grayscale)."""
    p = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(float)
    c = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY).astype(float)
    return float(np.mean(np.abs(p - c)))


def get_video_duration(video_path: Path) -> float:
    """Return total duration of *video_path* in seconds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return n_frames / fps


# ---------------------------------------------------------------------------
# Boundary detection
# ---------------------------------------------------------------------------


def detect_slide_change_boundaries(
    video_path: Path,
    threshold: float = 30.0,
    sample_interval: float = 1.0,
) -> list[float]:
    """Return timestamps (seconds) where a slide change is detected.

    Args:
        video_path: Path to the video file.
        threshold: Mean pixel-difference threshold to flag a change.
        sample_interval: Frame sampling rate in seconds.

    Returns:
        Sorted list of boundary timestamps in seconds.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(fps * sample_interval))

    boundaries: list[float] = []
    prev_frame: np.ndarray | None = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            if prev_frame is not None:
                diff = _frame_diff(prev_frame, frame)
                if diff > threshold:
                    ts = frame_idx / fps
                    boundaries.append(ts)
                    logger.debug(f"Slide change detected at {ts:.1f}s  (diff={diff:.1f})")
            prev_frame = frame.copy()
        frame_idx += 1

    cap.release()
    return sorted(boundaries)


# ---------------------------------------------------------------------------
# Boundary → TimeRange conversion
# ---------------------------------------------------------------------------


def merge_boundaries(
    boundaries: list[float],
    total_duration: float,
    min_duration: float = 30.0,
    max_duration: float = 300.0,
) -> list[TimeRange]:
    """Convert raw boundary timestamps into non-overlapping TimeRanges.

    - Boundaries that would produce segments shorter than *min_duration* are
      dropped (merged into the previous segment).
    - Segments longer than *max_duration* are split at their midpoint.

    Returns:
        List of TimeRange objects covering [0, total_duration].
    """
    all_points = sorted({0.0} | set(boundaries) | {total_duration})

    # Drop boundaries that create too-short segments
    filtered: list[float] = [all_points[0]]
    for t in all_points[1:]:
        if t - filtered[-1] >= min_duration:
            filtered.append(t)
    if filtered[-1] != total_duration:
        filtered.append(total_duration)

    ranges: list[TimeRange] = []
    for start, end in zip(filtered, filtered[1:]):
        if end - start > max_duration:
            mid = (start + end) / 2.0
            ranges.append(TimeRange(start=start, end=mid))
            ranges.append(TimeRange(start=mid, end=end))
        else:
            ranges.append(TimeRange(start=start, end=end))
    return ranges


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def segment_video(
    video_path: Path,
    slide_change_threshold: float = 30.0,
    min_duration: float = 30.0,
    max_duration: float = 300.0,
) -> list[Segment]:
    """Segment *video_path* into semantically coherent Segment objects.

    The returned segments have their time_range populated but all other
    fields (transcript, keyframes, …) are empty — they are filled in by
    subsequent pipeline stages.

    Args:
        video_path: Path to the source video file.
        slide_change_threshold: Pixel-diff threshold for slide detection.
        min_duration: Minimum segment length in seconds.
        max_duration: Maximum segment length in seconds.

    Returns:
        List of Segment objects ordered chronologically.
    """
    logger.info(f"Segmenting video: {video_path.name}")
    total_duration = get_video_duration(video_path)
    logger.info(f"  Total duration: {total_duration:.1f}s")

    boundaries = detect_slide_change_boundaries(
        video_path, threshold=slide_change_threshold
    )
    logger.info(f"  Detected {len(boundaries)} slide-change boundaries")

    time_ranges = merge_boundaries(
        boundaries, total_duration, min_duration=min_duration, max_duration=max_duration
    )
    logger.info(f"  Produced {len(time_ranges)} segments")

    return [Segment(time_range=tr) for tr in time_ranges]
