"""Interval lattice shared by training, search and evaluation.

An interval is (start clip s, length index j) and covers clips s .. s+LENGTHS[j]-1, i.e. seconds
[1.5 s, end(s+LENGTHS[j])) where the last clip of a video is extended to the annotated duration when the
remainder is shorter than one clip. The lattice is exhaustive in start position and geometric in long lengths.
"""
from __future__ import annotations

import numpy as np

from .paths import CLIP_SECONDS

LENGTHS = list(range(1, 17)) + [18, 20, 22, 24, 28, 32, 40, 48, 64, 80, 104, 136]


def clip_end_time(end_exclusive: int, n_clips: int, duration: float) -> float:
    """Time in seconds at which clip index `end_exclusive - 1` ends."""
    t = CLIP_SECONDS * end_exclusive
    if end_exclusive >= n_clips:
        t = duration if duration - CLIP_SECONDS * n_clips < CLIP_SECONDS else CLIP_SECONDS * n_clips
    return float(min(t, max(duration, CLIP_SECONDS * n_clips)))


def interval_seconds(start: int, length: int, n_clips: int, duration: float) -> tuple[float, float]:
    return CLIP_SECONDS * start, clip_end_time(start + length, n_clips, duration)


def lattice_times(n_clips: int, duration: float, max_t: int | None = None):
    """Return (start_seconds [T, L], end_seconds [T, L], valid [T, L]) for one video on the shared lattice."""
    t = max_t or n_clips
    starts = np.arange(t)[:, None]
    lengths = np.asarray(LENGTHS)[None, :]
    end_excl = starts + lengths
    valid = (end_excl <= n_clips) & (starts < n_clips)
    end = CLIP_SECONDS * end_excl.astype(np.float64)
    tail = duration if duration - CLIP_SECONDS * n_clips < CLIP_SECONDS else CLIP_SECONDS * n_clips
    end = np.where(end_excl >= n_clips, tail, end)
    end = np.minimum(end, max(duration, CLIP_SECONDS * n_clips))
    start = np.broadcast_to(CLIP_SECONDS * starts.astype(np.float64), end.shape).copy()
    return start, end, valid


def iou_with(start: np.ndarray, end: np.ndarray, gt_start: float, gt_end: float) -> np.ndarray:
    inter = np.clip(np.minimum(end, gt_end) - np.maximum(start, gt_start), 0.0, None)
    union = (end - start) + (gt_end - gt_start) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
