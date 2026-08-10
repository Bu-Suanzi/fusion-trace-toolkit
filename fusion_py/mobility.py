"""Detect particles that move during the recording. Mobile particles are
flagged so they can be excluded from event detection.

Approach: split the trace into K time windows. In each window, average frames
and compute the intensity-weighted centroid inside the original ROI (with a
1-pixel border). If the centroid drifts more than `max_excursion_px` between
any two windows where the spot is bright enough to be locatable, the particle
is mobile.
"""
from __future__ import annotations

import numpy as np
from .extract import Particle, Box


def _weighted_centroid(img: np.ndarray) -> tuple[float, float]:
    """Return (cx, cy) in 0-indexed local coordinates, weighted by intensity."""
    img = np.clip(img - img.min(), 0, None)
    s = img.sum()
    if s <= 0:
        return (np.nan, np.nan)
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w]
    return (float((xs * img).sum() / s), float((ys * img).sum() / s))


def is_particle_mobile(video: np.ndarray, box: Box, *,
                       n_windows: int = 8,
                       max_excursion_px: float = 1.0,
                       min_locatable_intensity_ratio: float = 0.3,
                       analysis_start_frame: int = 0) -> bool:
    """Flag particles whose intensity-weighted centroid drifts across windows.

    Only frames from `analysis_start_frame` onward are considered, so
    instrumental transients (lamp turn-on, focus settling, flow start) at
    the very beginning of the recording can't perturb the centroid.

    Only windows whose mean ROI intensity is above
    `min_locatable_intensity_ratio` * (max window intensity) are considered;
    this skips dim/empty windows where centroid is meaningless.
    """
    rs, cs = box.to_slice()
    roi = video[analysis_start_frame:, rs, cs].astype(np.float64)   # (T, h, w)
    T = roi.shape[0]
    if T < n_windows * 2:
        return False

    edges = np.linspace(0, T, n_windows + 1, dtype=int)
    centroids: list[tuple[float, float]] = []
    intensities: list[float] = []
    for i in range(n_windows):
        sub = roi[edges[i]:edges[i + 1]].mean(axis=0)
        cx, cy = _weighted_centroid(sub)
        centroids.append((cx, cy))
        intensities.append(float(sub.mean()))

    intensities = np.asarray(intensities)
    cmax = intensities.max()
    if cmax <= 0:
        return False
    keep = intensities >= min_locatable_intensity_ratio * cmax
    pts = np.array([c for c, k in zip(centroids, keep) if k and not np.isnan(c[0])])
    if len(pts) < 2:
        return False

    # Max pairwise displacement
    dx = pts[:, 0:1] - pts[:, 0:1].T
    dy = pts[:, 1:2] - pts[:, 1:2].T
    d = np.hypot(dx, dy)
    return float(d.max()) > max_excursion_px


def flag_mobile_particles(video: np.ndarray, particles: list[Particle], **kwargs) -> int:
    """Set p.is_mobile in place; return count of mobile particles.

    `kwargs` may include analysis_start_frame, n_windows, max_excursion_px.
    """
    n_mobile = 0
    for p in particles:
        if p.is_good != "y":
            p.is_mobile = None
            continue
        mobile = is_particle_mobile(video, p.box, **kwargs)
        p.is_mobile = mobile
        if mobile:
            n_mobile += 1
    return n_mobile
