"""Step 2: detect fusion (intensity UP steps) in single-particle traces.

Single-colour readout. The physical event this looks for is dequenching: a
self-quenched (dim) liposome becomes bright when its membrane fuses, which
appears in the background-subtracted ROI-sum trace as a step up.

Detection strategy:
  - fuse_search_start_frame:  earliest frame allowed to host a fusion UP.
  - baseline_start_frame:     start of the window used to estimate the
                              gradient noise sigma. It must sit in a stable
                              part of the recording, after any lamp / focus /
                              flow startup transient. The same frame is used
                              downstream as the first frame of the mobility
                              analysis, so it also has to be past the point
                              where the field stops moving.
  - synchronous artifact filter: any frame where more than a set fraction of
    all particles have an UP event is treated as an instrumentation artifact
    and removed from candidate UP events for ALL particles.
  - amplitude floor: a candidate UP must satisfy
        post_plateau - pre_plateau >= max(min_fuse_jump,
                                          min_fuse_jump_ratio * pre_plateau)
  - sharpness floor: peak local gradient / sigma >= min_fuse_sharpness, which
    separates a step from a slow drift of the same total amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.ndimage import median_filter


@dataclass
class EventResult:
    particle_index: int
    fused: bool
    fuse_frame: Optional[int]           # 0-indexed frame
    fuse_wait_s: Optional[float]        # seconds from pH drop
    fuse_jump: Optional[float]          # plateau-after minus plateau-before
    rejected_reason: Optional[str] = None
    fuse_sharpness: Optional[float] = None   # peak_grad / sigma at fuse_frame
    n_up_candidates: Optional[int] = None    # how many candidates were considered


@dataclass
class _RawCandidates:
    """Per-particle raw event candidates before artifact / amplitude filtering.
    Kept around so we can run a 2-pass detector (pass 1 collects all UPs,
    pass 2 re-evaluates after global artifact frames are known)."""
    particle_index: int
    smoothed: np.ndarray
    grad: np.ndarray
    sigma: float
    up_events: np.ndarray          # frame indices, post-collapse, in fuse window
    fuse_window_lo: int
    too_short: bool = False        # set if recording window is empty / sigma=0


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _collapse_adjacent(idx: np.ndarray, gap: int) -> np.ndarray:
    """Keep only the first index in each cluster separated by < gap frames."""
    if idx.size == 0:
        return idx
    keep = [int(idx[0])]
    for i in idx[1:]:
        if i - keep[-1] >= gap:
            keep.append(int(i))
    return np.asarray(keep, dtype=int)


def _plateau(trace: np.ndarray, frame: int, half_window: int) -> float:
    """Median over [frame-half_window, frame+half_window].
    Returns NaN if the requested window is empty (caller MUST handle this)."""
    lo = max(0, frame - half_window)
    hi = min(len(trace), frame + half_window + 1)
    if hi - lo < 1:
        return float("nan")
    return float(np.median(trace[lo:hi]))


# ------------------------------------------------------------------
# Per-particle phase 1 — raw candidate detection
# ------------------------------------------------------------------

def detect_raw(trace: np.ndarray, *,
               fuse_window_lo: int,
               sigma_window_lo: int,
               smooth_window: int,
               k_up: float,
               min_gap_frames: int,
               clip_end_frames: int,
               fuse_window_hi: Optional[int] = None,
               particle_index: int = -1) -> _RawCandidates:
    """Return UP candidates inside the fuse window.

    A candidate is any frame whose smoothed-trace gradient exceeds
    `k_up * sigma`, where sigma is estimated from `sigma_window_lo` onward.
    Candidates closer together than `min_gap_frames` are collapsed to the
    first of the cluster.
    """
    trace = np.asarray(trace, dtype=np.float64)
    T = len(trace)

    smoothed = median_filter(trace, size=max(1, smooth_window))
    grad = np.gradient(smoothed)
    if clip_end_frames > 0:
        grad[-clip_end_frames:] = 0.0

    # Estimate gradient noise sigma from the most-stable window we have access to.
    sigma_pool = grad[sigma_window_lo:]
    sigma_pool = sigma_pool[np.abs(sigma_pool) < 6 * np.std(sigma_pool)] \
                 if sigma_pool.size else sigma_pool   # crude robustification
    if sigma_pool.size == 0 or np.allclose(sigma_pool, 0):
        return _RawCandidates(particle_index, smoothed, grad, 0.0,
                              np.zeros(0, int), fuse_window_lo, too_short=True)
    sigma = float(np.std(sigma_pool))
    if sigma == 0:
        return _RawCandidates(particle_index, smoothed, grad, 0.0,
                              np.zeros(0, int), fuse_window_lo, too_short=True)

    up_thresh = +k_up * sigma

    up_idx = np.flatnonzero(grad > up_thresh)

    # Apply window constraints
    up_idx = up_idx[(up_idx >= fuse_window_lo)]
    if fuse_window_hi is not None:
        up_idx = up_idx[(up_idx <= fuse_window_hi)]

    up_events = _collapse_adjacent(up_idx, min_gap_frames)

    return _RawCandidates(
        particle_index=particle_index,
        smoothed=smoothed, grad=grad, sigma=sigma,
        up_events=up_events,
        fuse_window_lo=fuse_window_lo,
    )


# ------------------------------------------------------------------
# Synchronous-artifact frame detection (across all particles)
# ------------------------------------------------------------------

def find_synchronous_artifact_frames(raws: list[_RawCandidates], n_eligible: int,
                                     sync_threshold: float,
                                     window_radius: int = 1) -> set[int]:
    """A frame F is an artifact if >sync_threshold * n_eligible particles
    have an UP event within F ± window_radius. Returns the union of all
    such frames (and their ±radius neighbours, so the full synchronous
    cluster is excluded)."""
    if n_eligible == 0 or sync_threshold <= 0:
        return set()
    counts: dict[int, int] = {}
    for r in raws:
        for f in r.up_events:
            for d in range(-window_radius, window_radius + 1):
                counts[int(f) + d] = counts.get(int(f) + d, 0) + 1
    cutoff = sync_threshold * n_eligible
    return {f for f, c in counts.items() if c >= cutoff}


# ------------------------------------------------------------------
# Per-particle phase 2 — finalize an EventResult
# ------------------------------------------------------------------

def _peak_gradient_near(grad: np.ndarray, frame: int, half_width: int = 1) -> float:
    """Max of |gradient| in a tiny window around `frame`.
    Used as a 'sharpness' metric: a true sharp step has high local gradient,
    a slow drift has low gradient at every frame."""
    lo = max(0, frame - half_width)
    hi = min(len(grad), frame + half_width + 1)
    return float(np.max(np.abs(grad[lo:hi])))


def finalize_event(raw: _RawCandidates, *,
                   ph_drop_frame: int, dt: float,
                   artifact_frames: set[int],
                   min_fuse_jump: float,
                   min_fuse_jump_ratio: float,
                   min_fuse_sharpness: float,
                   plateau_half_window: int,
                   min_gap_frames: int) -> EventResult:
    """Pick the LARGEST-jump UP candidate that satisfies all of:
        jump   >= max(min_fuse_jump, min_fuse_jump_ratio * pre_plateau)
        sharp  >= min_fuse_sharpness   (peak local gradient / sigma)
    """
    pi = raw.particle_index
    if raw.too_short:
        return EventResult(pi, False, None, None, None,
                           rejected_reason="zero_sigma_or_empty_window")

    smoothed = raw.smoothed
    grad = raw.grad
    sigma = raw.sigma

    # Filter out artifact frames from candidate UP events
    up_candidates = [int(f) for f in raw.up_events if int(f) not in artifact_frames]
    n_up = len(up_candidates)

    if not up_candidates:
        return EventResult(pi, False, None, None, None,
                           rejected_reason="no_up_in_window",
                           n_up_candidates=0)

    # Score every candidate; keep those that pass amplitude AND sharpness
    valid = []
    biggest_seen = -np.inf
    for cand in up_candidates:
        pre  = _plateau(smoothed, cand - min_gap_frames, plateau_half_window)
        post = _plateau(smoothed, cand + min_gap_frames, plateau_half_window)
        # If either plateau is undefined (window outside trace bounds) skip this
        # candidate — we cannot validate amplitude or sharpness reliably.
        if not (np.isfinite(pre) and np.isfinite(post)):
            continue
        jump = post - pre
        biggest_seen = max(biggest_seen, jump)
        if not np.isfinite(jump) or jump <= 0:
            continue
        amp_thr = max(min_fuse_jump, min_fuse_jump_ratio * max(pre, 0.0))
        if jump < amp_thr:
            continue
        sharpness = _peak_gradient_near(grad, cand) / sigma if sigma > 0 else 0.0
        if sharpness < min_fuse_sharpness:
            continue
        valid.append((cand, jump, sharpness))

    if not valid:
        return EventResult(pi, False, None, None, float(biggest_seen),
                           rejected_reason="no_up_above_thresholds",
                           n_up_candidates=n_up)

    # Pick the candidate with the LARGEST plateau jump.
    fuse_frame, fuse_jump, fuse_sharp = max(valid, key=lambda x: x[1])
    fuse_wait_s = (fuse_frame - ph_drop_frame) * dt

    return EventResult(
        particle_index=pi, fused=True,
        fuse_frame=fuse_frame, fuse_wait_s=fuse_wait_s, fuse_jump=float(fuse_jump),
        fuse_sharpness=float(fuse_sharp),
        n_up_candidates=n_up,
    )


# ------------------------------------------------------------------
# Top-level driver: two-pass detection
# ------------------------------------------------------------------

def detect_all(particles, ph_drop_frame: int, dt: float, *,
               fuse_search_start_frame: int,
               baseline_start_frame: int,
               fuse_search_end_frame: Optional[int] = None,
               smooth_window: int = 5,
               k_up: float = 3.0,
               min_gap_s: float = 5.0,
               clip_end_frames: int = 2,
               plateau_half_window: int = 5,
               min_fuse_jump: float = 0.0,
               min_fuse_jump_ratio: float = 0.0,
               min_fuse_sharpness: float = 0.0,
               sync_artifact_threshold: float = 0.0,
               sync_artifact_window: int = 1,
               external_artifact_frames: Optional[set[int]] = None,
               ) -> tuple[list[EventResult], set[int], list[_RawCandidates]]:
    """Two-pass detector.

    Pass 1: collect raw UP candidates per particle, with sigma estimated
            from the stable window (baseline_start_frame onward).
    Pass 2: identify globally synchronous UP frames as instrumentation
            artifacts; finalize each particle's EventResult while masking
            those frames and applying the amplitude and sharpness floors.

    Returns (events, artifact_frame_set, raw_candidates_list).
    """
    min_gap_frames = max(1, int(round(min_gap_s / dt)))

    eligible_idx = [i for i, p in enumerate(particles)
                    if p.is_good == "y" and not getattr(p, "is_mobile", False)]
    n_eligible = len(eligible_idx)

    # ----- Pass 1: raw detect for every eligible particle -----
    raws: list[_RawCandidates] = []
    for i in eligible_idx:
        raws.append(detect_raw(
            particles[i].trace_backsub,
            fuse_window_lo=fuse_search_start_frame,
            fuse_window_hi=fuse_search_end_frame,
            sigma_window_lo=baseline_start_frame,
            smooth_window=smooth_window, k_up=k_up,
            min_gap_frames=min_gap_frames, clip_end_frames=clip_end_frames,
            particle_index=i,
        ))

    # ----- Identify synchronous-artifact frames -----
    artifact_frames = find_synchronous_artifact_frames(
        raws, n_eligible=n_eligible,
        sync_threshold=sync_artifact_threshold,
        window_radius=sync_artifact_window,
    )
    if external_artifact_frames:
        artifact_frames = set(artifact_frames) | set(external_artifact_frames)

    # ----- Pass 2: finalize -----
    events: list[EventResult] = []
    for raw in raws:
        events.append(finalize_event(
            raw, ph_drop_frame=ph_drop_frame, dt=dt,
            artifact_frames=artifact_frames,
            min_fuse_jump=min_fuse_jump,
            min_fuse_jump_ratio=min_fuse_jump_ratio,
            min_fuse_sharpness=min_fuse_sharpness,
            plateau_half_window=plateau_half_window,
            min_gap_frames=min_gap_frames,
        ))

    return events, artifact_frames, raws


def summarize(events: list[EventResult], n_eligible: int) -> dict:
    n_fused = sum(1 for e in events if e.fused)
    return dict(
        n_eligible=n_eligible,
        n_fused=n_fused,
        pct_fused=(n_fused / n_eligible if n_eligible else 0.0),
    )
