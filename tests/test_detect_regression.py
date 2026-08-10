#!/usr/bin/env python3
"""Regression test: the CM-free detector must reproduce the original detector
exactly on the fusion side.

This is the check that licenses the removal of the content-mixing code from
`detect.py`. It is not a test of whether the detector is *right* -- it is a test
that deleting the DOWN-step machinery changed nothing about the UP-step
machinery. Every fusion-side field of every particle, plus the synchronous
artifact frame set, must be bit-identical between the two implementations.

The original `fusion_py.detect` is imported from the parent project directory,
so this test only runs inside the development checkout. It is not part of the
toolkit's runtime requirements.

    python tests/test_detect_regression.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLKIT = HERE.parent
PROJECT = TOOLKIT.parent
TRACE_DIR = PROJECT / "outputs" / "v2" / "01_traces"

sys.path.insert(0, str(TOOLKIT))
from fusion_py import detect as new_detect          # noqa: E402


def _load_original():
    """Import the pre-refactor detector from the parent project."""
    path = PROJECT / "fusion_py" / "detect.py"
    if not path.exists():
        raise SystemExit(f"original detector not found at {path}")
    spec = importlib.util.spec_from_file_location("_orig_detect", path)
    mod = importlib.util.module_from_spec(spec)
    # @dataclass resolves annotations through sys.modules, so register first.
    sys.modules["_orig_detect"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Particle:
    """Minimal stand-in carrying only what detect_all reads."""

    def __init__(self, trace_backsub):
        self.trace_backsub = trace_backsub
        self.is_good = "y"
        self.is_mobile = False


# Fusion-side fields that must match. `n_up_candidates` and `rejected_reason`
# are included deliberately: they are the fields that would move first if the
# candidate set or the sigma estimate had been disturbed.
FIELDS = ("particle_index", "fused", "fuse_frame", "fuse_wait_s", "fuse_jump",
          "fuse_sharpness", "n_up_candidates", "rejected_reason")

# Detection parameters. These mirror the legacy defaults; the point of the test
# is old-vs-new on identical inputs, so the exact values only need to be ones
# that actually produce a mix of fused and rejected particles.
PARAMS = dict(
    smooth_window=5,
    k_up=3.0,
    min_gap_s=5.0,
    clip_end_frames=2,
    plateau_half_window=5,
    min_fuse_jump=100.0,
    min_fuse_jump_ratio=0.5,
    min_fuse_sharpness=3.0,
    sync_artifact_threshold=0.05,
    sync_artifact_window=1,
)

DT = 0.25

# The movie list and each movie's trigger frame are experiment metadata, so
# they live in an untracked local file rather than in this repository:
#
#     tests/movies.local.json
#     { "<movie_dir_name>": <ph_drop_frame_1idx>, ... }
#
# Each key must name a subdirectory of TRACE_DIR containing a traces.npz with a
# `trace_backsub` array of shape (n_particles, n_frames).
MOVIES_FILE = HERE / "movies.local.json"


def _load_movies() -> dict[str, int]:
    if not MOVIES_FILE.exists():
        raise SystemExit(
            f"{MOVIES_FILE} not found. This test replays real traces, so it "
            f"needs a local map of movie directory -> trigger frame "
            f"(1-indexed), e.g.\n"
            f'    {{"my_movie": 25, "another_movie": 51}}')
    with open(MOVIES_FILE) as f:
        return {str(k): int(v) for k, v in json.load(f).items()}


def _compare_movie(name: str, orig, ph_drop_1idx: int) -> tuple[int, int]:
    """Run both detectors on one movie's traces. Returns (n_particles, n_fused)."""
    npz = TRACE_DIR / name / "traces.npz"
    traces = np.load(npz)["trace_backsub"].astype(np.float64)
    particles = [_Particle(t) for t in traces]

    ph_drop_0 = ph_drop_1idx - 1
    fuse_start_0 = ph_drop_0
    fuse_end_0 = ph_drop_0 + 300
    baseline_start_0 = ph_drop_0 + 40      # the legacy CM_SEARCH_START_FRAME role

    old_events, old_artifacts, _ = orig.detect_all(
        particles, ph_drop_frame=ph_drop_0, dt=DT,
        fuse_search_start_frame=fuse_start_0,
        cm_search_start_frame=baseline_start_0,
        fuse_search_end_frame=fuse_end_0,
        k_down=3.0,
        **PARAMS,
    )
    new_events, new_artifacts, _ = new_detect.detect_all(
        particles, ph_drop_frame=ph_drop_0, dt=DT,
        fuse_search_start_frame=fuse_start_0,
        baseline_start_frame=baseline_start_0,
        fuse_search_end_frame=fuse_end_0,
        **PARAMS,
    )

    if old_artifacts != new_artifacts:
        raise AssertionError(
            f"{name}: artifact frame sets differ "
            f"(old {len(old_artifacts)}, new {len(new_artifacts)}; "
            f"symmetric difference {sorted(old_artifacts ^ new_artifacts)[:20]})")

    if len(old_events) != len(new_events):
        raise AssertionError(
            f"{name}: {len(old_events)} old events vs {len(new_events)} new")

    for o, n in zip(old_events, new_events):
        for field in FIELDS:
            a, b = getattr(o, field), getattr(n, field)
            same = (a == b) or (
                isinstance(a, float) and isinstance(b, float)
                and np.isnan(a) and np.isnan(b))
            if not same:
                raise AssertionError(
                    f"{name}: particle {o.particle_index} field {field!r} "
                    f"differs: old={a!r} new={b!r}")

    return len(new_events), sum(1 for e in new_events if e.fused)


def main() -> int:
    if not TRACE_DIR.exists():
        raise SystemExit(f"trace directory not found: {TRACE_DIR}")
    orig = _load_original()
    ph_drop_1idx = _load_movies()

    movies = [m for m in ph_drop_1idx if (TRACE_DIR / m / "traces.npz").exists()]
    if not movies:
        raise SystemExit(f"no traces.npz found under {TRACE_DIR}")

    total_p = total_f = 0
    for i, name in enumerate(sorted(movies), 1):
        n_p, n_f = _compare_movie(name, orig, ph_drop_1idx[name])
        total_p += n_p
        total_f += n_f
        print(f"[{i}/{len(movies)}] {name:16s} {n_p:6d} particles  "
              f"{n_f:5d} fused  -- identical", flush=True)

    print(f"\nPASS: {total_p} particles across {len(movies)} movies, "
          f"{total_f} fusion events, every fusion field identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
