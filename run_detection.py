#!/usr/bin/env python3
"""Single-particle fusion detection from a TIFF movie.

Four stages, in order:

  1. finding    -- locate particles on time-averaged images at several frames,
                   merge the per-frame lists, assign each particle an ROI box
  2. traces     -- sum each ROI per frame, subtract the per-frame background
  3. mobility   -- flag particles whose centroid drifts, and exclude them
  4. detection  -- find the intensity UP step in each remaining trace

Outputs per-particle CSVs, the full per-frame traces in long form, an
events.json carrying the exact run configuration, and diagnostic figures.

    python run_detection.py --tif movie.ome.tif --ph-drop 25 \
        --find-frame 55,105,225,475,925,1425 --out outputs/my_run

Frame numbers on the command line and in every output are 1-indexed; the code
is 0-indexed internally and converts at the boundary.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from dataclasses import asdict

import numpy as np

import matplotlib
matplotlib.use("Agg")

from fusion_py.extract import run_step1, load_video
from fusion_py.mobility import flag_mobile_particles
from fusion_py.detect import detect_all, summarize
from fusion_py.diagnostics import (
    plot_sample_traces, plot_all_traces_pdf,
    plot_particle_finding_overlay, plot_fusion_vs_not_fusion_examples,
)


FUSION_STATUS_FIELDS = [
    "particle_index",
    "fused",
    "fuse_frame_0idx",
    "fuse_frame_1idx",
    "fuse_wait_s",
    "fuse_jump",
    "fuse_sharpness",
    "n_up_candidates",
    "rejected_reason",
]

TRACE_LONG_FIELDS = [
    "particle_index",
    "group",
    "frame_0idx",
    "frame_1idx",
    "time_s",
    "trace_backsub",
    "trace_raw",
    "fused",
    "fuse_frame_0idx",
    "fuse_frame_1idx",
    "fuse_wait_s",
]


def write_fusion_status_csvs(rows: list[dict], out_dir: str) -> dict[str, str]:
    """Write per-particle fusion status, split into all / fused / not fused."""

    def csv_row(row: dict) -> dict:
        fuse_frame = row.get("fuse_frame")
        return dict(
            particle_index=row.get("particle_index"),
            fused=row.get("fused"),
            fuse_frame_0idx=fuse_frame,
            fuse_frame_1idx=(
                None if fuse_frame is None else int(fuse_frame) + 1
            ),
            fuse_wait_s=row.get("fuse_wait_s"),
            fuse_jump=row.get("fuse_jump"),
            fuse_sharpness=row.get("fuse_sharpness"),
            n_up_candidates=row.get("n_up_candidates"),
            rejected_reason=row.get("rejected_reason"),
        )

    outputs = {
        "all": os.path.join(out_dir, "all_particles_fusion_status.csv"),
        "fusion": os.path.join(out_dir, "fusion_particles.csv"),
        "not_fusion": os.path.join(out_dir, "not_fusion_particles.csv"),
    }
    subsets = {
        "all": rows,
        "fusion": [row for row in rows if row.get("fused")],
        "not_fusion": [row for row in rows if not row.get("fused")],
    }
    for name, path in outputs.items():
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FUSION_STATUS_FIELDS)
            writer.writeheader()
            for row in subsets[name]:
                writer.writerow(csv_row(row))
    return outputs


def write_particle_trace_long_csvs(particles, rows: list[dict], *,
                                   dt: float, out_dir: str) -> dict[str, str]:
    """Write per-frame raw and background-subtracted traces by fusion group."""

    outputs = {
        "fusion": os.path.join(out_dir, "fusion_traces_long.csv"),
        "not_fusion": os.path.join(out_dir, "not_fusion_traces_long.csv"),
    }
    handles = {}
    writers = {}
    try:
        for group, path in outputs.items():
            handles[group] = open(path, "w", newline="")
            writers[group] = csv.DictWriter(
                handles[group], fieldnames=TRACE_LONG_FIELDS)
            writers[group].writeheader()

        for row in rows:
            particle_index = int(row["particle_index"])
            particle = particles[particle_index]
            trace_backsub = particle.trace_backsub
            trace_raw = particle.trace
            if trace_backsub is None or trace_raw is None:
                continue
            group = "fusion" if row.get("fused") else "not_fusion"
            fuse_frame = row.get("fuse_frame")
            fuse_frame_1idx = (
                None if fuse_frame is None else int(fuse_frame) + 1
            )
            for frame_0idx, (backsub, raw) in enumerate(
                    zip(trace_backsub, trace_raw)):
                writers[group].writerow(dict(
                    particle_index=particle_index,
                    group=group,
                    frame_0idx=frame_0idx,
                    frame_1idx=frame_0idx + 1,
                    time_s=frame_0idx * dt,
                    trace_backsub=backsub,
                    trace_raw=raw,
                    fused=row.get("fused"),
                    fuse_frame_0idx=fuse_frame,
                    fuse_frame_1idx=fuse_frame_1idx,
                    fuse_wait_s=row.get("fuse_wait_s"),
                ))
    finally:
        for handle in handles.values():
            handle.close()
    return outputs


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # ---- input ----
    p.add_argument("--tif", required=True,
                   help="Path to the movie. OME-TIFF multi-file series is "
                        "resolved automatically from the first part.")
    p.add_argument("--out", default="outputs")
    p.add_argument("--dt", type=float, default=0.25, help="seconds per frame")
    p.add_argument("--ph-drop", type=int, required=True,
                   help="Trigger frame number (1-indexed). Fusion wait times "
                        "are measured from here.")
    p.add_argument("--frame-limit", type=int, default=None,
                   help="Cap the number of frames loaded, for quick smoke tests.")

    # ---- stage 1: particle finding ----
    p.add_argument("--find-frame", type=str, required=True,
                   help="Frame(s) for particle finding (1-indexed). Single int "
                        "or comma-separated list (e.g. '55,105,225,475'). "
                        "Multiple frames catch particles that are only visible "
                        "later; the per-frame lists are then merged.")
    p.add_argument("--threshold", type=int, default=100,
                   help="Counts ABOVE the per-frame background estimate. This "
                        "is an absolute count, not a percentile, so it means "
                        "different things in movies with different background.")
    p.add_argument("--find-avg", type=int, default=5,
                   help="Half-width (frames) of the window averaged around "
                        "each find frame before thresholding.")
    p.add_argument("--min-part", type=int, default=4,
                   help="Minimum connected-component area (pixels).")
    p.add_argument("--max-part", type=int, default=100,
                   help="Maximum connected-component area (pixels).")
    p.add_argument("--max-ecc", type=float, default=0.85,
                   help="Maximum eccentricity; rejects streaks and merged pairs.")
    p.add_argument("--min-roi", type=int, default=3,
                   help="Minimum ROI half-size, so a 3 gives a 7x7 box.")
    p.add_argument("--max-roi", type=int, default=None,
                   help="Cap on ROI half-size. Without a cap a large blob gets "
                        "a box big enough to swallow its neighbours. Default = "
                        "no cap.")
    p.add_argument("--merge-distance-px", type=float, default=2.0,
                   help="Two detections from different find frames closer than "
                        "this are treated as the same particle.")

    # ---- search windows ----
    p.add_argument("--fuse-search-start-frame", type=int, default=None,
                   help="1-indexed earliest frame allowed to host a fusion UP. "
                        "Default = ph-drop.")
    p.add_argument("--fuse-search-end-frame", type=int, default=None,
                   help="1-indexed latest frame allowed to host a fusion UP. "
                        "Caps how late a step is still called fusion. "
                        "Default = no cap.")
    p.add_argument("--baseline-start-frame", type=int, default=None,
                   help="1-indexed start of the stable window. Two things use "
                        "it: the gradient noise sigma is estimated from this "
                        "frame onward, and the mobility centroid analysis "
                        "starts here. Set it past any injection or flow "
                        "transient, or the transient inflates sigma and "
                        "suppresses real events. Default = ph-drop.")

    # ---- stage 3: mobility ----
    p.add_argument("--max-excursion-px", type=float, default=2.0,
                   help="A particle whose centroid moves more than this between "
                        "any two locatable windows is flagged mobile and "
                        "excluded. Use the SAME value for every condition being "
                        "compared -- a looser cap on one group admits drifting "
                        "particles there and nowhere else.")
    p.add_argument("--mobility-windows", type=int, default=12,
                   help="Number of time windows the trace is split into.")
    p.add_argument("--mobility-min-locatable-intensity-ratio",
                   type=float, default=0.3,
                   help="Only windows brighter than this fraction of the "
                        "particle's brightest window are used; a centroid "
                        "measured on noise is meaningless.")

    # ---- stage 4: detection ----
    p.add_argument("--k-up", type=float, default=3.0,
                   help="A candidate UP is a frame whose smoothed-trace "
                        "gradient exceeds k_up * sigma.")
    p.add_argument("--smooth-window", type=int, default=5,
                   help="Median-filter window (frames) applied before the "
                        "gradient is taken.")
    p.add_argument("--clip-end-frames", type=int, default=2,
                   help="Zero the gradient in the last N frames, to avoid "
                        "end-of-recording edge artifacts.")
    p.add_argument("--plateau-half-window", type=int, default=5,
                   help="Half-width (frames) of the median windows used to "
                        "estimate the pre- and post-step plateaus.")
    p.add_argument("--min-gap-s", type=float, default=5.0,
                   help="Candidates closer together than this are collapsed to "
                        "one. Also the offset at which the pre/post plateaus "
                        "are centred.")
    p.add_argument("--min-fuse-jump", type=float, default=100.0,
                   help="Absolute amplitude floor (counts). 0 = disabled. See "
                        "the detection-bias note in the README before changing "
                        "this between conditions.")
    p.add_argument("--min-fuse-jump-ratio", type=float, default=0.3,
                   help="Relative amplitude floor: the jump must also be at "
                        "least this fraction of the pre-step plateau. 0.3 = a "
                        "30%% rise. 0 = disabled.")
    p.add_argument("--min-fuse-sharpness", type=float, default=5.0,
                   help="Sharpness floor (peak |gradient| / sigma at the step). "
                        "Separates a sudden step from a slow drift of the same "
                        "total amplitude. 0 = disabled.")

    # ---- artifact frames ----
    p.add_argument("--sync-artifact-threshold", type=float, default=0.20,
                   help="If more than this fraction of eligible particles have "
                        "an UP event in the same frame, that frame is treated "
                        "as an instrument artifact (lamp glitch, flow surge) "
                        "and excluded for ALL particles. 0 = disabled.")
    p.add_argument("--sync-artifact-window", type=int, default=1,
                   help="Half-width in frames of the artifact cluster.")
    p.add_argument("--manual-artifact-frames", type=str, default="",
                   help="Comma-separated 1-indexed frames/ranges to exclude by "
                        "hand, e.g. '55-63,680-683'. A human override; prefer "
                        "the automatic detectors.")
    p.add_argument("--global-artifact-k", type=float, default=0.0,
                   help="Automatic whole-frame artifact detector: frames where "
                        "the whole-movie intensity change exceeds K robust "
                        "sigma are excluded. 0 = disabled.")
    p.add_argument("--global-artifact-window", type=int, default=1,
                   help="Expand each automatically detected artifact frame by "
                        "± this many frames.")
    p.add_argument("--global-artifact-source",
                   choices=("avg", "background", "total"), default="avg",
                   help="Which whole-frame signal --global-artifact-k watches.")

    # ---- diagnostics ----
    p.add_argument("--n-sample-traces", type=int, default=6,
                   help="How many example traces to render per class.")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--render-all-traces-pdf", action="store_true", default=True,
                   help="Render every particle into multi-page PDFs, one per "
                        "class. Default ON.")
    p.add_argument("--no-render-all-traces-pdf",
                   dest="render_all_traces_pdf", action="store_false")
    p.add_argument("--all-traces-fuse-zoom-radius-s", type=float, default=20.0,
                   help="Zoom panel half-width (s) around the step.")
    return p.parse_args()


def _parse_frame_ranges_1idx(spec: str) -> set[int]:
    """Parse comma-separated 1-indexed frames/ranges into 0-indexed frames."""
    frames: set[int] = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                lo, hi = hi, lo
            frames.update(range(lo - 1, hi))
        else:
            frames.add(int(part) - 1)
    return {f for f in frames if f >= 0}


def _robust_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = 1.4826 * mad
    if sigma <= 0:
        sigma = float(np.std(x))
    return float(sigma)


def _find_global_artifact_frames(signal: np.ndarray, *,
                                 k: float, window: int) -> set[int]:
    """Find frames with abnormal whole-frame intensity jumps.

    The returned frames are 0-indexed and expanded by ±window.
    """
    if k <= 0:
        return set()
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size < 3:
        return set()
    delta = np.diff(sig, prepend=sig[0])
    sigma = _robust_sigma(delta[1:])
    if sigma <= 0:
        return set()
    center = float(np.median(delta[1:]))
    hits = np.flatnonzero(np.abs(delta - center) > k * sigma)
    out: set[int] = set()
    for f in hits:
        for j in range(int(f) - window, int(f) + window + 1):
            if 0 <= j < sig.size:
                out.add(j)
    return out


def _resolve_window_frames(args, ph_drop_0):
    """Resolve the three window frames to 0-indexed values."""
    fuse0 = (args.fuse_search_start_frame - 1
             if args.fuse_search_start_frame is not None else ph_drop_0)
    base0 = (args.baseline_start_frame - 1
             if args.baseline_start_frame is not None else ph_drop_0)
    fuse_end0 = (args.fuse_search_end_frame - 1
                 if args.fuse_search_end_frame is not None else None)
    return max(0, fuse0), max(0, base0), fuse_end0


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    ph_drop_0 = args.ph_drop - 1                          # 0-indexed

    # ----- Stage 1 + 2: finding and trace extraction -----
    find_frames = [int(x) for x in str(args.find_frame).split(",")]
    print(f"[1/4 finding] extracting traces (find frames: {find_frames})...",
          flush=True)
    s1 = run_step1(
        args.tif,
        find_frame=(find_frames if len(find_frames) > 1 else find_frames[0]),
        threshold=args.threshold,
        find_avg=args.find_avg, min_part=args.min_part, max_part=args.max_part,
        max_ecc=args.max_ecc, min_roi=args.min_roi, max_roi=args.max_roi,
        ph_drop_frame=args.ph_drop, frame_limit=args.frame_limit,
        merge_distance_px=args.merge_distance_px,
    )
    if len(find_frames) > 1:
        per = s1.options["per_frame_particle_counts"]
        print(f"  per-frame finds: {dict(zip(find_frames, per))}; "
              f"merged unique = {len(s1.particles)}", flush=True)
    n_good = sum(1 for p in s1.particles if p.is_good == "y")
    print(f"  found {len(s1.particles)} unique particles ({n_good} good)",
          flush=True)

    overlay_path = os.path.join(args.out, "particle_finding_overlay.png")
    video, _ = load_video(args.tif, frame_limit=args.frame_limit)
    overlay = plot_particle_finding_overlay(
        video, s1.particles,
        find_frames=find_frames,
        find_avg=args.find_avg,
        out_path=overlay_path,
    )
    print(f"  saved particle overlays: {len(overlay['out_paths'])} plain + "
          f"{len(overlay['labeled_out_paths'])} labeled PNGs "
          f"(green good={overlay['n_good']}, red rejected={overlay['n_rejected']}; "
          f"background windows={overlay['finding_windows_1idx']})", flush=True)

    # ----- Resolve search windows -----
    fuse_start_0, baseline_start_0, fuse_end_0 = _resolve_window_frames(
        args, ph_drop_0)
    fuse_end_str = f"frame {fuse_end_0 + 1}" if fuse_end_0 is not None else "end"
    print(f"[windows] fusion search: frame {fuse_start_0 + 1} -> {fuse_end_str}"
          f"   |   baseline (sigma + mobility): frame {baseline_start_0 + 1} -> end",
          flush=True)

    # ----- Whole-frame / manually annotated artifact frames -----
    manual_artifact_frames = _parse_frame_ranges_1idx(args.manual_artifact_frames)
    if args.global_artifact_source == "background":
        global_signal = s1.rough_background
    elif args.global_artifact_source == "total":
        global_signal = s1.total_intensity
    else:
        global_signal = s1.avg_intensity
    global_artifact_frames = _find_global_artifact_frames(
        global_signal,
        k=args.global_artifact_k,
        window=args.global_artifact_window,
    )
    external_artifact_frames = manual_artifact_frames | global_artifact_frames
    if manual_artifact_frames or global_artifact_frames:
        def _fmt(frames: set[int]) -> str:
            vals = sorted(f + 1 for f in frames)
            return str(vals) if len(vals) <= 30 else f"{len(vals)} frames"
        print("[artifacts] excluding extra whole-frame/manual artifact frames:")
        print(f"  manual: {_fmt(manual_artifact_frames)}")
        print(f"  global ({args.global_artifact_source}, k={args.global_artifact_k}): "
              f"{_fmt(global_artifact_frames)}", flush=True)

    # ----- Stage 3: mobility -----
    print(f"[2/4 mobility] flagging mobile particles "
          f"(centroid measured from frame {baseline_start_0 + 1} onward)...",
          flush=True)
    n_mobile = flag_mobile_particles(
        video, s1.particles,
        n_windows=args.mobility_windows,
        max_excursion_px=args.max_excursion_px,
        min_locatable_intensity_ratio=args.mobility_min_locatable_intensity_ratio,
        analysis_start_frame=baseline_start_0,
    )
    n_eligible = sum(1 for p in s1.particles
                     if p.is_good == "y" and not p.is_mobile)
    print(f"  mobile: {n_mobile}    eligible for event detection: {n_eligible}",
          flush=True)

    # ----- Stage 4: detection -----
    print("[3/4 detection] two-pass detection "
          "(raw -> artifact-filter -> finalize)...", flush=True)
    events, artifact_frames, _raws = detect_all(
        s1.particles, ph_drop_frame=ph_drop_0, dt=args.dt,
        fuse_search_start_frame=fuse_start_0,
        baseline_start_frame=baseline_start_0,
        fuse_search_end_frame=fuse_end_0,
        smooth_window=args.smooth_window,
        k_up=args.k_up,
        clip_end_frames=args.clip_end_frames,
        plateau_half_window=args.plateau_half_window,
        min_gap_s=args.min_gap_s,
        min_fuse_jump=args.min_fuse_jump,
        min_fuse_jump_ratio=args.min_fuse_jump_ratio,
        min_fuse_sharpness=args.min_fuse_sharpness,
        sync_artifact_threshold=args.sync_artifact_threshold,
        sync_artifact_window=args.sync_artifact_window,
        external_artifact_frames=external_artifact_frames,
    )
    artifact_frames_1idx = sorted(f + 1 for f in artifact_frames)
    print(f"  artifact frames removed (1-indexed): "
          f"{artifact_frames_1idx if len(artifact_frames_1idx) <= 30 else f'{len(artifact_frames_1idx)} frames'}",
          flush=True)
    summary = summarize(events, n_eligible)
    print("  ", summary, flush=True)

    # The rejection breakdown is the honest counterpart to the fusion count:
    # it says how many particles were dropped and by which rule.
    rej = Counter(e.rejected_reason for e in events if not e.fused)
    if rej:
        print("  rejection reasons:")
        for r, n in rej.most_common():
            print(f"    {n:5d}  {r}", flush=True)

    # ----- Diagnostics -----
    print("[4/4 diagnostics] rendering figures...", flush=True)
    diag = plot_sample_traces(
        s1.particles, events, n_per_class=args.n_sample_traces,
        dt=args.dt, ph_drop_frame=ph_drop_0,
        fuse_search_start_frame=fuse_start_0,
        baseline_start_frame=baseline_start_0,
        artifact_frames=artifact_frames,
        out_dir=args.out, seed=args.sample_seed,
    )
    print(f"  fused ({diag['n_fused']} total): {diag['fused_png']}")
    print(f"  not fused ({diag['n_not_fused']} total): {diag['not_fused_png']}",
          flush=True)

    compare = plot_fusion_vs_not_fusion_examples(
        s1.particles, events,
        dt=args.dt, ph_drop_frame=ph_drop_0,
        fuse_search_start_frame=fuse_start_0,
        baseline_start_frame=baseline_start_0,
        artifact_frames=artifact_frames,
        out_path=os.path.join(args.out, "fusion_vs_not_fusion_traces.png"),
    )
    if compare["out_path"]:
        print(f"  fusion vs not-fusion comparison: {compare['out_path']}",
              flush=True)

    all_traces = {}
    if args.render_all_traces_pdf:
        all_traces = plot_all_traces_pdf(
            s1.particles, events,
            dt=args.dt, ph_drop_frame=ph_drop_0,
            fuse_search_start_frame=fuse_start_0,
            baseline_start_frame=baseline_start_0,
            artifact_frames=artifact_frames,
            out_dir=args.out,
            zoom_radius_s=args.all_traces_fuse_zoom_radius_s,
        )
        print(f"  all-trace PDFs: "
              f"{all_traces.get('n_fusion_traces_0s_end', 0)} fused, "
              f"{all_traces.get('n_not_fusion_traces_0s_end', 0)} not fused",
              flush=True)

    # ----- Write results -----
    rows = [asdict(e) for e in events]
    fusion_status_csvs = write_fusion_status_csvs(rows, args.out)
    trace_long_csvs = write_particle_trace_long_csvs(
        s1.particles, rows, dt=args.dt, out_dir=args.out)

    with open(os.path.join(args.out, "events.json"), "w") as f:
        json.dump(dict(
            run_config=vars(args),
            summary=summary,
            n_particles_found=len(s1.particles),
            n_particles_good=n_good,
            n_mobile=n_mobile,
            n_eligible=n_eligible,
            rejection_reasons=dict(rej),
            artifact_frames=sorted(int(x) for x in artifact_frames),
            manual_artifact_frames=sorted(int(x) for x in manual_artifact_frames),
            global_artifact_frames=sorted(int(x) for x in global_artifact_frames),
            fuse_search_start_frame_0idx=fuse_start_0,
            fuse_search_end_frame_0idx=fuse_end_0,
            baseline_start_frame_0idx=baseline_start_0,
            ph_drop_frame_0idx=ph_drop_0,
            events=rows,
        ), f, indent=2, default=str)

    print(f"  saved {args.out}/events.json")
    print("  saved fusion status CSVs:")
    for path in fusion_status_csvs.values():
        print(f"    {path}")
    print("  saved per-frame trace CSVs:")
    for path in trace_long_csvs.values():
        print(f"    {path}", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
