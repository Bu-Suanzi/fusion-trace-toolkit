"""Diagnostic plots: render example traces with all event annotations
so the user can eyeball whether the detector is making sensible calls."""
from __future__ import annotations

import os
import random
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from .detect import EventResult


def _format_int_label(value, default: str = "NA") -> str:
    """Format optional numeric diagnostics without crashing on nan/inf."""
    if value is None:
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(v):
        return default
    if np.isposinf(v):
        return "inf"
    if np.isneginf(v):
        return "-inf"
    return str(int(v))


def plot_particle_finding_overlay(video: np.ndarray, particles, *,
                                  find_frames: list[int],
                                  find_avg: int,
                                  out_path: str,
                                  display_percentiles: tuple[float, float] = (1, 99.7)) -> dict:
    """Render one overlay image per find frame.

    `find_frames` are 1-indexed. Each output image averages only that find
    frame's local window (ff ± find_avg), matching the image used for finding
    at that specific time point.
    """
    T = video.shape[0]
    stem, ext = os.path.splitext(out_path)
    if not ext:
        ext = ".png"

    n_good = sum(1 for p in particles if p.is_good == "y")
    n_bad = len(particles) - n_good
    outputs: list[str] = []
    labeled_outputs: list[str] = []
    windows_1idx: list[tuple[int, int]] = []

    for ff in find_frames:
        center = ff - 1
        lo = max(0, center - find_avg)
        hi = min(T, center + find_avg + 1)
        window_frames_0 = np.arange(lo, hi)
        windows_1idx.append((lo + 1, hi))
        img = video[window_frames_0].astype(np.float64).mean(axis=0)

        vmin, vmax = np.percentile(img, display_percentiles)
        def _draw_overlay(ax, *, with_labels: bool) -> None:
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
            for particle_index, p in enumerate(particles):
                cx, cy = p.centroid
                radius = max(p.box.width, p.box.height) / 2
                if p.is_good == "y":
                    edge = "#2ca02c"
                    lw = 0.8
                    alpha = 0.85
                else:
                    edge = "#d62728"
                    lw = 0.5
                    alpha = 0.45
                ax.add_patch(Circle((cx - 1, cy - 1), radius=radius,
                                    fill=False, edgecolor=edge, linewidth=lw,
                                    alpha=alpha))
                if with_labels and p.is_good == "y":
                    ax.text(
                        cx + 1.5, cy - 1.5, str(particle_index),
                        color="#ffe45c", fontsize=4.2, ha="left", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.08",
                                  facecolor="black", edgecolor="none",
                                  alpha=0.55),
                    )
            ax.set_axis_off()

        fig, ax = plt.subplots(figsize=(9, 9))
        _draw_overlay(ax, with_labels=False)
        out_i = f"{stem}_f{ff:04d}{ext}"
        ax.set_title(
            f"Particle finding overlay f{ff}: good={n_good}, rejected={n_bad}\n"
            f"green = used for traces; red = found but rejected\n"
            f"background = mean of frames {lo + 1}-{hi} "
            f"(find_avg={find_avg}, n={len(window_frames_0)} frames)"
        )
        fig.tight_layout()
        fig.savefig(out_i, dpi=180)
        plt.close(fig)
        outputs.append(out_i)

        fig, ax = plt.subplots(figsize=(12, 12))
        _draw_overlay(ax, with_labels=True)
        out_labeled_i = f"{stem}_labels_f{ff:04d}{ext}"
        ax.set_title(
            f"Particle finding overlay with particle_index labels f{ff}\n"
            f"green labeled = good particles used for traces; red = rejected\n"
            f"background = mean of frames {lo + 1}-{hi} "
            f"(find_avg={find_avg}, n={len(window_frames_0)} frames)"
        )
        fig.tight_layout()
        fig.savefig(out_labeled_i, dpi=220)
        plt.close(fig)
        labeled_outputs.append(out_labeled_i)

    return dict(
        out_path=out_path,
        out_paths=outputs,
        labeled_out_paths=labeled_outputs,
        n_good=n_good,
        n_rejected=n_bad,
        find_frames=find_frames,
        display_percentiles=list(display_percentiles),
        finding_windows_1idx=windows_1idx,
        n_averaged_frames=[hi - lo + 1 for lo, hi in windows_1idx],
    )


def _annotate(ax, e: EventResult, *, dt: float, ph_drop_frame: int,
              fuse_search_start_frame: int, baseline_start_frame: int,
              artifact_frames: set[int]):
    # vertical lines: pH drop, fuse window start, baseline (sigma) window start
    # Frame numbers are stored 0-indexed internally; display them 1-indexed
    # (matches CLI conventions and the user's frame numbering).
    ph_t = ph_drop_frame * dt
    fs_t = fuse_search_start_frame * dt
    bs_t = baseline_start_frame * dt
    ax.axvline(ph_t, color="#444", ls="--", lw=1, alpha=0.6,
               label=f"pH drop (f{ph_drop_frame + 1}, t={ph_t:.2f}s)")
    ax.axvline(fs_t, color="#888", ls=":", lw=1, alpha=0.6,
               label=f"fuse-window start (f{fuse_search_start_frame + 1}, "
                     f"t={fs_t:.2f}s)")
    ax.axvline(bs_t, color="#bbb", ls=":", lw=1, alpha=0.6,
               label=f"baseline/sigma-window start (f{baseline_start_frame + 1}, "
                     f"t={bs_t:.2f}s)")
    # event marker
    if e.fuse_frame is not None:
        sharp_str = f", S={e.fuse_sharpness:.1f}" if e.fuse_sharpness else ""
        ax.axvline(e.fuse_frame * dt, color="green", lw=2, alpha=0.85,
                   label=f"fuse f{e.fuse_frame + 1} "
                         f"(t={e.fuse_frame * dt:.2f}s, "
                         f"Δ={_format_int_label(e.fuse_jump, default='0')}{sharp_str})")
    # artifact frames as light shading; one combined legend entry
    if artifact_frames:
        first = True
        for f in sorted(artifact_frames):
            kwargs = dict(color="orange", alpha=0.15, lw=0)
            if first:
                kwargs["label"] = (f"sync-artifact frames (n={len(artifact_frames)}, "
                                   f"removed by --sync-artifact-threshold)")
                first = False
            ax.axvspan((f - 0.5) * dt, (f + 0.5) * dt, **kwargs)


def _plot_grid(particles, events: list[EventResult], indices: list[int], *,
               dt: float, ph_drop_frame: int,
               fuse_search_start_frame: int, baseline_start_frame: int,
               artifact_frames: set[int],
               title: str, out_path: str,
               n_cols: int = 2):
    if not indices:
        # Empty plot with explanatory text
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, f"No traces to plot ({title})", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return

    n = len(indices)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(7 * n_cols, 2.6 * n_rows),
                             squeeze=False)
    for ax, ev_idx in zip(axes.flat, indices):
        e = events[ev_idx]
        p = particles[e.particle_index]
        trace = p.trace_backsub
        T = len(trace)
        times = np.arange(T) * dt
        ax.plot(times, trace, lw=0.5, color="C0", alpha=0.7)
        _annotate(ax, e, dt=dt, ph_drop_frame=ph_drop_frame,
                  fuse_search_start_frame=fuse_search_start_frame,
                  baseline_start_frame=baseline_start_frame,
                  artifact_frames=artifact_frames)
        if e.fused:
            head = f"fuse_wait={e.fuse_wait_s:.1f}s"
        else:
            head = f"not fused  reason={e.rejected_reason or 'NA'}"
        ax.set_title(f"particle #{e.particle_index}   {head}", fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Intensity (counts)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, loc="upper right", framealpha=0.85)

    # Hide any unused subplots
    for ax in axes.flat[len(indices):]:
        ax.set_axis_off()

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_all_traces_pdf(particles, events: list[EventResult], *,
                        dt: float, ph_drop_frame: int,
                        fuse_search_start_frame: int,
                        baseline_start_frame: int,
                        artifact_frames: set[int],
                        out_dir: str,
                        zoom_radius_s: float = 20.0,
                        traces_per_page: int = 1) -> dict:
    """Render every particle into multi-page PDFs, split by fusion call.

    Each page shows one particle. PDF is vector graphics, so the reader can
    zoom infinitely without pixelation. Outputs:
      out_dir/all_fusion_traces_0s_end.pdf
      out_dir/all_not_fusion_traces_0s_end.pdf
    """
    from matplotlib.backends.backend_pdf import PdfPages

    fused = [e for e in events if e.fused]
    not_fused = [e for e in events if not e.fused]

    def _event_title(e: EventResult) -> str:
        bits = [f"Particle #{e.particle_index}"]
        if e.fused:
            bits.append(f"fuse_wait={e.fuse_wait_s:.2f}s")
            bits.append(f"jump={_format_int_label(e.fuse_jump, default='0')}")
            bits.append(f"sharp={(e.fuse_sharpness or 0):.1f}")
        else:
            bits.append("NOT FUSED")
            bits.append(f"reason={e.rejected_reason or 'NA'}")
            if e.fuse_jump is not None:
                bits.append(f"largest_up_seen={_format_int_label(e.fuse_jump)}")
        return "   |   ".join(bits)

    def _render_pdf(class_events, out_path, with_fuse_panel=True):
        if not class_events:
            return 0
        n_panels = 1 + int(with_fuse_panel)
        with PdfPages(out_path) as pdf:
            for e in class_events:
                p = particles[e.particle_index]
                tr = np.asarray(p.trace_backsub, dtype=np.float64)
                T = len(tr)
                times = np.arange(T) * dt
                fig, axes = plt.subplots(n_panels, 1,
                                         figsize=(11, 2.6 * n_panels))
                if n_panels == 1:
                    axes = [axes]
                # Panel 1: full trace
                ax = axes[0]
                ax.plot(times, tr, lw=0.5, color="C0", alpha=0.8)
                _annotate(ax, e, dt=dt, ph_drop_frame=ph_drop_frame,
                          fuse_search_start_frame=fuse_search_start_frame,
                          baseline_start_frame=baseline_start_frame,
                          artifact_frames=artifact_frames)
                ax.set_title(
                    _event_title(e) + "   [FULL TRACE]",
                    fontsize=9,
                )
                ax.set_xlabel("Time (s)", fontsize=8)
                ax.set_ylabel("Intensity (counts)", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25)
                ax.legend(fontsize=6, loc="upper right", framealpha=0.8)

                # Panel 2: zoom around fuse_frame
                if with_fuse_panel:
                    ax = axes[1]
                    if e.fuse_frame is not None:
                        fuse_t = e.fuse_frame * dt
                        lo = max(0, fuse_t - zoom_radius_s)
                        hi = min(times[-1], fuse_t + zoom_radius_s)
                        mask = (times >= lo) & (times <= hi)
                        ax.plot(times[mask], tr[mask], lw=0.7, color="C0", alpha=0.85)
                        _annotate(ax, e, dt=dt, ph_drop_frame=ph_drop_frame,
                                  fuse_search_start_frame=fuse_search_start_frame,
                                  baseline_start_frame=baseline_start_frame,
                                  artifact_frames=artifact_frames)
                        ax.set_xlim(lo, hi)
                        ax.set_title(f"FUSION ZOOM (±{zoom_radius_s:.0f} s around fuse_frame)",
                                     fontsize=9)
                        ax.set_xlabel("Time (s)", fontsize=8)
                        ax.set_ylabel("Intensity (counts)", fontsize=8)
                        ax.tick_params(labelsize=7)
                        ax.grid(alpha=0.25)
                        ax.legend(fontsize=6, loc="upper right", framealpha=0.8)
                    else:
                        ax.set_axis_off()

                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        return len(class_events)

    out = {}
    out["all_fusion_traces_0s_end_pdf"] = f"{out_dir}/all_fusion_traces_0s_end.pdf"
    out["all_not_fusion_traces_0s_end_pdf"] = f"{out_dir}/all_not_fusion_traces_0s_end.pdf"
    out["n_fusion_traces_0s_end"] = _render_pdf(
        fused, out["all_fusion_traces_0s_end_pdf"], with_fuse_panel=False)
    out["n_not_fusion_traces_0s_end"] = _render_pdf(
        not_fused, out["all_not_fusion_traces_0s_end_pdf"], with_fuse_panel=False)
    return out


def plot_fusion_vs_not_fusion_examples(particles, events: list[EventResult], *,
                                       dt: float, ph_drop_frame: int,
                                       fuse_search_start_frame: int,
                                       baseline_start_frame: int,
                                       artifact_frames: set[int],
                                       out_path: str) -> dict:
    """Render one clear fused trace next to one clear not-fused trace."""
    fused = [e for e in events if e.fused]
    not_fused = [e for e in events if not e.fused]
    if not fused or not not_fused:
        return dict(out_path=None, fused_particle_index=None,
                    not_fused_particle_index=None, reason="missing class")

    fused_event = max(fused, key=lambda e: float(e.fuse_jump or 0))
    not_fused_event = max(not_fused, key=lambda e: float(e.fuse_jump or 0))

    choices = [
        ("FUSION", fused_event, "#2ca02c"),
        ("NOT FUSION", not_fused_event, "#1f77b4"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, (label, e, color) in zip(axes, choices):
        p = particles[e.particle_index]
        tr = np.asarray(p.trace_backsub, dtype=np.float64)
        times = np.arange(len(tr)) * dt
        ax.plot(times, tr, lw=0.55, color=color, alpha=0.9)
        _annotate(
            ax, e, dt=dt, ph_drop_frame=ph_drop_frame,
            fuse_search_start_frame=fuse_search_start_frame,
            baseline_start_frame=baseline_start_frame,
            artifact_frames=artifact_frames,
        )
        if e.fused:
            detail = (
                f"particle #{e.particle_index} | fuse frame {e.fuse_frame + 1} "
                f"| wait {e.fuse_wait_s:.2f}s | jump {_format_int_label(e.fuse_jump, default='0')} "
                f"| sharp {(e.fuse_sharpness or 0):.1f}"
            )
        else:
            largest = _format_int_label(e.fuse_jump)
            detail = (
                f"particle #{e.particle_index} | not fused "
                f"| reason {e.rejected_reason or 'NA'} "
                f"| largest up seen {largest}"
            )
        ax.set_title(f"{label}: {detail}", fontsize=10)
        ax.set_ylabel("Trace backsub (counts)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.85)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return dict(
        out_path=out_path,
        fused_particle_index=fused_event.particle_index,
        not_fused_particle_index=not_fused_event.particle_index,
    )


def plot_sample_traces(particles, events: list[EventResult], *,
                       n_per_class: int = 6,
                       dt: float, ph_drop_frame: int,
                       fuse_search_start_frame: int,
                       baseline_start_frame: int,
                       artifact_frames: set[int],
                       out_dir: str,
                       seed: int = 0) -> dict:
    """Pick `n_per_class` random examples from each of:
       - fused
       - not fused
    and save two PNGs into out_dir.

    The not-fused panel is the one worth reading carefully: it is where a
    detector that is set too strictly shows up, as traces with a visible step
    that were nonetheless rejected.
    """
    rng = random.Random(seed)
    fused = [i for i, e in enumerate(events) if e.fused]
    not_fused = [i for i, e in enumerate(events) if not e.fused]

    def _sample(lst):
        if len(lst) <= n_per_class:
            return list(lst)
        return rng.sample(lst, n_per_class)

    fused_idx = _sample(fused)
    not_fused_idx = _sample(not_fused)

    fused_path = f"{out_dir}/sample_fused.png"
    not_fused_path = f"{out_dir}/sample_not_fused.png"

    _plot_grid(particles, events, fused_idx,
               dt=dt, ph_drop_frame=ph_drop_frame,
               fuse_search_start_frame=fuse_search_start_frame,
               baseline_start_frame=baseline_start_frame,
               artifact_frames=artifact_frames,
               title=f"Sample fused traces (n={len(fused_idx)} of {len(fused)})",
               out_path=fused_path)
    _plot_grid(particles, events, not_fused_idx,
               dt=dt, ph_drop_frame=ph_drop_frame,
               fuse_search_start_frame=fuse_search_start_frame,
               baseline_start_frame=baseline_start_frame,
               artifact_frames=artifact_frames,
               title=f"Sample not-fused traces (n={len(not_fused_idx)} of {len(not_fused)})",
               out_path=not_fused_path)
    return dict(fused_png=fused_path, not_fused_png=not_fused_path,
                n_fused=len(fused), n_not_fused=len(not_fused))
