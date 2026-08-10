"""Step 1: TIFF -> per-particle intensity traces.

Mirrors the MATLAB Find_And_Analyze_Particles.m logic closely enough to be
validated against the reference .mat. The trace-extraction formulas are
identical to MATLAB; particle finding is a simplified version (skips the
per-particle Gaussian fit branch in Simplified_Test_Goodness.m).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Optional
import numpy as np
import tifffile
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects


@dataclass
class Box:
    top: int       # 1-indexed inclusive (MATLAB convention)
    bottom: int
    left: int
    right: int

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1

    @property
    def width(self) -> int:
        return self.right - self.left + 1

    def to_slice(self):
        # convert to 0-indexed half-open Python slices
        return (slice(self.top - 1, self.bottom),
                slice(self.left - 1, self.right))


@dataclass
class Particle:
    box: Box
    centroid: tuple[float, float]   # (x, y), 1-indexed (MATLAB convention)
    area: int
    eccentricity: float
    is_good: str   # 'y' or 'n'
    reason_failed: str = "N/A"
    trace: Optional[np.ndarray] = None
    trace_backsub: Optional[np.ndarray] = None
    is_mobile: Optional[bool] = None


@dataclass
class Step1Result:
    particles: list[Particle]
    rough_background: np.ndarray   # (T,)
    total_intensity: np.ndarray    # (T,)
    avg_intensity: np.ndarray      # (T,)
    num_frames: int
    image_shape: tuple[int, int]
    bit_depth: int
    options: dict = field(default_factory=dict)


# ------------------------------------------------------------------
# TIFF + per-frame statistics
# ------------------------------------------------------------------

def resolve_tiff_parts(tif_path: str) -> list[str]:
    """Return MicroManager split-stack TIFF parts in acquisition order.

    MicroManager can split a single logical stack into files named like:
      sample_MMStack_Default.ome.tif
      sample_MMStack_Default_1.ome.tif
      sample_MMStack_Default_2.ome.tif

    The first file often carries metadata for the full frame count, while each
    file only contains its own pages. This helper keeps normal single TIFF
    behavior unchanged and only adds sibling split parts when present.
    """
    path = Path(tif_path)
    name = path.name
    match = re.match(r"^(?P<base>.+?)(?:_(?P<part>\d+))?\.ome\.tif$", name)
    if not match:
        return [str(path)]
    base = match.group("base")
    candidates = []
    for sibling in path.parent.glob(f"{base}*.ome.tif"):
        m = re.match(rf"^{re.escape(base)}(?:_(?P<part>\d+))?\.ome\.tif$", sibling.name)
        if not m:
            continue
        part = int(m.group("part") or 0)
        candidates.append((part, sibling))
    if not candidates:
        return [str(path)]
    return [str(p) for _, p in sorted(candidates)]


def _stack_actual_pages(tif_path: str, frame_limit: Optional[int] = None) -> np.ndarray:
    """Read the physical TIFF pages, ignoring padded OME series shapes.

    Some MicroManager split stacks advertise the full logical SizeT in every
    part even though each file contains only its own pages. tifffile can then
    expose a padded series and zero-fill missing pages. For those files the
    physical TIFF pages are the trustworthy frame count.
    """
    with tifffile.TiffFile(tif_path, is_ome=False) as tif:
        n_pages = len(tif.pages)
        if n_pages == 0:
            raise ValueError(f"No TIFF pages found in {tif_path!r}")
        n_read = n_pages if frame_limit is None else min(n_pages, frame_limit)
        first = tif.pages[0].asarray()
        if first.ndim == 2:
            out = np.empty((n_read,) + first.shape, dtype=first.dtype)
            out[0] = first
            for i in range(1, n_read):
                out[i] = tif.pages[i].asarray()
            return out
        frames = first if first.ndim > 2 else first[None]
        if n_read == 1:
            return frames
        arrays = [frames]
        for i in range(1, n_read):
            arr = tif.pages[i].asarray()
            arrays.append(arr if arr.ndim > 2 else arr[None])
        return np.concatenate(arrays, axis=0)


def _ome_series_looks_padded(tif_path: str) -> bool:
    """Return True when OME metadata advertises more frames than pages."""
    try:
        with tifffile.TiffFile(tif_path, is_ome=False) as tif:
            if not tif.pages:
                return False
            n_pages = len(tif.pages)
            desc = tif.pages[0].description or ""
    except Exception:
        return False
    match = re.search(r'\bSizeT="(\d+)"', desc)
    if not match:
        return False
    return int(match.group(1)) > n_pages


def _load_single_tiff(tif_path: str, frame_limit: Optional[int] = None):
    if _ome_series_looks_padded(tif_path):
        return _stack_actual_pages(tif_path, frame_limit=frame_limit)
    try:
        arr = tifffile.memmap(tif_path)
    except (ValueError, MemoryError):
        arr = tifffile.imread(tif_path)
    if arr.ndim == 2:
        arr = arr[None]
    if frame_limit is not None:
        arr = arr[:frame_limit]
    return arr


def load_video(tif_path: str, frame_limit: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Load a TIFF stack as (T, H, W), auto-concatenating split MMStack parts."""
    parts = resolve_tiff_parts(tif_path)
    if len(parts) == 1:
        arr = _load_single_tiff(parts[0], frame_limit=frame_limit)
    else:
        arrays = []
        remaining = frame_limit
        for part in parts:
            if remaining is not None and remaining <= 0:
                break
            part_arr = _load_single_tiff(part, frame_limit=remaining)
            if remaining is not None:
                remaining -= part_arr.shape[0]
            arrays.append(part_arr)
        if not arrays:
            raise ValueError(f"No frames loaded from {tif_path!r}")
        arr = np.concatenate(arrays, axis=0)
    if frame_limit is not None:
        arr = arr[:frame_limit]
    bit_depth = 16 if arr.dtype == np.uint16 else 8
    return arr, bit_depth


def per_frame_background(video: np.ndarray) -> np.ndarray:
    """Replicates MATLAB:  mean(median(frame))  per frame.
    median() in MATLAB on a 2D matrix returns column medians (axis=0)."""
    # video is (T, H, W); compute median over rows (axis=1) -> (T, W) then mean over W.
    col_medians = np.median(video, axis=1)
    return col_medians.mean(axis=1).astype(np.float64)


def per_frame_total_intensity(video: np.ndarray) -> np.ndarray:
    return video.reshape(video.shape[0], -1).sum(axis=1).astype(np.float64)


# ------------------------------------------------------------------
# Particle finding (simplified vs MATLAB Simplified_Test_Goodness.m)
# ------------------------------------------------------------------

def _build_finding_image(video: np.ndarray, find_frame_1based: int, half_avg: int) -> np.ndarray:
    f = find_frame_1based - 1   # to 0-indexed
    lo, hi = f - half_avg, f + half_avg + 1
    return video[lo:hi].astype(np.float64).mean(axis=0)


def _find_threshold_counts(finding_image: np.ndarray, threshold: int) -> float:
    """MATLAB:  CurrentRoughBackground = mean(min(FindingImage));
                FindingThreshold = (CurrentRoughBackground + Threshold) / 2^BitDepth
                BinaryFindingImage = im2bw(FindingImage, FindingThreshold)
       im2bw with normalized t means: pixel > t * 2^BitDepth.
       So the cutoff in counts = CurrentRoughBackground + Threshold.
    """
    rough_bg = np.min(finding_image, axis=0).mean()  # mean of column mins
    return rough_bg + threshold


def _box_from_centroid(cx: float, cy: float, area: int, min_roi: int,
                       max_roi: Optional[int], W: int, H: int) -> Box:
    """Replicates MATLAB ROI sizing:
        AreaForROI = max(area, MinROI^2); cap at MaxROI^2 if given.
        SizeOfSquareAroundParticle = sqrt(AreaForROI) * 2
        Box centered at (cx, cy), clipped to image bounds (1-indexed).
    """
    area_for_roi = max(area, min_roi ** 2)
    if max_roi is not None and not np.isnan(max_roi):
        area_for_roi = min(area_for_roi, int(max_roi) ** 2)
    half = round(np.sqrt(area_for_roi))   # MATLAB: round(SizeOfSquare/2)
    cxr, cyr = round(cx), round(cy)
    return Box(
        top    = max(cyr - half, 1),
        bottom = min(cyr + half, H),
        left   = max(cxr - half, 1),
        right  = min(cxr + half, W),
    )


def merge_particle_lists(lists_of_particles: list[list[Particle]],
                         merge_distance_px: float = 2.0) -> list[Particle]:
    """Greedy dedup of particles found in multiple find-frames.

    The same physical particle detected at different times will have nearly
    identical centroids (since particles are stationary). We collapse such
    detections into a single representative chosen by:
      (1) prefer is_good == 'y' over 'n'
      (2) within a goodness class, prefer larger area (more reliable detection)
    """
    flat = [p for lst in lists_of_particles for p in lst]
    flat.sort(key=lambda p: (0 if p.is_good == "y" else 1, -p.area))

    chosen: list[Particle] = []
    chosen_xy: list[tuple[float, float]] = []
    for p in flat:
        cx, cy = p.centroid
        if chosen_xy:
            arr = np.asarray(chosen_xy)
            d = np.hypot(arr[:, 0] - cx, arr[:, 1] - cy)
            if d.min() <= merge_distance_px:
                continue
        chosen.append(p)
        chosen_xy.append((cx, cy))
    return chosen


def find_particles(finding_image: np.ndarray, *,
                   threshold: int, min_part: int, max_part: int,
                   max_ecc: float, min_roi: int, max_roi: Optional[int],
                   bit_depth: int) -> list[Particle]:
    """Threshold + connected components + per-particle goodness (simplified).

    The MATLAB original additionally runs a 2D Gaussian fit per particle and
    uses its background offset to re-threshold the cropped ROI. We skip that
    refinement; per-particle area/eccentricity come straight from the global
    threshold mask. Number of "good" particles will therefore not match
    bitwise; the trace assertion validates the more critical extraction code.
    """
    H, W = finding_image.shape
    cutoff = _find_threshold_counts(finding_image, threshold)
    binary = finding_image > cutoff
    # scikit-image >=0.26 renamed `min_size` (removes <N) to `max_size` (removes <=N).
    # Equivalent behaviour: max_size=min_part-1.
    try:
        binary = remove_small_objects(binary, max_size=min_part - 1, connectivity=2)
    except TypeError:
        binary = remove_small_objects(binary, min_size=min_part, connectivity=2)
    lbl = label(binary, connectivity=2)
    props = regionprops(lbl, intensity_image=finding_image)

    saturation_value = (1 << bit_depth) - 1
    particles: list[Particle] = []

    for p in props:
        # MATLAB centroid is (x, y) = (col, row), 1-indexed
        cy_0, cx_0 = p.centroid       # skimage: (row, col), 0-indexed
        cx, cy = cx_0 + 1, cy_0 + 1
        area = int(p.area)
        ecc = float(p.eccentricity)
        box = _box_from_centroid(cx, cy, area, min_roi, max_roi, W, H)

        # Edge test
        size_sq = 2 * round(np.sqrt(max(area, min_roi ** 2)))
        if not (cx > size_sq / 2 + 1 and cx < W - size_sq / 2 - 1 and
                cy > size_sq / 2 + 1 and cy < H - size_sq / 2 - 1):
            reason = "Edge"; good = "n"
        elif np.any(finding_image[box.to_slice()] >= saturation_value - 0.5):
            reason = "Saturation"; good = "n"
        elif area >= max_part:
            reason = ">= Max Size"; good = "n"
        elif ecc > max_ecc:
            reason = "Eccentricity"; good = "n"
        else:
            # Multi-particle-in-ROI test
            sub = binary[box.to_slice()]
            sub_lbl = label(sub, connectivity=1)   # 4-connectivity, like MATLAB
            n_in_roi = sub_lbl.max()
            if n_in_roi != 1:
                reason = "Too Many Regions"; good = "n"
            else:
                reason = "N/A"; good = "y"

        particles.append(Particle(
            box=box, centroid=(cx, cy), area=area,
            eccentricity=ecc, is_good=good, reason_failed=reason,
        ))

    return particles


# ------------------------------------------------------------------
# Trace extraction
# ------------------------------------------------------------------

def extract_traces(video: np.ndarray, particles: list[Particle],
                   bg_per_frame: np.ndarray) -> None:
    """Compute Trace and Trace_BackSub for each particle, in place.

    MATLAB:
        CurrentTraceIntensity = sum( ROI pixels )  per frame
        CurrentTraceIntensityBackSub = trace - bg_per_frame * (Bottom-Top+1)^2
    Note the squared height (not h*w) — this matches MATLAB even for non-square
    edge ROIs.
    """
    T = video.shape[0]
    for p in particles:
        rs, cs = p.box.to_slice()
        sub = video[:, rs, cs].astype(np.float64)
        trace = sub.reshape(T, -1).sum(axis=1)
        n_pixels = (p.box.bottom - p.box.top + 1) ** 2     # MATLAB convention
        p.trace = trace
        p.trace_backsub = trace - bg_per_frame * n_pixels


# ------------------------------------------------------------------
# Top-level driver for step 1
# ------------------------------------------------------------------

def run_step1(tif_path: str, *,
              find_frame, threshold: int = 50,
              find_avg: int = 3, min_part: int = 2, max_part: int = 400,
              max_ecc: float = 0.9, min_roi: int = 2,
              max_roi: Optional[int] = None,
              ph_drop_frame: Optional[int] = None,
              focus_frames=None,
              frame_limit: Optional[int] = None,
              merge_distance_px: float = 2.0) -> Step1Result:
    """`find_frame` may be a single int OR a list/tuple of ints. When multiple
    frames are given, particles are found in each frame independently and the
    union is taken (deduplicated by centroid proximity within
    `merge_distance_px`). This recovers particles that are dim at one time
    point but bright at another (e.g. pre-fusion vs post-fusion)."""
    video, bit_depth = load_video(tif_path, frame_limit=frame_limit)
    T, H, W = video.shape

    bg = per_frame_background(video)
    tot = per_frame_total_intensity(video)
    avg = tot / (H * W)

    if isinstance(find_frame, (list, tuple)):
        find_frames = list(find_frame)
    else:
        find_frames = [find_frame]

    per_frame_particles: list[list[Particle]] = []
    for ff in find_frames:
        finding = _build_finding_image(video, ff, find_avg)
        per_frame_particles.append(find_particles(
            finding, threshold=threshold, min_part=min_part, max_part=max_part,
            max_ecc=max_ecc, min_roi=min_roi, max_roi=max_roi, bit_depth=bit_depth,
        ))

    if len(per_frame_particles) == 1:
        particles = per_frame_particles[0]
    else:
        particles = merge_particle_lists(per_frame_particles,
                                         merge_distance_px=merge_distance_px)

    extract_traces(video, particles, bg)

    opts = dict(find_frame=find_frame, threshold=threshold, find_avg=find_avg,
                min_part=min_part, max_part=max_part, max_ecc=max_ecc,
                min_roi=min_roi, max_roi=max_roi,
                ph_drop_frame=ph_drop_frame, focus_frames=focus_frames,
                merge_distance_px=merge_distance_px,
                per_frame_particle_counts=[len(x) for x in per_frame_particles])
    return Step1Result(
        particles=particles, rough_background=bg, total_intensity=tot,
        avg_intensity=avg, num_frames=T, image_shape=(H, W), bit_depth=bit_depth,
        options=opts,
    )
