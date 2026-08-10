# fusion_trace_toolkit

Single-particle fluorescence trace extraction and fusion-step detection for
TIRF/widefield movies of surface-tethered liposomes.

The measurement it is built for: liposomes carrying a self-quenched membrane
dye are tethered to a coverslip and imaged; a pH drop triggers fusion; a
particle that fuses dequenches and its fluorescence steps up. The toolkit finds
the particles, extracts one intensity trace per particle, and reports for each
one whether it produced a step, when, and how large.

It answers only that. There is no downstream analysis and no plotting beyond
the diagnostics needed to check the detector's calls.

---

## What it does, stage by stage

```
TIFF movie
    │
    ├─ 1. finding      threshold time-averaged images at several frames,
    │                  merge the per-frame particle lists, assign each an ROI
    │
    ├─ 2. traces       sum each ROI per frame, subtract the per-frame background
    │
    ├─ 3. mobility     flag particles whose centroid drifts; exclude them
    │
    └─ 4. detection    find the intensity UP step in each remaining trace
                       │
                       └─→ CSVs, events.json, diagnostic figures
```

### 1. Particle finding

For each frame in `--find-frame`, the movie is averaged over `frame ± find_avg`
and thresholded at

```
cutoff = mean(column minima of the averaged image) + THRESHOLD
```

`THRESHOLD` is in **absolute counts**, not a percentile. Connected components
smaller than `--min-part` are removed, and each surviving component becomes a
candidate particle with an ROI box sized from its area:

```
area_for_roi = clamp(area, min_roi², max_roi²)
half         = round(sqrt(area_for_roi))
box          = [cx ± half, cy ± half], clipped to the image
```

A particle is marked good (`is_good == "y"`) only if it passes all four tests,
in this order — the first failure is recorded in `reason_failed`:

| test | rejects |
|---|---|
| Edge | box would clip the image border |
| Saturation | any pixel in the box at the bit-depth ceiling |
| `>= Max Size` | area at or above `--max-part` |
| Eccentricity | above `--max-ecc`; streaks and merged pairs |
| Too Many Regions | more than one component inside the box |

Finding on **several** frames catches particles that only become visible later.
The lists are then merged greedily: detections within `--merge-distance-px` of
an already-kept particle are dropped, preferring good over rejected and, within
a class, larger area.

**Set `--merge-distance-px` from your ROI size, not from how many particles you
want.** Lowering it always finds more particles, but below roughly the ROI width
the extra ones are the same particle counted twice, with overlapping ROIs and
therefore correlated traces.

### 2. Trace extraction

```
trace(t)         = sum of the ROI pixels in frame t
background(t)    = mean over columns of ( median down each column of frame t )
trace_backsub(t) = trace(t) - background(t) * n_pixels
```

Two properties of this that matter downstream:

- **Traces are ROI sums, not means.** Every count-valued parameter
  (`--min-fuse-jump`, `THRESHOLD`) therefore scales with ROI area. Changing
  `--min-roi` or `--max-roi` changes what those thresholds mean.
- **The background is one scalar per frame, for the whole field.** If the
  illumination is uneven, a particle's measured brightness partly reflects
  *where in the field it sits*. This is fine for detecting a step in one
  particle's own trace, which is what this toolkit does. It is not fine for
  comparing absolute brightness between particles at different positions, and
  it will bias any comparison that does so.
- `trace_backsub` can be **negative** for dim particles whose ROI shot noise
  straddles zero. That is expected, not a bug. Any downstream ratio metric has
  to handle it; do not filter those particles out reflexively, since "dim" may
  be the effect you are looking for.

`n_pixels` uses `(box height)²` rather than height × width. This is inherited
from the MATLAB implementation this code was ported from. It differs from
height × width only for non-square edge-clipped ROIs, and those particles are
already rejected by the Edge test, so in practice it never fires.

### 3. Mobility filter

The trace is split into `--mobility-windows` equal time windows starting at
`--baseline-start-frame`. In each window the frames are averaged and the
intensity-weighted centroid is computed inside the ROI (plus a 1 px border).
Windows dimmer than `--mobility-min-locatable-intensity-ratio` of the
particle's brightest window are skipped, since a centroid measured on noise is
meaningless. If the centroid moves more than `--max-excursion-px` between any
two remaining windows, the particle is flagged mobile and excluded from
detection.

**Use the same `--max-excursion-px` for every condition you intend to compare.**
A looser cap on one group admits drifting particles there and nowhere else,
and a drifting particle moving into or out of its ROI produces a step that
looks exactly like fusion.

### 4. Fusion step detection

Two passes over the eligible particles.

**Pass 1, per particle.** The trace is median-filtered over `--smooth-window`
frames and differentiated. The gradient noise scale is

```
sigma = std( gradient[baseline_start_frame:] ),  after clipping |g| > 6·std
```

Any frame inside the fusion window whose gradient exceeds `k_up · sigma` is a
candidate; candidates closer together than `--min-gap-s` collapse to the first
of the cluster.

**Between passes, across all particles.** A frame where more than
`--sync-artifact-threshold` of eligible particles have a candidate is treated
as an instrument artifact — a lamp glitch, a flow surge — and removed from
every particle's candidate list. `--global-artifact-k` adds a second,
independent detector working on whole-frame intensity, and
`--manual-artifact-frames` lets you mask frames by hand.

**Pass 2, per particle.** Each surviving candidate is scored on

```
pre    = median( smoothed[cand - min_gap ± plateau_half_window] )
post   = median( smoothed[cand + min_gap ± plateau_half_window] )
jump   = post - pre
sharp  = max|gradient| within ±1 frame of cand  /  sigma
```

and kept only if

```
jump  >= max( min_fuse_jump, min_fuse_jump_ratio · pre )
sharp >= min_fuse_sharpness
```

The **largest-jump** survivor becomes the fusion event. If none survives, the
particle is recorded as not fused with `rejected_reason` set to one of:

| reason | meaning |
|---|---|
| `no_up_in_window` | no candidate at all inside the fusion window |
| `no_up_above_thresholds` | candidates existed but none cleared the amplitude and sharpness floors. `fuse_jump` still carries the largest jump seen, so you can see how close it came |
| `zero_sigma_or_empty_window` | the sigma window was empty or flat; the trace could not be evaluated |

The rejection breakdown is printed at the end of every run. Read it: it is the
honest counterpart to the fusion count.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer.

## Run

Copy the config template, fill in your movie and timing, then:

```bash
cp config_template.env my_sample.env
$EDITOR my_sample.env
bash jobs/run_from_config.sh my_sample.env
```

Or call the entry point directly:

```bash
python run_detection.py \
    --tif /path/to/movie_MMStack_Default.ome.tif \
    --out outputs/my_run \
    --dt 0.25 --ph-drop 46 \
    --find-frame 100,300,600,1000,1500 \
    --threshold 90 --find-avg 8 --min-roi 3 --merge-distance-px 6.5 \
    --fuse-search-start-frame 60 --fuse-search-end-frame 300 \
    --baseline-start-frame 65 \
    --min-fuse-jump 100 --min-fuse-jump-ratio 0.5 --min-fuse-sharpness 4.0
```

`python run_detection.py --help` documents every flag. Add `--frame-limit 400`
for a fast smoke test on a truncated movie.

**Before a real run, look at the finding overlay.** `THRESHOLD` is an absolute
count, so a value that works on one movie can be badly wrong on another with a
different background level. The overlay PNGs draw every accepted particle in
green and every rejected one in red, on the same averaged image the finder used.

## Units and conventions

| Field | Unit | Note |
|---|---|---|
| `--dt` | seconds per frame | |
| `--ph-drop` | **frame, 1-indexed** | not seconds |
| `--fuse-search-start-frame` / `--fuse-search-end-frame` | **frame, 1-indexed** | `300` means frame 300, not 300 s |
| `--baseline-start-frame` | **frame, 1-indexed** | |
| `--find-frame` | frames, 1-indexed, comma separated | |
| `--manual-artifact-frames` | frames/ranges, 1-indexed | e.g. `100-105,239-245` |
| `--threshold` | absolute counts above background | not a percentile |
| `--min-fuse-jump` | counts summed over the ROI | scales with ROI area |

Everything on the command line and in every output file is **1-indexed**. The
code is 0-indexed internally and converts at the boundary. Where both appear,
the column name says which: `fuse_frame_0idx` and `fuse_frame_1idx`.

## `--baseline-start-frame` deserves its own paragraph

Two separate things read it:

1. the gradient noise `sigma` is estimated from this frame onward
2. the mobility centroid analysis starts here

So it is not a cosmetic setting. Put it **after** the injection or flow
transient has settled. Set it too early and the transient is inside the sigma
pool, sigma is inflated, every particle's `k_up · sigma` bar rises, and real
events go undetected — quietly, with no warning, showing up only as a low
fusion rate.

## Outputs

| File | Contents |
|---|---|
| `all_particles_fusion_status.csv` | one row per eligible particle: `fused`, `fuse_frame_0idx/1idx`, `fuse_wait_s`, `fuse_jump`, `fuse_sharpness`, `n_up_candidates`, `rejected_reason` |
| `fusion_particles.csv` / `not_fusion_particles.csv` | the same table split by call |
| `fusion_traces_long.csv` / `not_fusion_traces_long.csv` | every frame of every particle: `trace_raw`, `trace_backsub`, `time_s`, plus that particle's fusion call. This is the file downstream analysis should read |
| `events.json` | everything above plus the complete run configuration, the resolved window frames, the artifact frame lists, and the rejection-reason counts |
| `particle_finding_overlay_f####.png` | accepted (green) and rejected (red) particles on the averaged finding image, one per find frame; `_labels_` variants add particle indices |
| `sample_fused.png` / `sample_not_fused.png` | random example traces from each class, annotated with the windows and the detected step |
| `fusion_vs_not_fusion_traces.png` | the largest-jump particle of each class, side by side |
| `all_fusion_traces_0s_end.pdf` / `all_not_fusion_traces_0s_end.pdf` | every particle, one per page, vector graphics |

`events.json` embeds the full argument set, so a run is reproducible from its
own output.

## Known limitations

These are properties of the method, not bugs, and they matter most when
comparing two experimental conditions. None of them is quantified by the
toolkit; if a comparison depends on one, it has to be measured separately.

**1. Entry bias.** Particle finding uses `background + THRESHOLD` counts. A
treatment that makes particles dimmer pushes some below that floor, so they are
never found and never enter the analysis at all. The surviving particles in the
dim condition are its brightest ones. A useful check is to re-run at a lower
threshold and see how many extra particles appear in each condition.

**2. Detection-threshold bias — the important one.** A step is only called
fusion if it clears `max(min_fuse_jump, min_fuse_jump_ratio · pre)`. At the
default `min_fuse_jump_ratio = 0.5` that is a 50% rise. If a treatment
*attenuates* the fluorescence rise, the attenuated events do not appear as
small events — they do not appear at all, and the events that survive
necessarily look like the untreated ones. **"The two conditions have similar
jump sizes" is therefore not evidence that the treatment does nothing**, unless
the detection floor is low enough that attenuated events would have been kept.

Note also that `min_fuse_jump_ratio` is relative to each particle's own
pre-step level, so a condition whose particles rest brighter faces a higher
absolute bar. Two conditions run with identical settings can still be detected
at different effective strictness.

**3. The noise sigma is not robust, and it is self-contaminated.** `sigma` is
`np.std()` of the particle's own gradient over the whole window from
`baseline_start_frame` onward — which includes the fusion step itself. A large
step inflates the sigma that is then used to judge it, raising its own
amplitude bar and deflating its own `fuse_sharpness`. Bright, sharp events are
partly self-suppressed, and how much depends on the trace, so the effective
strictness varies between particles and between conditions.

**4. There is no QC gate here, deliberately.** The toolkit reports every
eligible particle and its rejection reason rather than dropping dim ones. If
you add a post-hoc SNR cut downstream, be aware that in this kind of experiment
such cuts commonly remove a large majority of detected events, preferentially
the dim ones — and "dim" may be exactly the effect under study.

**5. The per-frame background is global.** See stage 2 above. Fine for a step
within one trace; not fine for comparing brightness across the field.

**6. A fixed search window measures "fused within the window", not "fused".**
If a treatment *delays* fusion, a fixed window shows a reduced fusion fraction
at equal total fusion. Keep the window the same length and at the same offset
from the trigger for every movie compared, and check whether events are still
arriving at the window's end.

## Repository layout

```
fusion_trace_toolkit/
├── run_detection.py            entry point: all four stages
├── config_template.env         annotated configuration template
├── jobs/run_from_config.sh     runs one movie from a config
├── fusion_py/
│   ├── extract.py              TIFF loading, particle finding, trace extraction
│   ├── mobility.py             centroid-drift filter
│   ├── detect.py               two-pass fusion step detector
│   └── diagnostics.py          overlay, sample traces, per-particle PDFs
├── tests/test_detect_regression.py
└── requirements.txt
```

### About `tests/test_detect_regression.py`

This toolkit's detector was derived from a larger pipeline that also detected
intensity **down** steps. That machinery has been removed. The test pins the
removal: it runs the current detector and the original side by side on the same
real traces and requires every fusion-side field of every particle — plus the
synchronous-artifact frame set — to be identical.

It needs both the original module and the trace files from the development
checkout, so it does not run against this repository alone. It is included as a
record of how the removal was verified: 15,159 particles across 8 movies,
1,943 fusion events, no field differing.

## Provenance

Ported from a MATLAB implementation. The port is deliberately faithful in the
trace-extraction path — the background formula, the ROI summation and the ROI
sizing all reproduce the original's conventions, including the `(height)²`
pixel count noted above. The particle-finding path is simplified: the MATLAB
original additionally fits a 2D Gaussian per particle and re-thresholds the
cropped ROI using its background offset, which this port skips. Good-particle
counts therefore will not match the MATLAB output bitwise, while the extracted
traces will.
