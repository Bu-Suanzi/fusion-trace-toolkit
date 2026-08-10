#!/usr/bin/env bash
# Run fusion + trace detection on one movie, from a .env config.
#
#     bash jobs/run_from_config.sh my_sample.env
#
# Every field is read from the config; see config_template.env for what each
# one means and which units it is in.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash jobs/run_from_config.sh <config.env>" >&2
  exit 2
fi

CONFIG="$1"
if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/matplotlib-${USER:-user}}"
mkdir -p "$MPLCONFIGDIR"

# shellcheck disable=SC1090
source "$CONFIG"

require_var() {
  local name="$1"
  local value="${!name:-}"
  if [[ -z "$value" ]]; then
    echo "Missing required config value: $name" >&2
    exit 2
  fi
}

add_optional_arg() {
  local flag="$1"
  local value="$2"
  if [[ -n "$value" ]]; then
    cmd+=("$flag" "$value")
  fi
}

require_var SAMPLE_ID
require_var RAW_TIF
require_var DT
require_var PH_DROP
require_var FIND_FRAME
require_var THRESHOLD
require_var BASELINE_START_FRAME

if [[ ! -f "$RAW_TIF" ]]; then
  echo "Movie not found: $RAW_TIF" >&2
  exit 2
fi

if [[ -n "${OUT_DIR:-}" ]]; then
  OUT="$OUT_DIR"
else
  OUT="outputs/${SAMPLE_ID}_$(date +%Y%m%d_%H%M%S)"
fi

cmd=(
  python run_detection.py
  --tif "$RAW_TIF"
  --out "$OUT"
  --dt "$DT"
  --ph-drop "$PH_DROP"
  --find-frame "$FIND_FRAME"
  --threshold "$THRESHOLD"
  --find-avg "$FIND_AVG"
  --min-part "$MIN_PART"
  --max-part "$MAX_PART"
  --max-ecc "$MAX_ECC"
  --min-roi "$MIN_ROI"
  --merge-distance-px "$MERGE_DISTANCE_PX"
  --baseline-start-frame "$BASELINE_START_FRAME"
  --max-excursion-px "$MAX_EXCURSION_PX"
  --mobility-windows "$MOBILITY_WINDOWS"
  --mobility-min-locatable-intensity-ratio "$MOBILITY_MIN_LOCATABLE_INTENSITY_RATIO"
  --smooth-window "$SMOOTH_WINDOW"
  --k-up "$K_UP"
  --clip-end-frames "$CLIP_END_FRAMES"
  --plateau-half-window "$PLATEAU_HALF_WINDOW"
  --min-gap-s "$MIN_GAP_S"
  --min-fuse-jump "$MIN_FUSE_JUMP"
  --min-fuse-jump-ratio "$MIN_FUSE_JUMP_RATIO"
  --min-fuse-sharpness "$MIN_FUSE_SHARPNESS"
  --sync-artifact-threshold "$SYNC_ARTIFACT_THRESHOLD"
  --sync-artifact-window "$SYNC_ARTIFACT_WINDOW"
  --global-artifact-k "$GLOBAL_ARTIFACT_K"
  --global-artifact-window "$GLOBAL_ARTIFACT_WINDOW"
  --global-artifact-source "$GLOBAL_ARTIFACT_SOURCE"
  --n-sample-traces "$N_SAMPLE_TRACES"
  --sample-seed "$SAMPLE_SEED"
  --all-traces-fuse-zoom-radius-s "$ALL_TRACES_FUSE_ZOOM_RADIUS_S"
)

add_optional_arg "--fuse-search-start-frame" "${FUSE_SEARCH_START_FRAME:-}"
add_optional_arg "--fuse-search-end-frame" "${FUSE_SEARCH_END_FRAME:-}"
add_optional_arg "--max-roi" "${MAX_ROI:-}"
add_optional_arg "--manual-artifact-frames" "${MANUAL_ARTIFACT_FRAMES:-}"
add_optional_arg "--frame-limit" "${FRAME_LIMIT:-}"

if [[ "${RENDER_ALL_TRACES_PDF:-true}" == "true" ]]; then
  cmd+=(--render-all-traces-pdf)
else
  cmd+=(--no-render-all-traces-pdf)
fi

printf 'Running command:\n'
printf ' %q' "${cmd[@]}"
printf '\n\n'

"${cmd[@]}"
