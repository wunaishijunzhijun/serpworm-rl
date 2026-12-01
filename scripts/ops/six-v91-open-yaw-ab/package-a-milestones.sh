#!/usr/bin/env bash
# CPU-only metrics and videos from published evaluation traces.
set -euo pipefail
run=$(realpath -e "${1:?existing A/B run required}")
scripts=$(realpath -e "${2:?directory with the renderer and measurement scripts}")
P=${PYTHON:-python}
: "${FFMPEG:?path to the CPU video encoder}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$run/A-deliverables"
mkdir -p "$root"
export MPLCONFIGDIR="$root/matplotlib-cache"
exec 8>"$root/launcher.lock"
flock -n 8

wait_eval() {
  local result=$1 launcher=$2 state
  while [[ ! -s "$result/finished" ]]; do
    state=$(ps -p "$(cat "$launcher")" -o stat= || true)
    [[ $state && $state != Z* ]] || { echo "Evaluator stopped before $result"; exit 1; }
    sleep 30
  done
}

package() {
  local id=$1 input=$2 peer=${3:-} formal=${4:-} peer_formal=${5:-} track
  local out="$root/$id"
  mkdir -p "$out/videos"
  if [[ -s "$out/finished" ]]; then return; fi
  cp "$input/open_summary.json" "$out/source-A-summary.json"
  "$P" "$scripts/measure_v91_ground_motion.py" "$input" "$out/A-metrics"
  local options=(--single "A $id")
  if [[ -n "$peer" ]]; then
    cp "$peer/open_summary.json" "$out/source-B-summary.json"
    "$P" "$scripts/measure_v91_ground_motion.py" "$peer" "$out/B-metrics"
    options=(--peer "$peer")
  fi
  local tracks=(hard_70_wz+0.00 hard_100_wz+0.00 hard_130_wz+0.00
                hard_100_wz-0.02 hard_100_wz+0.02 hard_100_wz-0.10 hard_100_wz+0.10
                hard_profile_+1 hard_profile_-1)
  for track in "${tracks[@]}"; do
    if [[ -s "$out/videos/$track.mp4" ]]; then continue; fi
    "$P" "$scripts/render_v91_open_yaw_pair.py" "$input" "${options[@]}" \
      --track "$track" --out "$out/videos/$track.mp4" --ffmpeg "$FFMPEG"
  done
  if [[ -n "$formal" ]]; then
    options=(--single "A $id")
    if [[ -n "$peer_formal" ]]; then options=(--peer "$peer_formal"); fi
    for track in right_angle_L_duct right_angle_L_duct_R; do
      if [[ -s "$out/videos/$track.mp4" ]]; then continue; fi
      "$P" "$scripts/render_v91_open_yaw_pair.py" "$formal" "${options[@]}" \
        --group pipe_standard --track "$track" --out "$out/videos/$track.mp4" --ffmpeg "$FFMPEG"
    done
  fi
  (cd "$out"; sha256sum source-*-summary.json */ground_motion_*.{json,npz} videos/*.mp4 > evidence.sha256)
  printf 'ok\n' > "$out/finished"
}

read -ra rounds <<< "${AB_LONG_ROUNDS:-150 250 400 600}"
for round in "${rounds[@]}"; do
  id="r0$round"
  a="$run/A-long-validation/$id"
  wait_eval "$a" "$run/A-long-validation.pid"
  if (( round <= 250 )); then
    b="$run/B-long-paired/$id"
    wait_eval "$b" "$run/B-long-paired.pid"
    if (( round == 250 )); then
      formal="$run/evaluation/samples_49152000"
      package "$id" "$a" "$b" "$formal/A" "$formal/B"
    else
      package "$id" "$a" "$b"
    fi
  elif (( round == 600 )); then
    formal="$run/A-long-validation/r0600-formal-907"
    wait_eval "$formal" "$run/A-long-validation.pid"
    package "$id" "$a" '' "$formal"
  else
    package "$id" "$a"
  fi
done
held="$run/A-long-validation/r0600-heldout-floor-1707"
wait_eval "$held" "$run/A-heldout-floor.pid"
package r0600-heldout-floor-1707 "$held"
