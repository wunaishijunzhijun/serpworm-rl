#!/usr/bin/env bash
# Read only immutable milestones; never pause or control the trainer.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
run=$(realpath -e "${1:?run directory required}")
P=${PYTHON:-python}
: "${URDF:?set URDF to the validated model}"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=${MAX_JOBS:-4} OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
diag="$run/long-diagnostic"
mkdir -p "$diag"
exec 9>"$diag/launcher.lock"
flock -n 9 || { echo 'A diagnostic already monitors this run' >&2; exit 1; }

live() {
  local p state
  p=$(cat "$1") || return 1
  state=$(ps -p "$p" -o stat=) || return 1
  [[ $state && $state != Z* ]]
}

replay() {
  local arm=$1 samples=$2 ckpt out
  ckpt="$run/$arm/checkpoints/samples_$samples.pt"
  out="$diag/samples_$samples/$arm"
  [[ ! -f "$out/finished" ]] || return 0
  (cd "$(dirname "$ckpt")"; sha256sum -c "$(basename "$ckpt").sha256")
  mkdir -p "$out"
  "$P" -u scripts/eval_six_v91_open_yaw.py "$ckpt" --out "$out" --urdf "$URDF" --seed 907 \
    --device cuda --plate-solver fused_cuda --require-plate-solver --long-diagnostic |& tee "$out/eval.log"
  touch "$out/finished"
}

for target in 9830400 29491200 49152000; do
  until [[ -s "$run/B/checkpoints/samples_$target.pt.sha256" ]]; do
    live "$run/launcher.pid" || { echo "B training stopped before $target" >&2; exit 1; }
    sleep 20
  done
  # Let the existing formal paired eval finish first when that pair exists.
  if [[ -s "$run/A/checkpoints/samples_$target.pt.sha256" ]]; then
    until [[ -s "$run/evaluation/samples_$target/paired.json" ]]; do
      live "$run/evaluation/launcher.pid" || break
      sleep 20
    done
  fi
  if [[ $target == 9830400 ]]; then replay A "$target"; fi
  replay B "$target"
  "$P" scripts/report_v91_long_diagnostic.py "$diag"
done
