#!/usr/bin/env bash
# PYTHON and URDF must point to the same environment and model used for training.
set -euo pipefail
cd "${SERPWORM_EVAL_SOURCE:-$(dirname "${BASH_SOURCE[0]}")/../../..}"
run=$(realpath -e "${1:?A/B run directory required}")
P=${PYTHON:-python}
: "${URDF:?set URDF to the validated six-segment CAD model}"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=${MAX_JOBS:-4} OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$run/evaluation"
exec 9>"$run/evaluation/launcher.lock"
flock -n 9 || { echo 'An evaluator already holds this run lock' >&2; exit 1; }
read -ra targets <<< "${AB_FORMAL_SAMPLES:-9830400 29491200 49152000}"
for target in "${targets[@]}"; do
  stage="$run/evaluation/samples_$target"
  mkdir -p "$stage"
  [[ ! -s "$stage/paired.json" ]] || continue
  mark="samples_$target.pt"
  until [[ -s "$run/A/checkpoints/$mark.sha256" && -s "$run/B/checkpoints/$mark.sha256" ]]; do
    if ! kill -0 "$(cat "$run/launcher.pid")" 2>/dev/null; then
      echo "Training launcher stopped before paired checkpoints at $target" >&2
      exit 1
    fi
    sleep 20
  done
  "$P" -u scripts/audit_v91_checkpoint_pair.py "$run" "$target" --out "$stage/checkpoints.tmp.json"
  mv "$stage/checkpoints.tmp.json" "$stage/checkpoints.json"
  for arm in A B; do
    ckpt="$run/$arm/checkpoints/$mark"
    (cd "$(dirname "$ckpt")"; sha256sum -c "$(basename "$ckpt").sha256")
    if [[ ! -f "$stage/$arm/finished" ]]; then
      mkdir -p "$stage/$arm"
      "$P" -u scripts/eval_six_v91_open_yaw.py "$ckpt" --out "$stage/$arm" --urdf "$URDF" \
        --device cuda --plate-solver fused_cuda --require-plate-solver --seed 907 |& tee -a "$stage/$arm/eval.log"
      touch "$stage/$arm/finished"
    fi
  done
  "$P" -u scripts/audit_v91_rollout_coverage.py "$run" "$target" --out "$stage/coverage.tmp.json"
  mv "$stage/coverage.tmp.json" "$stage/coverage.json"
  "$P" -u scripts/compare_v91_open_yaw.py "$stage/A" "$stage/B" --out "$stage/paired.tmp.json"
  mv "$stage/paired.tmp.json" "$stage/paired.json"
done
