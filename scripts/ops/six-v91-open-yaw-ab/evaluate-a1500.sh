#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
out=$(realpath -e "${1:?A1500 run directory required}")
anchor=$(realpath -e "${2:?A600 checkpoint required}")
P=${PYTHON:-python}
: "${URDF:?validated six-segment URDF required}"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0
final="$out/train/ckpt_r1500.pt"
root="$out/final-evaluation"
mkdir -p "$root"
exec 9>"$root/launcher.lock"
flock -n 9

while [[ ! -s "$out/finished" ]]; do sleep 120; done
# The training launcher writes its final hash before releasing this lock.
flock -s "$out/launcher.lock" true
for model in "$anchor" "$final"; do
  (cd "$(dirname "$model")"; sha256sum -c "$(basename "$model").sha256")
done
"$P" - "$anchor" "$final" <<'PY'
import sys
import torch
for path, update in zip(sys.argv[1:], (600, 1500)):
    model = torch.load(path, map_location='cpu', weights_only=False)
    assert model['rollout'] == update and model['samples'] == update * 196608
    assert model['stage'] == 3 and model['action_size'] == 17 and model['arch'] == 'flexwm'
    assert model['metrics']['plate_solver_actual'] == 'fused_cuda'
    assert not model['reward']['open_yaw_tracking']
    assert model['optimizer']['state'] and model['wm_optimizer']['state']
    assert all(bool(torch.isfinite(value).all()) for value in model['model'].values())
PY
sha256sum "$anchor" "$final" "$URDF" scripts/eval_six_v91_open_yaw.py > "$root/inputs.sha256"

run() {
  local model=$1 label=$2 seed=$3
  shift 3
  local dest="$root/$label-$seed"
  [[ ! -s "$dest/finished" ]] || return 0
  mkdir -p "$dest"
  "$P" -u scripts/eval_six_v91_open_yaw.py "$model" --out "$dest" --seed "$seed" \
    --urdf "$URDF" --device cuda --plate-solver fused_cuda --require-plate-solver --archive-raw "$@" |& tee "$dest/eval.log"
  if [[ "$label" != *-formal ]]; then
    "$P" scripts/measure_v91_ground_motion.py "$dest" "$dest"
  fi
  printf 'ok\n' > "$dest/finished"
}

for spec in A600 A1500; do
  if [[ $spec == A600 ]]; then model=$anchor; else model=$final; fi
  run "$model" "$spec-formal" 907
  for seed in 907 1707 2707; do
    floor=()
    if ((seed != 907)); then floor+=(--holdout-floor); fi
    run "$model" "$spec-long" "$seed" --long-diagnostic --long-dynamic "${floor[@]}"
    run "$model" "$spec-speed" "$seed" --long-diagnostic --speed-step "${floor[@]}"
  done
done
printf 'ok\n' > "$root/finished"
