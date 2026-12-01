#!/usr/bin/env bash
# Use the exact long A evaluator and lane layout for the two paired B milestones.
set -euo pipefail
cd "${SERPWORM_EVAL_SOURCE:-$(dirname "${BASH_SOURCE[0]}")/../../..}"
run=$(realpath -e "${1:?existing A/B run required}")
P=${PYTHON:-python}
: "${URDF:?point URDF at the validated model}"
export OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
root="$run/B-long-paired"
mkdir -p "$root"
exec 8>"$root/launcher.lock"
flock -n 8

read -ra rounds <<< "${AB_PAIRED_LONG_ROUNDS:-150 250}"
for round in "${rounds[@]}"; do
  stage="r0$round"
  while [[ ! -s "$run/A-long-validation/$stage/finished" ]]; do
    state=$(ps -p "$(cat "$run/A-long-validation.pid")" -o stat= || true)
    [[ $state && $state != Z* ]] || { echo "A long evaluator stopped before $stage"; exit 1; }
    sleep 30
  done
  samples=$(( round*196608 ))
  model="$run/B/checkpoints/samples_$samples.pt"
  dest="$root/$stage"
  if [[ -s "$dest/finished" ]]; then continue; fi
  (cd "$(dirname "$model")"; sha256sum -c "$(basename "$model").sha256")
  mkdir -p "$dest"
  "$P" -u scripts/eval_six_v91_open_yaw.py "$model" --out "$dest" --urdf "$URDF" \
    --device cuda --plate-solver fused_cuda --require-plate-solver --seed 907 --long-diagnostic --long-dynamic |& tee -a "$dest/eval.log"
  sha256sum "$model" > "$dest/model.sha256"
  printf 'ok\n' > "$dest/finished"
done
