#!/usr/bin/env bash
set -euo pipefail
cd "${SERPWORM_EVAL_SOURCE:-$(dirname "${BASH_SOURCE[0]}")/../../..}"
formal_source=$(realpath -e "${SERPWORM_FORMAL_EVAL_SOURCE:-$PWD}")
run=$(realpath -e "${1:?existing A/B run required}")
P=${PYTHON:-python}
: "${URDF:?point URDF at the validated model}"
export OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
root="$run/A-long-validation"
mkdir -p "$root"
exec 8>"$root/launcher.lock"
flock -n 8

wait_train() {
  local file=$1 pid_file=$2 state
  until [[ -s "$file" ]]; do
    state=$(ps -p "$(cat "$pid_file")" -o stat= || true)
    [[ $state && $state != Z* ]] || { echo "Trainer exited before $file"; exit 1; }
    sleep 20
  done
}
run_video_cases() {
  local model=$1 name=$2 seed=$3
  local dest="$root/$name"
  mkdir -p "$dest"
  if [[ ! -s "$dest/finished" ]]; then
    "$P" -u scripts/eval_six_v91_open_yaw.py "$model" --out "$dest" --urdf "$URDF" \
      --device cuda --plate-solver fused_cuda --require-plate-solver --seed "$seed" --long-diagnostic --long-dynamic |& tee -a "$dest/eval.log"
    sha256sum "$model" > "$dest/model.sha256"
    printf 'ok\n' > "$dest/finished"
  fi
}
read -ra rounds <<< "${AB_LONG_ROUNDS:-150 250 400 600}"
for round in "${rounds[@]}"; do
  if (( round <= 250 )); then
    samples=$(( round*196608 ))
    model="$run/A/checkpoints/samples_$samples.pt"
    wait_train "$model.sha256" "$run/launcher.pid"
    (cd "$(dirname "$model")"; sha256sum -c "$(basename "$model").sha256")
    # Avoid two replay jobs contending with training at the same milestone.
    until [[ -s "$run/evaluation/samples_$samples/paired.json" ]]; do
      state=$(ps -p "$(cat "$run/evaluation/launcher.pid")" -o stat= || true)
      [[ $state && $state != Z* ]] || break
      sleep 30
    done
  else
    model="$run/A-extended/train/ckpt_r0$round.pt"
    wait_train "$model" "$run/extension.pid"
  fi
  "$P" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert c["rollout"]==int(sys.argv[2]) and c["samples"]==196608*c["rollout"] and c["metrics"]["plate_solver_actual"]=="fused_cuda" and not c["reward"]["open_yaw_tracking"]' "$model" "$round"
  run_video_cases "$model" "r0$round" 907
  if (( round == 600 )); then
    for seed in 907 1707; do
      dest="$root/r0600-formal-$seed"
      mkdir -p "$dest"
      if [[ ! -s "$dest/finished" ]]; then
        (cd "$formal_source"; export PYTHONPATH="$formal_source/src";
         "$P" -u scripts/eval_six_v91_open_yaw.py "$model" --out "$dest" --urdf "$URDF" \
           --device cuda --plate-solver fused_cuda --require-plate-solver --seed "$seed") |& tee -a "$dest/eval.log"
        printf 'ok\n' > "$dest/finished"
      fi
    done
    run_video_cases "$model" r0600-heldout 1707
  fi
done
