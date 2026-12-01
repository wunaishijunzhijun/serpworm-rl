#!/usr/bin/env bash
# Usage: PYTHON=/path/to/venv/bin/python URDF=/path/to/model.urdf run.sh RUN_DIR [SEED] [ENVS]
# Set AB_TRAIN_ARM=A or B to run only that arm without changing experiment identity.
set -euo pipefail
cd "${AB_TRAIN_SOURCE_DIR:-$(dirname "${BASH_SOURCE[0]}")/../../..}"
source_dir=$(pwd)
case ${AB_TRAIN_ARM:-both} in
  both) arms=(A B) ;;
  A|B) arms=("$AB_TRAIN_ARM") ;;
  *) echo 'AB_TRAIN_ARM must be A, B or both' >&2; exit 1 ;;
esac
P=${PYTHON:-python}
seed=${2:-7}
envs=${3:-4096}
horizon=48
batch=$((envs * horizon))
final=49152000
checkpoints=(9830400 29491200 "$final")
run=$(realpath -m "${1:?run directory required}")
: "${URDF:?set URDF to the validated six-segment CAD model}"
URDF=$(realpath "$URDF")
mkdir -p "$run"
exec 9>"$run/launcher.lock"
flock -n 9 || { echo 'An A/B launcher for this seed is already running' >&2; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=${MAX_JOBS:-4} OMP_NUM_THREADS=1
printf '%s  %s\n' '9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b' "$URDF" | sha256sum -c -
for target in "${checkpoints[@]}"; do
  (( target % batch == 0 )) || { echo "Sample milestone $target is not divisible by $batch" >&2; exit 1; }
done
common=(--mechanical-urdf "$URDF" --device cuda --plate-solver fused_cuda --require-plate-solver
  --arch flexwm --hardware-preset v9_needle_clutch --diverse-v8 --include-q-err --symmetry-aug --amp
  --envs "$envs" --horizon "$horizon" --target-samples "$final" --curriculum-samples-per-update 196608
  --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20 --seed "$seed" --eval-every 0)
# Keep launch metadata identical on resume. Changes need a distinct run directory.
identity=$(printf '%s\n' "$source_dir" "$P" "${common[@]}")
if [[ -e "$run/identity.txt" && $(cat "$run/identity.txt") != "$identity" ]]; then
  echo 'Experiment identity changed; use a fresh run directory' >&2; exit 1
fi
printf '%s\n' "$identity" > "$run/identity.txt"

for target in "${checkpoints[@]}"; do
  for arm in "${arms[@]}"; do
    d="$run/$arm"
    mkdir -p "$d/train" "$d/checkpoints"
    mark="$d/checkpoints/samples_$target.pt"
    [[ -s "$mark" ]] && continue
    extra=()
    [[ $arm == A ]] || extra+=(--open-yaw-tracking)
    latest="$d/train/latest.pt"
    previous=0
    if [[ -f "$latest" ]]; then
      previous=$("$P" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert (c["arch"]=="flexwm" and bool(c["reward"]["open_yaw_tracking"])==(sys.argv[2]=="B") and c["optimizer"] and c["wm_optimizer"]); print(c["samples"])' "$latest" "$arm")
      extra+=(--resume "$latest")
      if [[ -f "$d/train/progress.json" ]]; then
        cp -n "$d/train/progress.json" "$d/progress_before_resume_$previous.json"
      fi
    fi
    (( previous <= target && (target - previous) % batch == 0 )) || { echo "Unexpected checkpoint at $previous for $target" >&2; exit 1; }
    steps=$(( (target - previous) / batch ))
    if (( steps > 0 )); then
      cmd=("$P" -u scripts/train_autonomous.py "${common[@]}" "${extra[@]}" --rollouts "$steps" --out "$d/train")
      { printf '%s ' "$(date -Is)"; printf '%q ' "${cmd[@]}"; printf '\n'; } >> "$d/commands.log"
      "${cmd[@]}" |& tee -a "$d/train.log"
    fi
    "$P" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert c["samples"]==int(sys.argv[2]) and c["metrics"]["plate_solver_actual"]=="fused_cuda"' "$latest" "$target"
    cp "$latest" "$mark.tmp"
    mv "$mark.tmp" "$mark"
    (cd "$d/checkpoints"; sha256sum "$(basename "$mark")" > "$(basename "$mark").sha256")
  done
  if [[ -s "$run/A/checkpoints/samples_$target.pt.sha256" && -s "$run/B/checkpoints/samples_$target.pt.sha256" ]]; then
    grep -Fxq "$target" "$run/paired_milestones.txt" 2>/dev/null || printf '%s\n' "$target" >> "$run/paired_milestones.txt"
  fi
done
