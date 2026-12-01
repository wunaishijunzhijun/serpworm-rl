#!/usr/bin/env bash
# Keep A250's finished exploration schedule while training from A250 to A600.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
run=$(realpath -e "${1:?existing A/B run required}")
P=${PYTHON:-python}
: "${URDF:?point URDF at the validated model}"
export OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
extension="$run/A-extended"
mkdir -p "$extension"
exec 8>"$extension/extension.lock"
flock -n 8
anchor="$run/A/checkpoints/samples_49152000.pt"
until [[ -s "$anchor.sha256" ]]; do
  state=$(ps -p "$(cat "$run/launcher.pid")" -o stat= || true)
  [[ $state && $state != Z* ]] || { echo 'A catchup ended before saving the A250 marker'; exit 1; }
  sleep 20
done
exec 9>"$run/launcher.lock"
flock -w 60 9
(cd "$(dirname "$anchor")"; sha256sum -c "$(basename "$anchor").sha256")
cp -n "$run/A/train/config.json" "$extension/config-r0250.json"
resume=$anchor
if [[ -s "$extension/train/latest.pt" ]]; then
  resume="$extension/train/latest.pt"
  if [[ -s "$extension/train/progress.json" ]]; then
    cp -n "$extension/train/progress.json" "$extension/progress-before-resume-$(date +%s).json"
  fi
fi
previous=$("$P" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert c["samples"]==196608*c["rollout"] and 250<=c["rollout"]<=600 and c["stage"]==3 and c["arch"]=="flexwm" and c["action_size"]==17 and not c["reward"]["open_yaw_tracking"] and c["optimizer"]["state"] and c["wm_optimizer"]["state"]; assert all(bool(torch.isfinite(v).all()) for v in c["model"].values()); print(c["rollout"])' "$resume")
if (( previous < 600 )); then
  cmd=("$P" -u scripts/train_autonomous.py --mechanical-urdf "$URDF" --device cuda --plate-solver fused_cuda --require-plate-solver
    --arch flexwm --hardware-preset v9_needle_clutch --diverse-v8 --include-q-err --symmetry-aug --amp
    --envs 4096 --horizon 48 --target-samples 117964800 --entropy-schedule-samples 49152000
    --curriculum-samples-per-update 196608 --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20 --seed 7
    --eval-every 200 --rollouts "$((600 - previous))" --resume "$resume" --out "$extension/train")
  { printf '%s ' "$(date -Is)"; printf '%q ' "${cmd[@]}"; printf '\n'; } >> "$extension/commands.log"
  "${cmd[@]}" |& tee -a "$extension/train.log"
fi
for round in 400 600; do
  path="$extension/train/ckpt_r0$round.pt"
  "$P" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert c["rollout"]==int(sys.argv[2]) and c["samples"]==c["rollout"]*196608 and c["metrics"]["plate_solver_actual"]=="fused_cuda" and c["metrics"]["entropy_coef_actual"]==.16*.003' "$path" "$round"
  (cd "$(dirname "$path")"; sha256sum "$(basename "$path")" > "$(basename "$path").sha256")
done
