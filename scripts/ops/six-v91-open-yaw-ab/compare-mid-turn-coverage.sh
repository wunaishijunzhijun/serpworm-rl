#!/usr/bin/env bash
# Isolated and sample-matched A600 continuation with one nonzero command distribution change.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
out=$(realpath -e "${1:?output directory required}")
anchor=$(realpath -e "${2:?verified A600 checkpoint required}")
P=${PYTHON:-python}
: "${URDF:?point at the validated six-segment URDF}"
export TORCH_CUDA_ARCH_LIST=12.0 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src"
exec 9>"$out/launcher.lock"
flock -n 9
(cd "$(dirname "$anchor")"; sha256sum -c "$(basename "$anchor").sha256")

for arm in control mid-turn; do
  mkdir -p "$out/$arm"
  fraction=0.0
  if [[ "$arm" == mid-turn ]]; then fraction=0.50; fi
  resume=$anchor
  if [[ -s "$out/$arm/train/latest.pt" ]]; then resume="$out/$arm/train/latest.pt"; fi
  previous=$("$P" - "$resume" "$fraction" <<'PY'
import math,sys,torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert c['arch']=='flexwm' and c['action_size']==17 and c['stage']==3
assert c['samples']==196608*c['rollout'] and 600<=c['rollout']<=650
assert not c['reward']['open_yaw_tracking'] and c['optimizer']['state'] and c['wm_optimizer']['state']
assert c['metrics']['plate_solver_actual']=='fused_cuda' and math.isfinite(c['metrics']['mean_reward'])
assert all(bool(torch.isfinite(x).all()) for x in c['model'].values())
if c['rollout']>600: assert c['task']['open_mid_turn_fraction']==float(sys.argv[2])
print(c['rollout'])
PY
)
  if (( previous < 650 )); then
    cmd=("$P" -u scripts/train_autonomous.py --device cuda --plate-solver fused_cuda --require-plate-solver
      --mechanical-urdf "$URDF" --arch flexwm --hardware-preset v9_needle_clutch --diverse-v8 --include-q-err
      --symmetry-aug --amp --envs 4096 --horizon 48 --target-samples 127795200 --entropy-schedule-samples 49152000
      --curriculum-samples-per-update 196608 --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20 --seed 7
      --eval-every 25 --rollouts "$((650-previous))" --resume "$resume" --out "$out/$arm/train"
      --open-mid-turn-fraction "$fraction")
    { printf '%s ' "$(date -Is)"; printf '%q ' "${cmd[@]}"; printf '\n'; } >> "$out/$arm/commands.log"
    "${cmd[@]}" |& tee -a "$out/$arm/train.log"
  fi
  for round in 625 650; do
    (cd "$out/$arm/train"; file="ckpt_r0$round.pt"; test -s "$file"; sha256sum "$file" > "$file.sha256")
  done
done

for round in 625 650; do
  seeds=(907)
  if (( round==650 )); then seeds+=(1707 3707); fi
  for seed in "${seeds[@]}"; do
    extra=()
    if (( seed!=907 )); then extra+=(--holdout-floor); fi
    for arm in control mid-turn; do
      path="$out/$arm/train/ckpt_r0$round.pt"
      dest="$out/evaluation/r0$round/$seed/$arm"
      if [[ -s "$dest/finished" ]]; then continue; fi
      (cd "$(dirname "$path")"; sha256sum -c "$(basename "$path").sha256")
      "$P" -u scripts/eval_six_v91_open_yaw.py "$path" --out "$dest" --urdf "$URDF" --device cuda \
        --plate-solver fused_cuda --require-plate-solver --seed "$seed" --long-diagnostic --long-dynamic "${extra[@]}"
      "$P" scripts/measure_v91_ground_motion.py "$dest" "$dest"
      printf 'ok\n' > "$dest/finished"
    done
  done
done
printf 'ok\n' > "$out/finished"
