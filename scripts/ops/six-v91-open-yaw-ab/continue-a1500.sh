#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
out=$(realpath -e "${1:?output directory required}")
anchor=$(realpath -e "${2:?A600 checkpoint required}")
P=${PYTHON:-python}
: "${URDF:?validated six-segment URDF required}"
export OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
exec 9>"$out/launcher.lock"
flock -n 9
(cd "$(dirname "$anchor")"; sha256sum -c "$(basename "$anchor").sha256")
resume=$anchor
[[ ! -s "$out/train/latest.pt" ]] || resume="$out/train/latest.pt"
previous=$("$P" - "$resume" <<'PY'
import sys, torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert c['arch']=='flexwm' and c['stage']==3 and c['action_size']==17
assert 600<=c['rollout']<=1500 and c['samples']==196608*c['rollout']
assert not c['reward']['open_yaw_tracking'] and c['optimizer']['state'] and c['wm_optimizer']['state']
assert c['metrics']['plate_solver_actual']=='fused_cuda' and c['metrics']['entropy_coef_actual']==.00048
assert all(bool(torch.isfinite(x).all()) for x in c['model'].values())
if c['rollout']>600:
    assert c['task']['open_fast_straight_fraction']==.5 and not c['task']['open_mid_turn_fraction']
print(c['rollout'])
PY
)
if (( previous<1500 )); then
  cmd=("$P" -u scripts/train_autonomous.py --device cuda --plate-solver fused_cuda --require-plate-solver
    --mechanical-urdf "$URDF" --arch flexwm --hardware-preset v9_needle_clutch --diverse-v8 --include-q-err
    --symmetry-aug --amp --envs 4096 --horizon 48 --target-samples 294912000 --entropy-schedule-samples 49152000
    --curriculum-samples-per-update 196608 --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20 --seed 7
    --eval-every 50 --rollouts "$((1500-previous))" --resume "$resume" --out "$out/train"
    --open-fast-straight-fraction 0.50)
  { printf '%s ' "$(date -Is)"; printf '%q ' "${cmd[@]}"; printf '\n'; } >> "$out/commands.log"
  if [[ -s "$out/train/progress.json" ]]; then
    cp -n "$out/train/progress.json" "$out/progress-before-resume-$previous.json"
  fi
  "${cmd[@]}" |& tee -a "$out/train.log"
fi
(cd "$out/train"; sha256sum ckpt_r1500.pt > ckpt_r1500.pt.sha256)
printf 'ok\n' > "$out/finished"
