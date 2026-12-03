#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
out="$(realpath -e "${1:?experiment directory}")"
anchor="$(realpath -e "${2:?A1200 checkpoint}")"
: "${URDF:?verified six-segment CAD required}"
P="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
exec 9>"$out/launcher.lock"
flock -n 9
echo "$$" > "$out/launcher.pid"
read -r window tau scale weight < <("$P" - "$anchor" "$out/calibration.json" "$URDF" <<'PY'
from pathlib import Path
import hashlib, json, sys, torch
anchor,cal,urdf=map(Path,sys.argv[1:])
assert hashlib.sha256(anchor.read_bytes()).hexdigest()=='5d763006148c6e3266e1d8cb145fdfa5b799b603990ccf312a1544c419a45c27'
assert hashlib.sha256(urdf.read_bytes()).hexdigest()=='9b4438b73013b114a323a699216fa3777e4db02a198ca73c96f1b42eeddf9d3b'
c=torch.load(anchor,map_location='cpu',weights_only=False)
assert (c['rollout'],c['samples'],c['stage'],c['arch'],c['action_size'],c['frame_size'])==(1200,235929600,3,'flexwm',17,77)
assert c['optimizer']['state'] and c['wm_optimizer']['state']
assert c['task']['open_fast_straight_fraction']==.5 and not c['task']['open_mid_turn_fraction'] and not c['reward']['open_yaw_tracking']
d=json.loads(cal.read_text())
assert 0.<d['weight']<=.20 and d['window_s']<=3.
print(*(d[k] for k in ('window_s','axis_tau_s','scale_m_s','weight')))
PY
)
check() {
    "$P" scripts/check_v91_direction_run.py "$out" "$@"
}
for arm in control direction; do
    dir="$out/$arm"
    if [[ -f "$dir/finished" ]]; then
        check "$arm" --complete
        continue
    fi
    if [[ -e "$dir/latest.pt" ]]; then
        echo "Incomplete arm requires explicit verified resume; refusing to mix histories: $dir" >&2
        exit 1
    fi
    mkdir -p "$dir"
    printf '%s\n' "$arm" > "$out/active-arm"
    arm_weight=0; [[ "$arm" != direction ]] || arm_weight="$weight"
    cmd=("$P" -u scripts/train_autonomous.py --device cuda --plate-solver fused_cuda --require-plate-solver
        --mechanical-urdf "$URDF" --arch flexwm --hardware-preset v9_needle_clutch --diverse-v8 --include-q-err
        --symmetry-aug --amp --envs 4096 --horizon 48 --target-samples 245760000
        --entropy-schedule-samples 49152000 --curriculum-samples-per-update 196608
        --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20 --seed 7
        --eval-every 25 --rollouts 50 --resume "$anchor" --out "$dir" --open-fast-straight-fraction .5
        --ground-direction-window-s "$window" --ground-direction-axis-tau-s "$tau"
        --ground-direction-scale-m-s "$scale" --ground-direction-weight "$arm_weight"
        --verify-ground-direction-first-rollout)
    { printf '%s ' "$(date -Is)"; printf '%q ' "${cmd[@]}"; printf '\n'; } >> "$dir/command.log"
    "${cmd[@]}" |& tee -a "$dir/train.log"
    check "$arm" --complete
    printf 'ok\n' > "$dir/finished"
done
printf 'complete\n' > "$out/active-arm"
printf 'ok\n' > "$out/training.finished"
