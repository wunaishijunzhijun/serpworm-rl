#!/usr/bin/env bash
set -euo pipefail
cd /root/shared-nvme/serpworm-six-fused-cuda
export PYTHONPATH="$PWD/src"
export SERPWORM_CUDA_CACHE="$PWD/.cuda-cache"
export TORCH_CUDA_ARCH_LIST=12.0
ulimit -c 0

P=/root/shared-nvme/serpworm-5090-setup/venv/bin/python
U=mechanical/worm_robot_20261125/urdf/worm_robot_local.urdf
B=runs/v8_six_fused_47185920
source "$B/profile.env"
target="${target_samples:-47185920}"
horizon=48
original_update=196608
batch=$((envs * horizon))

exec 9>"$B/run.lock"
flock -n 9 || { echo 'This training job already has a launcher'; exit 1; }
echo "$$" > "$B/launcher.pid"
sha256sum --quiet -c "$B/source_manifest.sha256"
if [[ ! -s "$B/deadline_epoch" ]]; then
    echo "$(( $(date +%s) + max_wall_seconds ))" > "$B/deadline_epoch"
fi

latest="$B/train/latest.pt"
retries_without_progress=0
sigbus_from_samples=-1
while :; do
    completed=0
    resume=()
    if [[ -s "$latest" ]]; then
        completed=$("$P" - "$latest" <<'PY'
import sys
import torch
p = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert p["schema"] == "serpworm_autonomous_v8"
assert (p["frame_size"],p["history_len"],p["action_size"]) == (77,16,17)
assert p["optimizer"]["state"]
print(p["samples"])
PY
)
        resume=(--resume "$latest")
        if [[ -s "$B/train/progress.json" ]]; then
            cp "$B/train/progress.json" "$B/progress_before_resume_$(date +%s).json"
        fi
    fi
    if (( sigbus_from_samples >= 0 )); then
        if (( completed > sigbus_from_samples )); then
            retries_without_progress=0
        else
            retries_without_progress=$((retries_without_progress+1))
            if (( retries_without_progress > 2 )); then
                echo 'SIGBUS retry limit reached without a newer complete checkpoint.'
                exit 135
            fi
        fi
        sigbus_from_samples=-1
    fi
    if (( completed >= target )); then
        echo "Reached $completed environment steps"
        exit 0
    fi
    steps_left=$((target - completed))
    if (( steps_left % batch != 0 )); then
        echo "Remaining $steps_left samples cannot be collected in batches of $batch"
        exit 1
    fi
    seconds_left=$(( $(cat "$B/deadline_epoch") - $(date +%s) ))
    if (( seconds_left <= 0 )); then
        echo 'Reached the runtime limit. Checkpoints remain available.'
        exit 124
    fi
    cmd=("$P" -u scripts/train_autonomous.py --mechanical-urdf "$U" --device cuda
        --plate-solver fused_cuda --require-plate-solver --diverse-v8 --include-q-err --symmetry-aug --amp
        --envs "$envs" --horizon "$horizon" --rollouts "$((steps_left / batch))"
        --target-samples "$target" --curriculum-samples-per-update "$original_update"
        --stage2-rollout 30 --stage3-rollout 115 --dr-ramp-rollouts 20
        --seed 7 --eval-every 25 --out "$B/train" "${resume[@]}")
    date -Iseconds | tee -a "$B/commands.log"
    printf '%q ' "${cmd[@]}" | tee -a "$B/commands.log"
    printf '\n' | tee -a "$B/commands.log"
    result=0
    timeout --kill-after=20s "${seconds_left}s" "${cmd[@]}" || result=$?
    printf '%s %s\n' "$(date -Iseconds)" "$result" >> "$B/exits.log"
    if (( result == 135 )) && [[ -s "$latest" ]]; then
        echo 'SIGBUS detected. Checking checkpoint progress before retry.'
        sigbus_from_samples=$completed
        sleep 10
    else
        exit "$result"
    fi
done
