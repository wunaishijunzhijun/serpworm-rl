#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
run=$(realpath -e "${1:?A1500 run directory required}")
baseline=$(realpath -e "${2:?A600 training directory required}")
P=${PYTHON:-python}
: "${FFMPEG:?path to the CPU video encoder}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
eval_root="$run/final-evaluation"
out="$run/deliverables"
mkdir -p "$out"/{weights,training,videos,tables}
exec 9>"$out/launcher.lock"
flock -n 9
[[ ! -s "$out/finished" ]] || exit 0

until [[ -s "$eval_root/finished" ]]; do
  state=$(ps -p "$(cat "$run/final-eval.pid")" -o stat= || true)
  [[ $state && $state != Z* ]] || { echo "Evaluation process exited before its completion marker"; exit 1; }
  sleep 120
done
flock -s "$eval_root/launcher.lock" true
sha256sum -c "$eval_root/inputs.sha256"
"$P" scripts/report_v91_a1500.py "$eval_root" "$out/tables"

render() {
  local suite=$1 group=$2 track=$3 name=$4
  [[ ! -s "$out/videos/$name.mp4" ]] || return 0
  "$P" scripts/render_v91_open_yaw_pair.py "$eval_root/A600-$suite-907" \
    --compare-checkpoints "$eval_root/A1500-$suite-907" --group "$group" \
    --track "$track" --out "$out/videos/$name.mp4" --ffmpeg "$FFMPEG"
}
render speed open hard_100_130_100 sustained-130
render long open hard_100_wz+0.00 straight-100
render long open hard_profile_+1 turn-reverse-center-stop
render formal pipe_standard triple_wave_long three-wave

cp "$baseline/ckpt_r0600.pt" "$run/train/ckpt_r1500.pt" "$out/weights/"
cp "$baseline/config.json" "$out/training/A600-config.json"
cp "$run/train/config.json" "$out/training/A1500-config.json"
cp "$run/train/progress.json" "$run/train.log" "$run/launcher.log" "$run/commands.log" \
  "$run/watch-15m.jsonl" "$run/source_commit.txt" "$eval_root/inputs.sha256" "$out/training/"
for log in "$run"/progress-before-resume-*.json; do
  [[ ! -f "$log" ]] || cp "$log" "$out/training/"
done
"$P" - "$out/training" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
def differences(before, after):
    return {k: {'A600': before.get(k), 'A1500': after.get(k)}
            for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)}

before, after = (json.loads((folder / f'{name}-config.json').read_text()) for name in ('A600','A1500'))
for key in ('hardware', 'reward', 'dr', 'wm_config', 'action_size'):
    assert before[key] == after[key], key
delta = differences(before, after)
for section in ('task', 'train'):
    delta[section] = differences(before[section], after[section])
(folder / 'config-difference.json').write_text(json.dumps(delta, indent=2, allow_nan=False) + '\n')
PY
(cd "$out"; sha256sum weights/*.pt training/* videos/*.mp4 tables/*.csv > evidence.sha256)
printf 'ok\n' > "$out/finished"
