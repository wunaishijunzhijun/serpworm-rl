#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root="$(realpath -e "${1:?experiment directory}")"
anchor="$(realpath -e "${2:?frozen A1200 checkpoint}")"
control="$(realpath -e "${3:?reused A1250 checkpoint}")"
: "${URDF:?verified six-segment URDF required}"
: "${FFMPEG:?ffmpeg executable required}"
P="${PYTHON:-python}"
stage="$root/paired-1300-2200"
exec 9>"$root/extension-driver.lock"
flock -n 9

# Bind the decision to the reviewed physical metrics as well as the exact model.
"$P" - "$root" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

root = Path(sys.argv[1])
review = root / 'evaluation-r1300'
assert (review / 'metrics.finished').is_file()
decision = json.loads((review / 'extension.json').read_text())
assert decision['proceed'] is True and decision['rollout'] == 1300
for key, artifact in (('comparison_sha256', review / 'comparison.json'),
                      ('checkpoint_sha256', root / 'paired-1250-1300' / 'ckpt_r1300.pt')):
    assert decision[key] == hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact
PY

pid=''
if [[ ! -s "$stage/finished.json" ]]; then
    "$P" -u scripts/train_v91_straight_pairs.py --out "$root" --anchor "$anchor" --control1250 "$control" \
        --urdf "$URDF" --source d403758+1c1d76b --extend >> "$root/extension-train.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$root/extension-train.pid"
fi

checkpoint_ready() {
    [[ -s "$stage/ckpt_r$1.pt" && -s "$stage/progress.json" ]] || return 1
    "$P" -c 'import json, sys; sys.exit(int(json.load(open(sys.argv[1]))["latest"]["rollout"] < int(sys.argv[2])))' \
        "$stage/progress.json" "$1"
}

failed=0
for milestone in 1450 1700 1950 2200; do
    out="$root/evaluation-r$milestone"
    [[ ! -s "$out/evaluation.finished" ]] || continue
    while ! checkpoint_ready "$milestone"; do
        state=''
        if [[ -n "$pid" ]]; then
            state="$(ps -p "$pid" -o stat= | grep -Ev '^[[:space:]]*Z' || true)"
        fi
        if [[ -z "$state" ]]; then
            if [[ -n "$pid" ]]; then wait "$pid" || true; fi
            printf 'Missing completed checkpoint for A%s; see extension-train.log\n' "$milestone" >&2
            exit 1
        fi
        sleep 15
    done
    mkdir -p "$out"
    if ! bash scripts/ops/six-v91-open-yaw-ab/evaluate-straight-pairs.sh "$root" "$anchor" "$milestone" \
            >> "$out/launch.log" 2>&1; then
        failed=1
        printf 'A%s evaluation failed; see %s/launch.log\n' "$milestone" "$out" >&2
    fi
done

if [[ -n "$pid" ]]; then wait "$pid"; fi
test -s "$stage/finished.json"
exit "$failed"
