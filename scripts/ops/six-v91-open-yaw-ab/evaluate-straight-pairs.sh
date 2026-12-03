#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root="$(realpath -e "${1:?experiment directory}")"
anchor="$(realpath -e "${2:?A1200 checkpoint}")"
r="${3:?milestone rollout}"
: "${URDF:?verified six-segment URDF required}"
: "${FFMPEG:?ffmpeg executable required}"
P="${PYTHON:-python}"
export PYTHONPATH="$PWD/src${VIDEO_LIBS:+:$VIDEO_LIBS}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$root/evaluation-r$r"
mkdir -p "$out"
exec 9>"$out/evaluation.lock"
flock -n 9
case "$r" in
    1300)
        for stage in paired-1200-1250 control-1250-1300 paired-1250-1300; do
            test -s "$root/$stage/finished.json"
        done
        labels=(frozen control paired)
        weights=("$anchor" "$root/control-1250-1300/ckpt_r1300.pt" "$root/paired-1250-1300/ckpt_r1300.pt")
        ;;
    1450|1700|1950|2200)
        test -s "$root/evaluation-r1300/extension.json"
        labels=(frozen paired)
        weights=("$anchor" "$root/paired-1300-2200/ckpt_r$r.pt")
        ;;
    *) echo "Unsupported formal milestone $r" >&2; exit 2 ;;
esac
sha256sum "${weights[@]}" "$root/protocol.json" > "$out/inputs.sha256"
if [[ ! -s "$out/matched.finished" ]]; then
    "$P" -u scripts/eval_v91_straight_pairs.py --labels "${labels[@]}" --weights "${weights[@]}" --urdf "$URDF" \
        --protocol "$root/protocol.json" --out "$out"
    printf 'ok\n' > "$out/matched.finished"
fi
for i in "${!labels[@]}"; do
    arm="${labels[i]}"
    dir="$out/regression/$arm"
    mkdir -p "$dir"
    if [[ ! -s "$dir/extension_verification.json" ]]; then
        reuse=()
        if [[ "$r" != 1300 && "$arm" == frozen ]]; then
            reuse=(--reuse "$root/evaluation-r1300/regression/frozen")
        fi
        "$P" -u scripts/eval_v91_direction_regression.py --weight "${weights[i]}" --urdf "$URDF" --out "$dir" "${reuse[@]}"
    fi
    if [[ ! -s "$dir/speed-step/open_summary.json" || ! -s "$dir/speed-step/open_traces.npz" ]]; then
        if [[ "$r" != 1300 && "$arm" == frozen ]]; then
            mkdir -p "$dir/speed-step"
            cp "$root/evaluation-r1300/regression/frozen/speed-step/"{open_summary.json,open_traces.npz} "$dir/speed-step/"
        else
            "$P" -u scripts/eval_six_v91_open_yaw.py "${weights[i]}" --out "$dir/speed-step" --urdf "$URDF" \
                --seed 907 --long-diagnostic --speed-step --archive-raw --require-plate-solver
        fi
    fi
done
"$P" -u scripts/report_v91_straight_pairs.py "$out" --labels "${labels[@]}"
# The starter is authoritative for the reused A1250 and its original training records.
reused_control=$("$P" -c 'from pathlib import Path; import json, sys; print(Path(json.loads(Path(sys.argv[1]).read_text())["resume"]).parent)' "$root/control-1250-1300/start.json")
"$P" -u scripts/archive_v91_straight_pair_training.py "$root" --rollout "$r" --reused-control "$reused_control"
printf 'ok\n' > "$out/metrics.finished"
"$P" -u scripts/render_v91_straight_pairs.py "$out" --rollout "$r" --labels "${labels[@]}" --ffmpeg "$FFMPEG"
# Store relative hashes so a transferred milestone bundle can be verified independently.
(
    cd "$out"
    find straight gait regression videos -type f \( -name '*.json' -o -name '*.npz' -o -name '*.mp4' \) -print0 \
        | sort -z | xargs -0 sha256sum
    sha256sum inputs.sha256 comparison.json straight-cases.csv straight-pairs.csv gait-cases.csv gait-pairs.csv \
        regression-cases.csv training-coverage.csv training-coverage.json training-coverage.png
) > "$out/artifacts.sha256.tmp"
mv "$out/artifacts.sha256.tmp" "$out/artifacts.sha256"
printf 'ok\n' > "$out/evaluation.finished"
