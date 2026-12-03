#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root=$(realpath -e "${1:?experiment root}")
P=${PYTHON:-python}
exec 9>"$root/package.lock"
flock -n 9
while [[ ! -s "$root/paired-results.json" ]]; do
    pid=$(cat "$root/evaluation.pid")
    status=$(ps -p "$pid" -o stat= || true)
    [[ -n "$status" && "${status:0:1}" != Z ]] || { echo "Evaluation ended without a verified report" >&2; exit 1; }
    sleep 20
done
if [[ -d "$root/video-libs/imageio_ffmpeg" ]] && [[ -d "$root/video-libs/matplotlib" ]]; then
    export PYTHONPATH="$root/video-libs"
    F=$("$P" -c 'from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())')
    "$P" -u scripts/render_v91_direction_pair.py "$root" --ffmpeg "$F"
    for f in "$root"/videos/*.mp4; do
        "$F" -v error -i "$f" -f null -
    done
else
    echo "Video libraries unavailable remotely; render from primary_traces.npz in the local workspace."
fi
cd "$root"
sha256sum calibration.json evaluation-protocol.json paired-results.json primary-pairs.csv \
    regression-cases.csv training-coverage.csv control/ckpt_r{1225,1250}.pt direction/ckpt_r{1225,1250}.pt > results.sha256
paths=(
    calibration.json evaluation-protocol.json verification-prelaunch.json paired-inputs.sha256 evaluation-inputs.sha256
    source_commit.txt paired-results.json primary-pairs.csv regression-cases.csv training-coverage.csv
    watch-15m.jsonl results.sha256 training.finished evaluation.finished
    evaluation-prefix-check-r3.log
)
for arm in control direction; do
    for f in verified.json config.json progress.json train.log command.log direction-first-rollout.json ckpt_r1225.pt ckpt_r1250.pt; do
        paths+=("$arm/$f")
    done
done
paths+=(evaluation)
if [[ -d videos ]]; then paths+=(videos); fi
tar -czf deliverables.tar.gz.tmp "${paths[@]}"
mv deliverables.tar.gz.tmp deliverables.tar.gz
sha256sum deliverables.tar.gz > deliverables.tar.gz.sha256
printf 'ok\n' > package.finished
