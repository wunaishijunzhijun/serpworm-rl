#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
run=$(realpath -e "${1:?A1500 run directory required}")
anchor=$(realpath -e "${2:?A600 checkpoint required}")
P=${PYTHON:-python}
: "${URDF:?validated six-segment URDF required}"
export PYTHONPATH="$PWD/scripts:$PWD/src" OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0
formal="$run/final-evaluation"
out="$run/pipe-tracking"
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9
[[ ! -s "$out/finished" ]] || exit 0

until [[ -s "$formal/finished" ]]; do
  state=$(ps -p "$(cat "$run/final-eval.pid")" -o stat= || true)
  [[ $state && $state != Z* ]] || { echo "Formal evaluator exited before completing"; exit 1; }
  sleep 120
done
flock -s "$formal/launcher.lock" true
sha256sum -c "$formal/inputs.sha256"
"$P" -u - "$anchor" "$run/train/ckpt_r1500.pt" "$URDF" "$out" <<'PY'
import hashlib
from pathlib import Path
import sys
import torch

from eval_six_v91_open_yaw import CAD_SHA256, OFFSET_PIPES, STANDARD_PIPES, evaluate_autonomous_v6

baseline, final, urdf, out = map(Path, sys.argv[1:])
assert hashlib.sha256(urdf.read_bytes()).hexdigest() == CAD_SHA256
torch.set_num_threads(1)
for label, model in (('A600', baseline), ('A1500', final)):
    for group, tracks, offset in (('pipe_standard', STANDARD_PIPES, None),
                                 ('pipe_offset_minus20', OFFSET_PIPES, -20),
                                 ('pipe_offset_plus20', OFFSET_PIPES, 20)):
        dest = out/label/group
        marker = dest/'finished'
        if marker.is_file():
            continue
        print(label, group, '45 s', flush=True)
        evaluate_autonomous_v6(model, dest, seconds=45.0, plate_solver='fused_cuda', save_traj=True,
                               device='cuda', track_names=tracks, seed=907, mechanical_urdf=urdf,
                               require_plate_solver=True, pipe_lateral_offset_mm=offset)
        marker.write_text('ok\n')
PY
"$P" scripts/report_v91_pipe_tracking.py "$formal" "$out" --candidate-update 1500 --extended "$out"
sha256sum "$anchor" "$run/train/ckpt_r1500.pt" "$URDF" scripts/report_v91_pipe_tracking.py \
  scripts/ops/six-v91-open-yaw-ab/evaluate-a1500-pipe-tracking.sh > "$out/inputs.sha256"
(cd "$out"; sha256sum pipe-tracking-{cases,suites}.csv > outputs.sha256)
printf 'ok\n' > "$out/finished"
