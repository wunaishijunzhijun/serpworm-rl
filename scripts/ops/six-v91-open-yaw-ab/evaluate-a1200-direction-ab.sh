#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
root="$(realpath -e "${1:?experiment root}")"
anchor="$(realpath -e "${2:?A1200 checkpoint}")"
: "${URDF:?reference CAD required}"
P="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD/src"
exec 9>"$root/evaluation.lock"
flock -n 9
wait_training() {
    while [[ ! -s "$root/training.finished" ]]; do
        p="$(cat "$root/launcher.pid")"
        state="$(ps -p "$p" -o stat= || true)"
        [[ -n "$state" && "${state:0:1}" != Z ]] || { echo "Training exited before two verified arms" >&2; exit 1; }
        sleep 15
    done
}
wait_training
mkdir -p "$root/evaluation"
for r in 1225 1250; do
    dir="$root/evaluation/paired-r$r"
    if [[ ! -s "$dir/finished" ]]; then
        "$P" -u scripts/eval_v91_direction_primary.py --weights "$anchor" "$root/control/ckpt_r$r.pt" "$root/direction/ckpt_r$r.pt" \
            --urdf "$URDF" --protocol "$root/evaluation-protocol.json" --out "$dir"
        printf 'ok\n' > "$dir/finished"
    fi
done
for arm in frozen control direction; do
    dir="$root/evaluation/regression/$arm"
    [[ ! -s "$dir/finished" ]] || continue
    mkdir -p "$dir"
    boot="$anchor"; [[ "$arm" = frozen ]] || boot="$root/$arm/ckpt_r1250.pt"
    "$P" -u scripts/eval_v91_direction_regression.py --weight "$boot" --urdf "$URDF" --out "$dir"
    printf 'ok\n' > "$dir/finished"
done
printf 'ok\n' > "$root/evaluation.finished"
