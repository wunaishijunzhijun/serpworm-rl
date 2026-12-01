#!/usr/bin/env bash
# Take over a live A/B coordinator after its current B training subprocess ends.
set -euo pipefail
run=$(realpath -e "${1:?run directory required}")
source=$(realpath -e "${2:?frozen training source required}")
seed=${3:-7}
envs=${4:-4096}
runner="$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")/run.sh"
pid_file="$run/launcher.pid"
old=$(cat "$pid_file")
old_started=$(ps -p "$old" -o lstart=)

old_is_same() {
  [[ $(ps -p "$old" -o lstart=) == "$old_started" && \
     $(readlink -f "/proc/$old/cwd") == "$source" && \
     $(readlink -f "/proc/$old/fd/9") == "$run/launcher.lock" ]]
}
live() {
  local state
  state=$(ps -p "$1" -o stat=) || return 1
  [[ $state && $state != Z* ]]
}
register() {
  printf '%s\n' "$1" > "$pid_file.$$.tmp"
  mv "$pid_file.$$.tmp" "$pid_file"
}

[[ -n $old_started ]] && old_is_same
test -s "$run/A/checkpoints/samples_9830400.pt.sha256"
test ! -e "$run/B/checkpoints/samples_9830400.pt"
train=$(ps --ppid "$old" -o pid=,args= | awk -v d="$run/B/train" \
  'index($0,"scripts/train_autonomous.py") && index($0,"--open-yaw-tracking") && index($0,"--out "d) {print $1}')
[[ $train =~ ^[0-9]+$ ]] && live "$train"

# Stop only the coordinator. The checked B subprocess and tee stay alive.
recover() {
  if old_is_same; then
    register "$old"
    kill -CONT "$old"
  fi
}
trap recover EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
kill -STOP "$old"
[[ $(ps -p "$old" -o stat=) == T* ]] || exit 1
live "$train" || exit 1
register "$$"
echo "$(date -Is) B handoff: existing trainer $train runs to its own checkpoint; subsequent stages run B only"
while live "$train"; do
  sleep 10
done
old_is_same
# The old coordinator must never dispatch A. After its checked trainer exits,
# no live training subprocess is being killed here.
kill -KILL "$old"
trap - EXIT
for ((i=0; i<30; i++)); do
  if flock -n "$run/launcher.lock" true; then
    echo "$(date -Is) B handoff: inherited train process finished; resuming B from latest.pt"
    AB_TRAIN_SOURCE_DIR="$source" AB_TRAIN_ARM=B exec bash "$runner" "$run" "$seed" "$envs"
  fi
  sleep 2
done
echo 'Previous coordinator did not release its run lock' >&2
exit 1
