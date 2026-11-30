from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def load_history(run):
    rows = {}
    for path in [*sorted(run.glob("progress_before_resume_*.json")), run / "train/progress.json"]:
        try:
            end = path.stat().st_mtime
            history = json.loads(path.read_text(encoding="utf-8"))["history"]
        except (OSError, json.JSONDecodeError, KeyError):
            continue
        for row in reversed(history):
            rows[row["rollout"]] = (end, row)
            end -= row.get("sampling_s", 0.0) + row.get("update_s", 0.0)
    return rows


def scalars(row):
    columns = {
        "Training/mean_reward": "mean_reward",
        "Training/estimated_state_loss": "est_loss",
        "Training/policy_kl": "kl",
        "Training/learning_rate": "lr",
        "Training/curriculum_stage": "stage",
        "Training/environment_steps": "samples",
        "Training/estimator_forward_speed_mae_mm_s": "est_vx_mae_mm_s",
        "Throughput/environment_steps_per_second": "sps",
        "Throughput/sampling_seconds_per_rollout": "sampling_s",
        "Throughput/update_seconds_per_rollout": "update_s",
        "Throughput/peak_reserved_memory_gib": "peak_reserved_gib",
        "Safety/terminated_episodes": "guards",
        "Safety/min_steel_height_mm": "min_strip_z_mm",
    }
    for tag, name in columns.items():
        value = row.get(name)
        if isinstance(value, (int, float)) and math.isfinite(value):
            yield tag, value
    for name, value in row["guard_breakdown"].items():
        yield f"Guard_details/{name}", value
    terrains = {"open":"open_hard", "grv":"gravel", "grs":"grass", "soil":"soft_soil",
                "str":"straight", "b90":"bend_90", "scv":"s_curve", "L90":"L",
                "U180":"U_turn", "tap":"taper", "Z2L":"Z", "W3":"triple_wave"}
    for code, values in row["regimes"].items():
        if code in terrains and math.isfinite(values["vx_mm_s"]):
            yield f"Sampled_speed_mm_s/{terrains[code]}", values["vx_mm_s"]


run = Path(sys.argv[1]).resolve()
dashboard = run / "tensorboard"
cursor = dashboard / "last_rollout.txt"
events = EventFileWriter(str(dashboard / "events" / run.name))
try:
    last = int(cursor.read_text()) if cursor.exists() else 0
    while True:
        history = load_history(run)
        for step, (end, row) in sorted(history.items()):
            if step <= last:
                continue
            points = [summary_pb2.Summary.Value(tag=tag, simple_value=value) for tag, value in scalars(row)]
            events.add_event(event_pb2.Event(wall_time=end, step=step, summary=summary_pb2.Summary(value=points)))
            last = step
        if history and max(history) == last:
            events.flush()
            if not cursor.exists() or int(cursor.read_text()) != last:
                cursor.write_text(f"{last}\n", encoding="utf-8")
                print(f"Synced through PPO update {last}", flush=True)
        time.sleep(12)
finally:
    events.close()
