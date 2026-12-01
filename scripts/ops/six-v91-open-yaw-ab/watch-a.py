#!/usr/bin/env python3
"""Read-only A baseline poll; safe across SSH disconnects."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time


def poll(run: Path):
    out = {"time":datetime.now().astimezone().isoformat(timespec="seconds")}
    for name in ("launcher.pid", "extension.pid"):
        path=run/name
        if not path.is_file():
            continue
        pid=path.read_text().strip()
        p=subprocess.run(["ps","-p",pid,"-o","stat=,args="],text=True,capture_output=True)
        out[name]={"pid":pid,"state":p.stdout.strip() or None}
    if (run/"A-extended/train/latest.pt").is_file():
        work=run/"A-extended"
    else:
        work=run/"A"
    progress=work/"train/progress.json"
    latest=work/"train/latest.pt"
    if progress.is_file():
        data=json.loads(progress.read_text(),parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        row=data["latest"]
        keys=("rollout","samples","stage","sps","lr","entropy_coef_actual","plate_solver_actual",
              "invalid_telemetry_steps","unavailable_world_model_risk_values","guards","guard_breakdown","world_model")
        out["update"]={k:row.get(k) for k in keys}
        out["guard_rate_per_environment_step"]=row["guards"]/196608
    if latest.is_file():
        st=latest.stat()
        out["latest"]={"path":str(latest),"bytes":st.st_size,"mtime_epoch":st.st_mtime}
    out["milestones"]=sorted(str(p.relative_to(run)) for p in
                             [*run.glob("A/checkpoints/*.sha256"),*run.glob("A-extended/train/*.pt.sha256")])
    out["free_disk_bytes"]=shutil.disk_usage(run).free
    gpu=subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits"],text=True,capture_output=True,timeout=10)
    out["gpu_mib_mib_pct"]=gpu.stdout.strip() if gpu.returncode==0 else None
    print(json.dumps(out,allow_nan=False),flush=True)
    return bool(list(run.glob("A-extended/train/ckpt_r0600.pt.sha256")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--interval-seconds",type=int,default=900)
    args=p.parse_args()
    if args.interval_seconds <= 0:
        p.error("--interval-seconds must be positive")
    while True:
        try:
            if poll(args.run):
                break
        except Exception as exc:
            print(json.dumps({"time":datetime.now().astimezone().isoformat(),"error":str(exc)}),flush=True)
        time.sleep(args.interval_seconds)
