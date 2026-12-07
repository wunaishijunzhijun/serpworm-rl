#!/usr/bin/env python3
"""Verify the portable six-segment archive and explicitly restore the old run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
VENV = ROOT / ".venv" / "bin" / "python"
URDF = ROOT / "mechanical" / "worm_robot_local.urdf"
ANCHOR = ROOT / "checkpoints" / "A1200-net-yaw"
CONTROL = ROOT / "checkpoints" / "A1400-old-course"
STOPPED = ROOT / "checkpoints" / "A1991-stopped"
STEPS_PER_UPDATE = 196_608


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_bundle():
    manifest = read_json(ROOT / "manifest.json")
    files = manifest["files_sha256"]
    for relative, expected in files.items():
        path = ROOT / relative
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    print(f"Verified {len(files)} files from source {manifest['source_commit']}", flush=True)


def install(wheels):
    if sys.version_info[:2] != (3, 12) or (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("Run install with Python 3.12 on Linux x86_64.")
    subprocess.run([sys.executable, "-m", "venv", str(VENV.parents[1])], check=True)
    if wheels is None:
        indexes = ["--extra-index-url", "https://download.pytorch.org/whl/cu129"]
    else:
        indexes = ["--no-index", "--find-links", str(wheels.resolve(strict=True))]
    pip = [str(VENV), "-m", "pip"]
    subprocess.run([*pip, "install", *indexes, "-r", str(ROOT / "runtime" / "requirements.lock")], check=True)
    subprocess.run([*pip, "check"], check=True)


def gpu_environment(python, cuda_home):
    cuda_home = cuda_home.resolve(strict=True)
    nvcc = cuda_home / "bin" / "nvcc"
    if "release 12.9," not in subprocess.check_output([str(nvcc), "--version"], text=True):
        raise ValueError(f"Select the CUDA 12.9 toolkit explicitly: {nvcc}")
    probe = (
        "import json, torch; print(json.dumps([torch.__version__, torch.version.cuda,"
        " torch.cuda.get_device_capability(), torch.cuda.get_device_name()]))"
    )
    version, runtime, capability, gpu = json.loads(
        subprocess.check_output([str(python), "-c", probe], text=True)
    )
    if (version, runtime) != ("2.8.0+cu129", "12.9"):
        raise ValueError(f"Expected torch 2.8.0+cu129 and CUDA 12.9, got {version} and {runtime}.")
    arch = ".".join(map(str, capability))
    print(f"GPU {gpu}, CUDA architecture {arch}", flush=True)
    env = os.environ | {
        "CUDA_HOME": str(cuda_home),
        "PATH": os.pathsep.join((str(cuda_home / "bin"), str(python.parent), os.environ["PATH"])),
        "PYTHONPATH": os.pathsep.join((str(SOURCE / "src"), str(SOURCE / "scripts"))),
        "TORCH_CUDA_ARCH_LIST": arch,
        "SERPWORM_CUDA_CACHE": str(ROOT / ".cuda-cache"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    return env, gpu


def smoke(python, out, env):
    # Reuse the archived launch arguments and keep the original entropy and curriculum schedule.
    args = shlex.split(read_json(CONTROL / "start.json")["command"])
    args[0] = str(python)
    for flag, value in {
        "--resume": STOPPED / "ckpt_r1991.pt",
        "--out": out,
        "--mechanical-urdf": URDF,
        "--rollouts": 1,
    }.items():
        args[args.index(flag) + 1] = str(value)
    subprocess.run(args, cwd=SOURCE, env=env, check=True)
    config = read_json(out / "config.json")
    progress = read_json(out / "progress.json")
    if (config["effective_plate_solver"], config["action_size"], config["samples_per_update"]) != (
        "fused_cuda", 17, STEPS_PER_UPDATE
    ):
        raise ValueError("The smoke update used an unexpected solver, action layout or sample count.")
    if len(progress["history"]) != 1 or progress["latest"]["rollout"] != 1992:
        raise ValueError("The smoke update did not produce exactly A1992.")
    check = (
        "import sys; from pathlib import Path; from run_a700_net_yaw import verify_checkpoint; "
        "_, proof = verify_checkpoint(Path(sys.argv[1]), 1992); print(proof)"
    )
    subprocess.run([str(python), "-c", check, str(out / "latest.pt")], cwd=SOURCE, env=env, check=True)


def resume_old(python, out, env, gpu):
    # The archived runner checks the full config, including the host's GPU name.
    reference = out / "reference-a1200"
    out.mkdir(parents=True)
    reference.mkdir()
    config = read_json(ANCHOR / "config.json")
    config["gpu"] = gpu
    (reference / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (reference / "start.json").write_bytes((ANCHOR / "start.json").read_bytes())
    subprocess.run(
        [str(python), "-u", "scripts/run_a1200_long_window.py",
         "--anchor", str(ANCHOR / "new-A1200.pt"), "--reference", str(reference),
         "--urdf", str(URDF), "--resume-checkpoint", str(STOPPED / "ckpt_r1991.pt"),
         "--out", str(out)],
        cwd=SOURCE, env=env, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify the package without installing or running anything")
    commands.add_parser("install", help="Create a Python 3.12 environment").add_argument(
        "--offline-wheels", type=Path, help="Path to the extracted wheels directory"
    )
    for name, help_text in [
        ("smoke", "Run one isolated update from A1991 and verify its result"),
        ("resume-old", "Resume the original A1991 run to A2200"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--out", type=Path, required=True, help="A fresh output directory")
        command.add_argument("--python", type=Path, default=VENV, help="An already configured Python environment")
        command.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda-12.9"))
    args = parser.parse_args()
    verify_bundle()
    if args.command == "verify":
        return
    if args.command == "install":
        install(args.offline_wheels)
        return
    out = args.out.absolute()
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    # Keep the venv executable path, since resolving its symlink can bypass the venv.
    python = args.python.absolute()
    env, gpu = gpu_environment(python, args.cuda_home)
    if args.command == "smoke":
        smoke(python, out, env)
        return
    resume_old(python, out, env, gpu)


if __name__ == "__main__":
    main()
