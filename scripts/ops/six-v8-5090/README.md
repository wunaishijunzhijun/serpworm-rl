# Six-segment V8 on the RTX 5090 container

These files record the launcher and TensorBoard bridge used for the 1,000-rollout run. The profile collects 196,608,000 environment steps with 4,096 environments and a horizon of 48.

On the container, the launcher reads `run.sh` and `profile.env` from `/root/shared-nvme/serpworm-six-fused-cuda/runs/v8_six_fused_47185920`. It verifies that directory's `source_manifest.sha256` before launching or resuming. It reads the cumulative sample count and optimizer state from `train/latest.pt`. Keep the checkpoint, configuration, and source manifest together when moving a run.

The TensorBoard bridge reads that run's progress files and writes event files below its `tensorboard/events` directory. Start `bridge.py` with the run directory as its argument. Start `serve_local.py` with the event directory as its argument. Both use the container's TensorBoard installation.

From the workstation, forward the server's loopback port over SSH and open `http://127.0.0.1:6006/#scalars`.

```powershell
ssh -L 127.0.0.1:6006:127.0.0.1:16006 -N serpworm-5090
```
