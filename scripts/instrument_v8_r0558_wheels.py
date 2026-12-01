#!/usr/bin/env python3
"""Add diagnostic-only per-wheel wrench accumulation to an isolated V8 source copy."""
import argparse
from pathlib import Path


def edit(path, pairs):
    text = path.read_text(encoding="utf-8")
    for before, after in pairs:
        if text.count(before) != 1:
            raise RuntimeError(f"Unexpected V8 source {path}: {before}")
        text = text.replace(before, after)
    path.write_text(text, encoding="utf-8")


def instrument(root):
    physics = root/"src/serpworm/physics"
    edit(physics/"gpu_core.py", [
        ("        self.last_slip=torch.zeros((*self.spin.shape,2),device=self.device,dtype=dtype)",
         "        self.last_slip=torch.zeros((*self.spin.shape,2),device=self.device,dtype=dtype)\n"
         "        self.replay_wheel_impulse=torch.zeros((*self.spin.shape,4),device=self.device,dtype=dtype)"),
        ("            self.last_slip,self.last_yaw_torque,self.last_yaw_torque_cap,self.failed,",
         "            self.last_slip,self.replay_wheel_impulse,self.last_yaw_torque,self.last_yaw_torque_cap,self.failed,"),
    ])
    edit(physics/"csrc/fused_physics.cu", [
        ("    double* __restrict__ last_yaw_torque,  // (B, count-1)",
         "    double* __restrict__ replay_wheel_impulse, // (B, P, wheel_slots, 4)\n"
         "    double* __restrict__ last_yaw_torque,  // (B, count-1)"),
        ("    torch::Tensor last_slip,\n    torch::Tensor last_yaw_torque,",
         "    torch::Tensor last_slip,\n    torch::Tensor replay_wheel_impulse,\n    torch::Tensor last_yaw_torque,"),
        ("            last_slip.data_ptr<double>(),\n            last_yaw_torque.data_ptr<double>(),",
         "            last_slip.data_ptr<double>(),\n            replay_wheel_impulse.data_ptr<double>(),\n            last_yaw_torque.data_ptr<double>(),"),
        ("                    fp[5] += tau_z;\n\n                    if (implicit_contact) {",
         """                    fp[5] += tau_z;

                    // Pre-linearisation force and couple, accumulated without
                    // touching torque, state, or the implicit solve.
                    double center_x = 0.0, center_y = 0.0;
                    for (int j = 0; j < P; ++j) {
                        center_x += xb[7*j];
                        center_y += xb[7*j+1];
                    }
                    center_x /= P;
                    center_y /= P;
                    double moment = (xp[0] - center_x) * Fw[1] - (xp[1] - center_y) * Fw[0]
                        + toff[2] + rt[2] - axle[2] * rt_ax + reaction * axle[2] + tau_z;
                    for (int j = 0; j < 3; ++j) replay_wheel_impulse[wid*4+j] += h*Fw[j];
                    replay_wheel_impulse[wid*4+3] += h*moment;

                    if (implicit_contact) {"""),
    ])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("isolated_copy",type=Path)
    instrument(p.parse_args().isolated_copy)
