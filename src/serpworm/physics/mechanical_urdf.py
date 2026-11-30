"""Bridge the released six-segment CAD URDF to the compliant SerpWorm core."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
from serpworm.paths import INPUTS_DIR

if TYPE_CHECKING:
    from serpworm.config import HardwareConfig


@dataclass(frozen=True)
class MechanicalAssembly:
    plate_names: tuple[str, ...]
    plate_positions: np.ndarray
    wheel_mounts: np.ndarray
    wheel_active: np.ndarray
    body_mass: np.ndarray
    body_first_moment: np.ndarray
    body_inertia_origin: np.ndarray
    total_mass_kg: float
    wheel_radius_m: float
    wheel_half_width_m: float
    wheel_spin_inertia_kg_m2: float
    yaw_effort_nm: float
    yaw_speed_rad_s: float
    interfaces: dict

    def origin_plate_positions(self) -> np.ndarray:
        """Set the slack-rope gap using the CAD inner faces as datums."""
        rear_x = np.asarray([row['rear_entry_m'] for row in self.interfaces['tail_to_head']])[:, :, 0].mean(axis=1)
        front_x = np.asarray([row['front_return_m'] for row in self.interfaces['tail_to_head']])[:, :, 0].mean(axis=1)
        positions = self.plate_positions.copy()
        cad_gap = (positions[::2, 0] + rear_x) - (positions[1::2, 0] + front_x)
        shift = np.concatenate(([0.0], (cad_gap - self.interfaces['origin_inner_gap_m']).cumsum()))
        positions[::2, 0] += shift[:-1]
        positions[1::2, 0] += shift[1:]
        return positions


def load_cad_interfaces(path: str | Path) -> dict:
    data = json.loads((INPUTS_DIR / 'worm_robot_20261125_interfaces.json').read_text(encoding='utf-8'))
    if sha256(Path(path).read_bytes()).hexdigest() not in data['urdf_sha256']:
        raise ValueError('No verified strip and rope interfaces for this URDF')
    return data


def _vector(node: ET.Element, key: str, default: str = '0 0 0') -> np.ndarray:
    out = np.array([float(s) for s in node.get(key, default).split()])
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f'Invalid URDF {key}: {node.attrib}')
    return out


def _origin(node: ET.Element) -> np.ndarray:
    origin = node.find('origin')
    if origin is None:
        return np.zeros(3)
    if not np.allclose(_vector(origin, 'rpy'), 0.0, atol=1e-9):
        raise ValueError('Expected the released CAD export with parallel neutral link frames')
    return _vector(origin, 'xyz')


def point_inertia(offset: np.ndarray) -> np.ndarray:
    """Parallel-axis term for a unit point mass at each supplied offset."""
    return (offset ** 2).sum(-1)[..., None, None] * np.eye(3) - offset[..., :, None] * offset[..., None, :]


def _inertial(link: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    node = link.find('inertial')
    mass = float(node.find('mass').attrib['value'])
    offset = _origin(node)
    i = node.find('inertia').attrib
    matrix = np.array([[float(i['i'+a+b if a <= b else 'i'+b+a]) for b in 'xyz'] for a in 'xyz'])
    return mass, offset, matrix


def load_mechanical_urdf(path: str | Path) -> MechanicalAssembly:
    """Read the 2026-11-25 assembly in the core's tail-to-head, forward=-X frame.

    URDF links include the static steel halves. The core replaces their mass and
    inertia with explicit beams separately when building its element matrices.
    Wheel translation is lumped into the host plate; spin keeps its own model.
    """
    root = ET.parse(path).getroot()
    links = {n.attrib['name']: n for n in root.findall('link')}
    joints = root.findall('joint')
    plate_chain = [j for j in joints if j.get('type') in ('fixed', 'revolute')]
    wheels = [j for j in joints if j.get('type') == 'continuous']
    if len(plate_chain) != 11 or len(wheels) != 26 or len(links) != 38 or len(joints) != 37:
        raise ValueError('Expected 12 plates, 5 yaw joints and 26 wheels in the six-segment URDF')
    by_parent = {j.find('parent').attrib['link']: j for j in plate_chain}
    names = ['base_link']
    positions = [np.zeros(3)]
    yaw_limits = []
    for i in range(11):
        joint = by_parent[names[-1]]
        expected = 'fixed' if i % 2 == 0 else 'revolute'
        if joint.attrib['type'] != expected:
            raise ValueError(f'Expected alternating plate and yaw joints, found {joint.attrib}')
        offset = _origin(joint)
        if offset[0] >= 0 or not np.allclose(offset[1:], 0.0, atol=1e-9):
            raise ValueError(f'Unexpected neutral plate offset {offset}')
        names.append(joint.find('child').attrib['link'])
        positions.append(positions[-1] + offset)
        if expected == 'revolute':
            if not np.allclose(_vector(joint.find('axis'), 'xyz'), [0.0, 0.0, -1.0], atol=1e-7):
                raise ValueError(f'Unexpected yaw axis in {joint.attrib}')
            yaw_limits.append(joint.find('limit').attrib)

    flip = np.diag([-1.0, -1.0, 1.0])
    plate_names = tuple(reversed(names))
    plate_positions = (np.array(positions[::-1]) - positions[-1]) @ flip
    mounts = np.zeros((12, 4, 3))
    active = np.zeros((12, 4), dtype=bool)
    masses = np.zeros(12)
    moments = np.zeros((12, 3))
    inertias = np.zeros((12, 3, 3))
    wheel_specs = []
    for i, name in enumerate(plate_names):
        mass, center, inertia = _inertial(links[name])
        masses[i] = mass
        moments[i] = mass * center
        inertias[i] = inertia + mass * point_inertia(center)
        children = []
        for joint in wheels:
            if joint.find('parent').attrib['link'] != name:
                continue
            offset = _origin(joint)
            axis = _vector(joint.find('axis'), 'xyz')
            if not np.allclose(np.abs(axis), [0, 1, 0], atol=1e-7):
                raise ValueError(f'Unexpected passive wheel axis {axis}')
            children.append(offset @ flip)
            wheel_link = links[joint.find('child').attrib['link']]
            wheel_mass, wheel_com, wheel_i = _inertial(wheel_link)
            cylinder = wheel_link.find('collision/geometry/cylinder')
            wheel_specs.append((float(cylinder.attrib['radius']), 0.5*float(cylinder.attrib['length']), wheel_i[1, 1]))
            center = offset + wheel_com
            masses[i] += wheel_mass
            moments[i] += wheel_mass * center
            # The rolling model accounts separately for axial spin. Keep the
            # wheel's transverse inertia and its translational mass here.
            wheel_i[1, 1] = 0.0
            wheel_i[0, 1] = wheel_i[1, 0] = wheel_i[2, 1] = wheel_i[1, 2] = 0.0
            inertias[i] += wheel_i + wheel_mass * point_inertia(center)
        if len(children) != (4 if name == 'base_link' else 2):
            raise ValueError(f'Unexpected number of wheels on {name}')
        # Pair opposite sides of the same axle station, including both nose stations.
        pos = sorted((v for v in children if v[1] > 0.0), key=lambda v: v[0])
        neg = sorted((v for v in children if v[1] < 0.0), key=lambda v: v[0])
        if len(pos) != len(neg) or len(pos) * 2 != len(children):
            raise ValueError(f'Unexpected passive wheel pairing on {name}')
        mounts[i, :len(children)] = [v for pair in zip(pos, neg) for v in pair]
        active[i, :len(children)] = True
    radius, half_width, spin_inertia = wheel_specs[0]
    if not np.allclose(wheel_specs, wheel_specs[0], rtol=1e-6, atol=1e-12):
        raise ValueError('The compliant core requires wheels with matching contact dimensions and inertia')
    plate_positions[:, 2] += radius + 0.001 - mounts[active, 2].min()
    interfaces = load_cad_interfaces(path)
    if tuple(name for row in interfaces['tail_to_head'] for name in row['plates']) != plate_names:
        raise ValueError('CAD interfaces do not match the URDF plate chain')
    return MechanicalAssembly(
        plate_names, plate_positions, mounts, active, masses, moments @ flip,
        flip @ inertias @ flip, float(masses.sum()),
        radius, half_width, spin_inertia,
        min(float(limit['effort']) for limit in yaw_limits),
        min(float(limit['velocity']) for limit in yaw_limits),
        interfaces,
    )


def hardware_for_urdf(path: str | Path, base: HardwareConfig | None = None) -> HardwareConfig:
    from serpworm.config import HardwareConfig

    path = Path(path).resolve(strict=True)
    cad = load_mechanical_urdf(path)
    hw = base if base is not None else HardwareConfig.v5_realistic(tendon_pairing='independent_10d')
    return replace(
        hw, mechanical_urdf=str(path), plate_masses_kg=None,
        strip_width_m=cad.interfaces['strip_width_m'],
        strip_thickness_m=cad.interfaces['strip_thickness_m'],
        tendon_horn_radius_m=0.0235,
        tendon_slack_m=cad.interfaces['assumed_origin_rope_slack_m'],
        servo_neutral_deg=0.0,
        servo_min_deg=0.0,
        servo_max_deg=180.0,
        yaw_torque_limit_nm=min(hw.yaw_torque_limit_nm, cad.yaw_effort_nm),
        yaw_speed_limit_rad_s=min(hw.yaw_speed_limit_rad_s, cad.yaw_speed_rad_s),
        yaw_slew_rad_s=min(hw.yaw_slew_rad_s, cad.yaw_speed_rad_s),
    )
