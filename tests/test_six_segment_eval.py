"""Geometry checks for six-segment evaluation metrics and pipe passage."""
import unittest

import numpy as np

from serpworm.physics.pipe_geometry import make_bend90_pipe, make_straight_pipe
from serpworm.rl.eval_autonomous import (
    _Track, _first_metre, _pipe_completion, _pipe_portals, _world_trajectory,
)


class SixSegmentEvaluationTests(unittest.TestCase):
    def test_straight_uses_start_heading_and_interpolates_at_one_metre(self):
        plate_x = np.linspace(0.0, -1.0, 12)
        raw = np.zeros((3, 12, 3))
        raw[:, :, 0] = plate_x - np.array([0.0, 0.9, 1.1])[:, None]
        raw[:, :, 1] = np.array([0.0, 0.02, 0.04])[:, None]
        fwd, drift, heading = _world_trajectory(raw)
        np.testing.assert_allclose(fwd, [0, 900, 1100])
        np.testing.assert_allclose(drift, [0, -20, -40])
        np.testing.assert_allclose(heading, [0, 0, 0])
        first_metre = _first_metre(fwd, drift, heading)
        self.assertEqual(first_metre['max_abs_drift_first_1m_mm'], 30.0)

    def test_outlet_needs_tail_and_beam_nodes_to_clear(self):
        case = _Track('straight', 100, pipe=make_straight_pipe(-1.0, -2.0))
        inlet, outlet = _pipe_portals(case)
        # Twelve plate centers and one beam node; last node lags behind the tail.
        xyz = np.zeros((4, 13, 3))
        xyz[..., 2] = 0.118
        xyz[0, :, 0] = np.linspace(0.0, -0.9, 13)
        xyz[1, :, 0] = np.linspace(-1.1, -1.5, 13)
        xyz[2, :, 0] = -2.1
        xyz[2, -1, 0] = -2.001
        xyz[3, :, 0] = -2.2
        partial = _pipe_completion(xyz[:3], 12, inlet, outlet, 0.1)
        full = _pipe_completion(xyz, 12, inlet, outlet, 0.1)
        self.assertIsNone(partial['exit_time_s'])
        self.assertEqual(partial['outlet_crossed_plate_count'], 12)
        self.assertEqual(full['exit_time_s'], 0.3)

    def test_retreat_and_wrong_side_of_bend_outlet_do_not_count(self):
        case = _Track('bend', 100, pipe=make_bend90_pipe(-1.0, -1.5, 0.5))
        inlet, outlet = _pipe_portals(case)
        xyz = np.ones((4, 12, 3))
        xyz[..., 2] = 0.118
        xyz[0, :, :2] = (-0.7, 0.0)
        xyz[1, :, :2] = (-1.2, 0.0)
        xyz[2, :, :2] = (-0.5, 0.0)
        xyz[3, :, :2] = (-0.5, 2.0)
        summary = _pipe_completion(xyz, 12, inlet, outlet, 0.1)
        self.assertTrue(summary['entered_pipe'])
        self.assertEqual(summary['outlet_crossed_plate_count'], 0)
        self.assertIsNone(summary['exit_time_s'])
