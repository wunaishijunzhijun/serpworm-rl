import unittest

import torch

from serpworm.physics.steel_self_collision import _edge_hits_triangle


class TriangleCrossingTests(unittest.TestCase):
    def test_crossing_edge_must_intersect_inside_triangle(self):
        face = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
        edges = torch.tensor([
            [[.5, .5, -1.], [.5, .5, 1.], [1., .5, 1.]],
            [[1.5, 1.5, -1.], [1.5, 1.5, 1.], [1.8, 1.5, 1.]],
            [[.5, .5, 1.], [.5, .5, 2.], [1., .5, 1.]],
        ])
        expected = torch.tensor([True, False, False])
        torch.testing.assert_close(_edge_hits_triangle(edges, face.expand_as(edges)), expected)
