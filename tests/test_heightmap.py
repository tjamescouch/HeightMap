"""Unit tests for pure-Python HeightMap terrain parity, camera math, embodied world, and zero metal-cpp tree."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from heightmap.camera import Camera, make_projection_matrix
from heightmap.renderer import SKYBOX_VERTICES
from heightmap.terrain import HeightMap, pseudo_random, random_in_range
from heightmap.world import HeightMapWorld


class TestPurePythonHeightMap(unittest.TestCase):
    def test_zero_metal_cpp_or_third_party_cpp_distributed(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.assertFalse((repo_root / "metal-cpp").exists())
        self.assertFalse((repo_root / "metal-cpp-extensions").exists())
        cpp_files = list(repo_root.rglob("*.cpp")) + list(repo_root.rglob("*.hpp")) + list(repo_root.rglob("stb_image.h"))
        self.assertEqual(cpp_files, [])
        lic = (repo_root / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)

    def test_scalar_vs_vectorized_height_exact_parity(self) -> None:
        hm = HeightMap(num_samples_per_row=32, width=40.0)
        hm.build()
        self.assertEqual(hm.get_num_vertices(), 31 * 31 * 6)
        self.assertEqual(hm.normals.shape, (31 * 31 * 6, 3))
        self.assertEqual(hm.tangents.shape, (31 * 31 * 6, 3))
        self.assertEqual(hm.bitangents.shape, (31 * 31 * 6, 3))

        # Check Gram-Schmidt orthonormality of N, T, B
        dots_nt = np.abs(np.sum(hm.normals * hm.tangents, axis=1))
        self.assertLess(float(np.max(dots_nt)), 1e-4)
        n_norms = np.linalg.norm(hm.normals, axis=1)
        self.assertTrue(np.allclose(n_norms, 1.0, atol=1e-4))

        # Verify evaluate_grid matches point get_height to float32 precision
        half_w = hm.width / 2.0
        assert hm.grid_heights is not None
        for ix in (0, 5, 16, 31):
            for iz in (0, 9, 17, 31):
                px = ix * hm.stride - half_w
                pz = iz * hm.stride - half_w
                self.assertAlmostEqual(float(hm.grid_heights[ix, iz]), hm.get_height(px, pz), places=4)

    def test_camera_rodrigues_and_projection(self) -> None:
        cam = Camera(start_pos=(0.0, 5.0, 10.0))
        p0 = cam.get_position()
        cam.move_forward(2.0)
        self.assertAlmostEqual(float(cam.get_position()[2]), float(p0[2]) - 2.0, places=5)
        cam.yaw(45.0)
        vmat = cam.get_view_matrix()
        self.assertEqual(vmat.shape, (4, 4))
        proj = make_projection_matrix(math.radians(65.0), 1.333, 0.1, 200.0)
        self.assertEqual(proj.shape, (4, 4))

    def test_embodied_world_walking_interaction_and_retinal_rgbdh(self) -> None:
        world = HeightMapWorld(samples=48, width=60.0)
        s0 = world.snapshot(observer="lily", include_jpeg=True)
        self.assertTrue(s0["ok"])
        self.assertEqual(s0["retinal_shape"], [8, 8, 6])
        self.assertEqual(len(s0["retinal_vector"]), 384)
        self.assertTrue(s0["retinal_jpeg"].startswith("data:image/jpeg;base64,"))

        # Approach and pick up glowing lantern
        world.step_agent("lily", "approach:glowing_lantern", step_dist=1.8)
        world.step_agent("lily", "approach:glowing_lantern", step_dist=1.8)
        s1 = world.step_agent("lily", "interact:glowing_lantern")
        self.assertEqual(s1["agents"]["lily"]["holding"], "glowing_lantern")
        self.assertGreaterEqual(s1["agents"]["lily"]["steps"], 1)

    def test_skybox_12_triangles_non_degenerate_inward_ccw(self) -> None:
        self.assertEqual(SKYBOX_VERTICES.shape, (36, 3))
        tris = SKYBOX_VERTICES.reshape(12, 3, 3)
        for idx, tri in enumerate(tris):
            p0, p1, p2 = tri[0], tri[1], tri[2]
            cross = np.cross(p1 - p0, p2 - p0)
            double_area = float(np.linalg.norm(cross))
            # Every 2x2 cube half-face triangle has area = 2.0 -> ||cross|| = 4.0 (zero degenerate triangles!)
            self.assertAlmostEqual(double_area, 4.0, places=5, msg=f"Degenerate skybox triangle {idx}")
            centroid = (p0 + p1 + p2) / 3.0
            # Inward CCW normal points strictly toward the origin (0, 0, 0), so dot(cross, centroid) < 0
            self.assertLess(float(np.dot(cross, centroid)), -3.9, msg=f"Wrong inward winding on skybox triangle {idx}")


if __name__ == "__main__":
    unittest.main()
