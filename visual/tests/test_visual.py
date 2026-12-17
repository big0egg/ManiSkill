"""Checks for coordinate alignment, SA paths, feature taps, and t-SNE sampling."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from shared.common import (
    CloudFrame,
    fresh_directory,
    pose_matrix,
    project,
    vector_indices,
)
from projection.coverage import trace_sa
from tsne.collect import FeatureTap
from tsne.plot import balanced_sample, neighbor_distances
from shared.camera import project_points


def sample_frame():
    xyz = np.array(
        [[0, 0, 1], [0.1, 0, 1], [0, 0.2, 1], [0.1, 0.2, 1]], dtype=np.float32
    )
    tcp = np.array([0.02, 0.03, 1], dtype=np.float32)
    delta = xyz - tcp
    contract = dict(
        pointcloud=dict(length_scale=2.0),
        sensor_configs=dict(base_camera=dict(near=0.01)),
    )
    return CloudFrame(
        raw=xyz.copy(),
        xyz=xyz,
        tcp=tcp,
        distance=np.column_stack((delta, np.linalg.norm(delta, axis=1))) / 2,
        raw_rgb=np.ones((4, 3), np.uint8) * 200,
        raw_labels=np.array([1, 3, 1, 3], np.uint8),
        labels=np.array([1, 3, 1, 3], np.uint8),
        raw_pixel=np.arange(4),
        pixel=np.arange(4),
        base_to_world=np.eye(4),
        extrinsic=np.column_stack((np.eye(3), np.zeros(3))),
        intrinsic=np.array([[100, 0, 128], [0, 100, 128], [0, 0, 1]]),
        contract=contract,
    )


class VisualTests(unittest.TestCase):
    def test_distance_order_and_vector_count(self):
        distance = np.array([3, 1, 1, 2, 4])
        np.testing.assert_array_equal(vector_indices(distance, 3), [1, 3, 4])
        with self.assertRaises(ValueError):
            vector_indices(distance, 6)

    def test_frame_cache_preserves_alignment_and_scale(self):
        frame = sample_frame()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.npz"
            frame.save(path)
            loaded = CloudFrame.load(path)
            np.testing.assert_array_equal(loaded.distance, frame.distance)
            np.testing.assert_array_equal(loaded.pixel, frame.pixel)
            self.assertEqual(loaded.contract, frame.contract)

    def test_frame_rejects_stale_distance_and_duplicate_points(self):
        frame = sample_frame()
        frame.distance[0, 3] += 0.1
        with self.assertRaises(AssertionError):
            frame.validate()
        frame = sample_frame()
        frame.pixel[0] = frame.pixel[1]
        with self.assertRaises(ValueError):
            frame.validate()

    def test_projection_uses_base_extrinsics(self):
        frame = sample_frame()
        frame.base_to_world = pose_matrix([0.5, 0, 0, 1, 0, 0, 0])
        expected = np.array([[178, 128], [188, 128], [178, 148], [188, 148]])
        np.testing.assert_allclose(project(frame, frame.xyz), expected, atol=1e-5)

    def test_rgb_projection_preserves_trajectory_axes_and_rejects_near_plane(self):
        calibration = {
            "base_to_world": pose_matrix([0.5, 0, 0, 1, 0, 0, 0]),
            "extrinsic_cv": np.column_stack((np.eye(3), [-0.25, 0, 0])),
            "intrinsic_cv": np.array([[100, 0, 128], [0, 100, 128], [0, 0, 1]]),
        }
        points = np.array([[[0, 0, 1], [0, 0, -1]], [[0.25, 0.1, 2], [0, 0, 0.005]]])
        projected = project_points(points, calibration)
        self.assertEqual(projected.shape, (2, 2, 2))
        np.testing.assert_allclose(projected[:, 0], [[153, 128], [153, 133]])
        self.assertTrue(np.isnan(projected[:, 1]).all())

    def test_existing_output_requires_a_new_path(self):
        with tempfile.TemporaryDirectory() as folder:
            out = fresh_directory(Path(folder) / "result")
            (out / "x").write_text("existing")
            with self.assertRaises(FileExistsError):
                fresh_directory(out)

    def test_sa_trace_checks_recorded_counts(self):
        frame = sample_frame()
        settings = dict(
            c1=4,
            c2=2,
            k1=4,
            k2=4,
            r1=5,
            r2=5,
            key_fps=2,
            key_sa1_center=2,
            key_sa2_center=1,
            key_sa1=2,
            key_sa2=2,
            key_sa2_groups=2,
        )
        # Select the actual two FPS centers for this symmetric layout.
        from ee_relation_encoder import farthest_point_indices, gather_points

        xyz = torch.from_numpy(frame.distance[None, :, :3])
        i1 = farthest_point_indices(xyz, 4)
        i2 = farthest_point_indices(gather_points(xyz, i1), 2)
        settings["key_sa2_center"] = int(
            ((frame.labels[i1[0, i2[0]].numpy()] & 2) != 0).sum()
        )
        trace, counts = trace_sa(frame, settings)
        self.assertTrue(trace["reach2"].all())
        self.assertEqual(counts["key_sa2"], 2)
        settings["key_sa2"] = 1
        with self.assertRaises(ValueError):
            trace_sa(frame, settings)

    def test_feature_tap_selects_latest_observation_and_cleans_up(self):
        projection = torch.nn.Linear(3, 64)
        policy = SimpleNamespace(
            distance_encoder=SimpleNamespace(output_projection=projection),
            config=SimpleNamespace(n_obs_steps=2),
        )
        x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        with FeatureTap(policy) as tap:
            expected = projection(x).detach().numpy().reshape(2, 2, 64)[:, -1]
            np.testing.assert_array_equal(tap.take(), expected)
        self.assertFalse(projection._forward_hooks)

    def test_balancing_pairs_sources_at_each_step(self):
        source = np.array(["expert"] * 4 + ["rollout"] * 3)
        step = np.array([0, 0, 8, 8, 0, 8, 16])
        chosen = balanced_sample(source, step, np.random.default_rng(7))
        self.assertEqual(len(chosen), 4)
        self.assertNotIn(6, chosen)
        for current in (0, 8):
            group = chosen[step[chosen] == current]
            self.assertEqual(set(source[group]), {"expert", "rollout"})

    def test_neighbor_distance_excludes_whole_expert_episode(self):
        features = np.zeros((5, 64))
        features[:, 0] = [0, 1, 10, 11, 9]
        source = np.array(["expert"] * 4 + ["rollout"])
        episode = np.array([5, 5, 8, 8, 0])
        dist = neighbor_distances(features, source, np.zeros(5, int), episode, 1)
        np.testing.assert_array_equal(dist, [10, 9, 9, 10, 1])


if __name__ == "__main__":
    unittest.main()
