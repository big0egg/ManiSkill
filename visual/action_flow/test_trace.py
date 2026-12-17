"""Check tracing against the real sampler using a small velocity network."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.common import BASELINE

sys.path.insert(0, str(BASELINE))

# isort: split
import numpy as np
import torch
from action_flow.trace import project_translation, record_prediction
from policy import FlowDP3, LimitsNormalizer


class Velocity(torch.nn.Module):
    def forward(self, x, t, global_cond):
        return -0.25 * x + t[:, None, None] / 100 + global_cond[:, :1, None]


class SmallPolicy(torch.nn.Module):
    predict_action = FlowDP3.predict_action

    def __init__(self, sigma=0):
        super().__init__()
        self.config = SimpleNamespace(
            horizon=16,
            action_dim=7,
            n_obs_steps=2,
            n_action_steps=8,
            num_inference_steps=10,
            fm_eps=0.01,
            fm_time_scale=100,
            noise_scale=1.0,
            sigma_var=sigma,
            solver="consistency",
        )
        self.model = Velocity()
        self.action_normalizer = LimitsNormalizer(7)
        self.action_normalizer.fit(
            torch.stack((torch.full((7,), -2.0), torch.full((7,), 3.0)))
        )

    def condition(self, obs):
        return obs["condition"]


class TraceTests(unittest.TestCase):
    def test_original_sampler_states_outputs_rng_and_cleanup(self):
        policy = SmallPolicy().eval()
        obs = {"condition": torch.tensor([[0.1, 0.2]])}
        torch.manual_seed(42)
        result, trace, checks = record_prediction(policy, obs)
        self.assertEqual(trace["normalized_states"].shape, (11, 16, 7))
        self.assertEqual(trace["velocity"].shape, (10, 16, 7))
        np.testing.assert_allclose(trace["flow_times"][[0, 5, 10]], [0.01, 0.505, 1])
        np.testing.assert_array_equal(
            trace["actions_unclipped"][-1, 1:9], result["action"][0]
        )
        self.assertEqual(checks["parity_max_abs"], {"action": 0.0, "action_pred": 0.0})
        self.assertTrue(checks["rng_advancement_identical"])
        self.assertEqual(len(policy.model._forward_hooks), 0)
        self.assertEqual(len(policy.model._forward_pre_hooks), 0)
        self.assertNotIn("unnormalize", policy.action_normalizer.__dict__)

    def test_trace_also_preserves_stochastic_consistency_rng(self):
        policy = SmallPolicy(sigma=0.2).eval()
        _, trace, checks = record_prediction(policy, {"condition": torch.zeros(1, 2)})
        self.assertTrue(checks["rng_advancement_identical"])
        self.assertNotIn("zero_sigma_update_residual_max", checks)
        self.assertTrue(np.isfinite(trace["normalized_states"]).all())

    def test_hooks_are_removed_on_prediction_failure(self):
        policy = SmallPolicy().eval()
        with patch.object(policy.model, "forward", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                record_prediction(policy, {"condition": torch.zeros(1, 2)})
        self.assertEqual(len(policy.model._forward_pre_hooks), 0)
        self.assertEqual(len(policy.model._forward_hooks), 0)
        self.assertNotIn("unnormalize", policy.action_normalizer.__dict__)

    def test_projection_uses_execution_slice_bounds_and_controller_scale(self):
        raw = np.zeros((11, 16, 7), dtype=np.float32)
        raw[:, 0, :3] = 1000  # Historical slot must never become a future move.
        raw[:, 1:9, 0] = 2
        control = dict(
            use_delta=True,
            frame="root_translation",
            normalize_action=True,
            pos_lower=[-0.1, -0.2, -0.3],
            pos_upper=[0.1, 0.2, 0.3],
        )
        tcp = np.array([0.6, 0, 0.1], dtype=np.float32)
        result = project_translation(raw, tcp, control, ([-1] * 7, [1] * 7), 1, 8)
        np.testing.assert_allclose(
            result["ideal_targets_m"][0, -1], [1.4, 0, 0.1], atol=1e-6
        )
        np.testing.assert_array_equal(result["execution_unclipped"][0, :, 0], [2] * 8)
        self.assertAlmostEqual(float(result["clipped_fraction"][0]), 1 / 7)
        self.assertEqual(float(raw[0, 0, 0]), 1000)
        with self.assertRaises(ValueError):
            project_translation(
                raw,
                tcp,
                {**control, "frame": "body_translation"},
                ([-1] * 7, [1] * 7),
                1,
                8,
            )


if __name__ == "__main__":
    unittest.main()
