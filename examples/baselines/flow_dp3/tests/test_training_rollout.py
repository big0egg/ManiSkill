"""Exercise actual rollout statistics, training updates, checkpoint selection and restart isolation."""
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as standalone
import rollout_evaluator as rollout
import train as training_entry
from obs_adapter import ObservationConfig
import test_data_contract


def settings_args(**values):
    return SimpleNamespace(**values)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.child = torch.nn.Identity()
        self.config = SimpleNamespace(length_scale=1., n_obs_steps=2, n_action_steps=2,
                                      pointcloud_encoder_type="ee_relation_pointnetpp",
                                      pointcloud_representation="ee_vector_distance")

    def predict_action(self, observations):
        if torch.is_grad_enabled():
            raise AssertionError("Rollouts must not build a gradient graph")
        return {"action": torch.rand(1, 2, 7) * 2 - 1}


class FakeEnv:
    def __init__(self):
        self.unwrapped = self
        self.agent = object()
        self.control_freq = 20
        self.closed = False
        self.seeds = []
        self.executed = []
        self.steps = 0
        self.seed = 0

    def reset(self, seed):
        self.seed, self.steps = seed, 0
        self.seeds.append(seed)
        return {}, {}

    def step(self, action):
        self.steps += 1
        self.executed.append(np.array(action))
        # Even seeds briefly succeed but fail at the end; odd seeds finish successful.
        success = self.steps == (1 if self.seed % 2 == 0 else 3)
        return {}, 0., success, self.steps == 3, {"success": torch.tensor([success])}

    def close(self):
        self.closed = True


def observation(*args, **kwargs):
    state = torch.zeros(1, 28)
    state[:, 18:21] = torch.tensor([.6, 0., .2])
    xyz = torch.linspace(0., .1, 128 * 3).reshape(1, 128, 3) + torch.tensor([.45, -.1, .02])
    return {"pointcloud_xyz": xyz, "ee_position": state[:, 18:21], "state": state}, {}


def simulator_patches(env=None, fail=False):
    stack = ExitStack()
    env = env or FakeEnv()
    if fail:
        stack.enter_context(patch.object(rollout, "make_env", side_effect=RuntimeError("simulator failed")))
    else:
        stack.enter_context(patch.object(rollout, "make_env", return_value=env))
    stack.enter_context(patch.object(rollout, "validate_env"))
    stack.enter_context(patch.object(rollout, "adapt_observation", side_effect=observation))
    stack.enter_context(patch.object(rollout, "task_metrics", side_effect=lambda env, info: {
        "success": bool(info["success"].item()), "arm_qvel_maxabs": .1,
        "goal_error_m": .2, "is_grasped": bool(info["success"].item())}))
    stack.enter_context(patch.object(rollout, "action_bounds", return_value=([-1.] * 7, [1.] * 7)))
    return stack


class RolloutTests(unittest.TestCase):
    def test_defaults_schedule_and_resume(self):
        state = rollout.TrainingRollout(settings_args())
        self.assertEqual(state.settings.every, 10000)
        self.assertEqual(state.settings.episodes, 20)
        self.assertEqual([s for s in (0, 9999, 10000, 10001, 20000, 30000) if state.due(s)],
                         [10000, 20000, 30000])
        restored = rollout.TrainingRollout(settings_args(), state.state_dict())
        self.assertEqual(restored.state_dict(), state.state_dict())
        with self.assertRaisesRegex(ValueError, "相同评测协议"):
            rollout.TrainingRollout(settings_args(rollout_episodes=19), state.state_dict())
        self.assertFalse(rollout.TrainingRollout(settings_args(rollout_every=0)).due(10000))
        with self.assertRaises(ValueError):
            rollout.TrainingRollout(settings_args(rollout_episodes=0))

    def test_twenty_full_episodes_rng_modes_and_truth_statistics(self):
        policy, env = TinyPolicy(), FakeEnv()
        policy.train()
        policy.child.eval()
        original = {k: v.clone() for k, v in policy.state_dict().items()}
        random.seed(17)
        np.random.seed(18)
        torch.manual_seed(19)
        py, np_state, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with simulator_patches(env):
            result = rollout.rollout_policy(policy, ObservationConfig(num_points=128).contract(),
                                            device="cpu", episodes=20, max_steps=3, save_trace=True)
        self.assertEqual(env.seeds, list(range(1000, 1020)))
        self.assertEqual(len(env.executed), 60)
        self.assertTrue(env.closed)
        self.assertEqual(result["summary"]["success_once_rate"], 1.)
        self.assertEqual(result["summary"]["success_end_rate"], .5)
        self.assertEqual(len(result["traces"]), 20)
        self.assertTrue(policy.training)
        self.assertFalse(policy.child.training)
        self.assertEqual(random.getstate(), py)
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        torch.testing.assert_close(torch.get_rng_state(), th, atol=0, rtol=0)
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, original[name], atol=0, rtol=0)

    def test_simulation_failure_closes_env_and_restores_rng_and_modes(self):
        policy, env = TinyPolicy().train(), FakeEnv()
        rng = torch.get_rng_state()
        with simulator_patches(env), patch.object(rollout, "adapt_observation", side_effect=RuntimeError("bad observation")):
            with self.assertRaisesRegex(RuntimeError, "bad observation"):
                rollout.rollout_policy(policy, ObservationConfig(num_points=128).contract(), device="cpu")
        self.assertTrue(env.closed)
        self.assertTrue(policy.training)
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)

    def test_zero_first_score_ties_and_improvements(self):
        state = rollout.TrainingRollout(settings_args(rollout_video_episodes=0))
        with tempfile.TemporaryDirectory() as directory:
            for step, rate, expected_best in ((10000, 0., True), (20000, 0., False), (30000, .5, True)):
                result = {"episodes": [{}] * 20, "summary": {"episodes": 20, "success_end_rate": rate,
                                                                         "success_once_rate": rate, "elapsed_seconds": 1.}}
                with patch.object(rollout, "rollout_policy", return_value=result):
                    _, improved, report = state.evaluate(TinyPolicy(), {}, "cpu", step, directory)
                self.assertEqual(improved, expected_best)
                self.assertTrue(Path(report).is_file())
                self.assertFalse(state.due(step))
            self.assertEqual(state.best_step, 30000)
            self.assertEqual(state.best_success_rate, .5)
            restored = rollout.TrainingRollout(settings_args(), state.state_dict())
            self.assertFalse(restored.due(30000))
            self.assertTrue(restored.due(40000))

    def test_failed_attempt_is_not_zero_success_and_retry_preserves_artifacts(self):
        state = rollout.TrainingRollout(settings_args(rollout_video_episodes=0))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(rollout, "rollout_policy", side_effect=RuntimeError("failed")):
                with self.assertRaises(RuntimeError):
                    state.evaluate(TinyPolicy(), {}, "cpu", 10000, directory)
            self.assertIsNone(state.best_success_rate)
            self.assertTrue(state.due(10000))
            failed = Path(directory)/"rollouts/step_00010000/attempt_0001/report.json"
            self.assertEqual(json.loads(failed.read_text())["status"], "failed")
            result = {"episodes": [{}] * 20, "summary": {"success_end_rate": 0., "success_once_rate": 0.}}
            with patch.object(rollout, "rollout_policy", return_value=result):
                _, improved, path = state.evaluate(TinyPolicy(), {}, "cpu", 10000, directory)
            self.assertTrue(improved)
            self.assertIn("attempt_0002", path)
            self.assertEqual(json.loads(failed.read_text())["status"], "failed")

    def test_standalone_calls_same_rollout_with_same_seed_and_statistics(self):
        contract = ObservationConfig(num_points=128).contract()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint_file = directory/"weights.pt"
            checkpoint_file.write_bytes(b"test checkpoint")
            checkpoint = {"contract": contract, "config": {"policy": {}}, "step": 10,
                          "ablation": "D", "pointcloud_input": {}}
            args = SimpleNamespace(episodes=20, max_steps=3, output=directory/"eval.json", save_trace=True,
                                   video_dir=None, save_video=False, video_fps=None, wandb_upload_videos=False,
                                   wandb_mode="disabled", device="cpu", policy_seed=42,
                                   checkpoint=checkpoint_file, raw_weights=False, ablation="D", n_action_steps=None,
                                   control_mode=None, env_id=None, start_seed=1000, reset_policy_seed_per_episode=True)
            with simulator_patches(), patch.object(standalone, "load_policy", return_value=(TinyPolicy(), checkpoint)):
                report = standalone.evaluate(args)
            self.assertEqual(report["success_end_rate"], .5)
            self.assertEqual(report["success_once_rate"], 1.)
            self.assertEqual(len(report["episodes"]), 20)
            trace = json.loads((directory/"eval-trace.json").read_text())
            self.assertEqual(len(trace["episodes"]), 20)


class TrainingTests(unittest.TestCase):
    def create_experiment(self, directory):
        data, config = directory/"data.h5", directory/"config.yaml"
        test_data_contract.DataContractTests().make_data(data)
        config.write_text(yaml.safe_dump({
            "policy": {"horizon": 4, "n_action_steps": 2, "down_dims": [32, 64],
                       "diffusion_step_embed_dim": 16, "num_inference_steps": 1,
                       "pointcloud_num_centers": [16, 4], "pointcloud_num_neighbors": [8, 4]},
            "training": {"seed": 42, "batch_size": 2, "steps": 6, "lr": .0001,
                         "betas": [.95, .999], "weight_decay": .000001, "warmup_steps": 0,
                         "val_ratio": .2, "val_every": 2, "val_batches": 1,
                         "checkpoint_every": 4, "grad_clip": 1.}}))
        return data, config

    def args(self, directory, data, config, steps=6, every=2, resume=None):
        return SimpleNamespace(config=config, data=data, output=directory, steps=steps, batch_size=2,
                               env_id=None, ablation="D", control_mode=None, device="cpu", resume=resume,
                               wandb_mode="disabled", wandb_log_every=10, wandb_name=None,
                               rollout_every=every, rollout_episodes=2, rollout_video_episodes=0)

    def load(self, directory):
        return torch.load(directory/"D/seed_42/last.pt", map_location="cpu", weights_only=True)

    def assert_states_equal(self, left, right):
        for key in ("model", "ema"):
            for name, value in left[key].items():
                torch.testing.assert_close(value, right[key][name], atol=0, rtol=0)
        torch.testing.assert_close(left["sampler_rng"], right["sampler_rng"], atol=0, rtol=0)
        torch.testing.assert_close(left["torch_rng"], right["torch_rng"], atol=0, rtol=0)
        self.assertEqual(left["scheduler"], right["scheduler"])

    def test_training_continues_and_resume_matches_uninterrupted_with_two_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data, config = self.create_experiment(directory)
            with simulator_patches():
                initial = self.args(directory/"continuous", data, config)
                training_entry.train(initial)
                self.assertEqual(initial.wandb_name, "pickcube-v1-D-seed42")
                training_entry.train(self.args(directory/"split", data, config, steps=2))
                checkpoint = directory/"split/D/seed_42/last.pt"
                restored = self.args(directory/"split", data, config, resume=checkpoint)
                restored.rollout_every = restored.rollout_episodes = restored.rollout_video_episodes = None
                restored.wandb_name = "pickcube-v2"
                training_entry.train(restored)
                self.assertEqual(restored.wandb_name, "pickcube-v2-D-seed42")
                training_entry.train(self.args(directory/"no-eval", data, config, every=0))
            full, split, no_eval = [self.load(directory/name) for name in ("continuous", "split", "no-eval")]
            self.assert_states_equal(full, split)
            self.assert_states_equal(full, no_eval)
            self.assertEqual(full["rollout"]["last_eval_step"], 6)
            self.assertEqual(full["rollout"]["best_step"], 2)
            self.assertEqual(split["rollout"], full["rollout"])
            root = directory/"split/D/seed_42"
            self.assertEqual({p.name for p in root.glob("*.pt")}, {"last.pt", "best_success.pt"})
            rows = [json.loads(line) for line in (root/"metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows if "rollout" in r], [2, 4, 6])
            self.assertEqual(len(list(root.glob("rollouts/step_*/attempt_*/report.json"))), 3)

    def test_validation_improvement_does_not_save_and_no_final_unscheduled_rollout(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data, config = self.create_experiment(directory)
            with patch.object(rollout, "rollout_policy", side_effect=AssertionError("not due")), \
                    patch.object(training_entry, "save_checkpoint", wraps=training_entry.save_checkpoint) as save:
                training_entry.train(self.args(directory/"run", data, config, steps=3, every=10000))
            self.assertEqual([call.args[0].name for call in save.call_args_list], ["last.pt"])
            checkpoint = self.load(directory/"run")
            self.assertIsNone(checkpoint["rollout"]["best_success_rate"])
            self.assertEqual(checkpoint["step"], 3)

    def test_failed_rollout_resumes_pending_update_without_extra_training_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data, config = self.create_experiment(directory)
            args = self.args(directory/"run", data, config, steps=2)
            with simulator_patches(fail=True):
                with self.assertRaisesRegex(RuntimeError, "simulator failed"):
                    training_entry.train(args)
            saved = self.load(directory/"run")
            self.assertEqual(saved["step"], 2)
            self.assertEqual(saved["rollout"]["last_eval_step"], 0)
            checkpoint = directory/"run/D/seed_42/last.pt"
            args = self.args(directory/"run", data, config, steps=2, resume=checkpoint)
            with simulator_patches():
                training_entry.train(args)
            saved = self.load(directory/"run")
            self.assertEqual(saved["step"], 2)
            self.assertEqual(saved["rollout"]["last_eval_step"], 2)
            self.assertTrue((directory/"run/D/seed_42/rollouts/step_00000002/attempt_0002/report.json").exists())


if __name__ == "__main__":
    unittest.main()
