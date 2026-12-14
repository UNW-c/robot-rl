import unittest

import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env

from bm50.curriculum import CourseEnv, POSES, Progress
from bm50.exploration import RightingPolicy
from bm50.training_view import Comparison


class CurriculumTests(unittest.TestCase):
    def test_sampled_and_reevaluated_likelihoods_match(self):
        env = CourseEnv()
        policy = RightingPolicy(env.observation_space, env.action_space, lambda _: 0.0003)
        obs = torch.zeros(4, 17)
        obs[:, 10] = torch.tensor([1., 0.99, 0.65, 0.])
        policy.set_course(4)
        with torch.no_grad():
            actions, _, probs = policy(obs)
            _, shuffled, _ = policy.evaluate_actions(obs.flip(0), actions.flip(0))
            torch.testing.assert_close(probs, shuffled.flip(0))
            sigma = policy.get_distribution(obs).distribution.stddev * torch.tensor([110., 120.])
            torch.testing.assert_close(sigma[0], torch.tensor([0.8, 0.8]))
            torch.testing.assert_close(sigma[-1], torch.tensor([22., 22.]))
            self.assertTrue(torch.all(sigma[1:] > sigma[:-1]))
            policy.set_course(2)
            torch.testing.assert_close(policy.sigma_deg(obs)[-1], torch.tensor([4., 4.]))

    def test_training_and_comparison_share_dynamic_start(self):
        env = CourseEnv(level=3, capture=True)
        policy = RightingPolicy(env.observation_space, env.action_space, lambda _: 0.0003)
        viewer = Comparison(env.cfg, 3, policy)
        viewer.set_best(policy)
        obs, _ = env.reset(seed=8, options={'pose': 'y90'})
        for t in range(4):
            action = policy.predict(obs, deterministic=True)[0]
            next_obs, _, _, _, info = env.step(action)
            viewer.feed(info, policy, 3, 256 - t, torch.tensor(obs))
            viewer.advance()
            for sample in viewer.samples:
                np.testing.assert_allclose(sample.playing.popleft()[1], env.data.qpos, atol=1e-9)
            obs = next_obs

    def test_origins_and_observations(self):
        env = CourseEnv()
        check_env(env)
        for env.level in range(1, 6):
            for pose in POSES:
                obs, info = env.reset(seed=10050, options={'pose': pose})
                self.assertEqual(obs.shape, (17,))
                lo, hi = [(0, 0), (0, 20), (0, 50), (70, 120), (70, 120)][env.level - 1]
                self.assertTrue(lo <= info['tilt_deg'] <= hi + 1e-6)
                if env.level == 3:
                    self.assertGreater(np.linalg.norm(env.gyro), 0.5)
                obs, *_ = env.step([0.5, -0.5])
                np.testing.assert_allclose(obs[11:13], env.data.qvel[6:] / 10, atol=1e-6)
                np.testing.assert_allclose(obs[13:15], [0.5, -0.5])
                np.testing.assert_allclose(obs[15:], env.data.act / env.limits, atol=1e-6)

    def test_home_and_uninterrupted_hold_required(self):
        env = CourseEnv(level=1)
        env.reset(seed=10)
        for _ in range(25):
            _, _, done, _, _ = env.step([0.45, 0])
            self.assertFalse(done)
        self.assertEqual(env.held, 0)
        for _ in range(40):
            _, _, done, _, _ = env.step([0, 0])
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(env.held, 2000)

    def test_gate_resets_on_weak_direction(self):
        state = Progress(level=4)
        for _ in range(2):
            state.record([1] * 4)
        state.record([1, 1, 1, 0.8])
        self.assertEqual((state.level, state.streak), (4, 0))
        for _ in range(3):
            state.record([0.9] * 4)
        self.assertEqual((state.level, state.streak), (5, 0))
        self.assertFalse(state.complete)
