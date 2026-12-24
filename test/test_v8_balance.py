import unittest

import numpy as np

from v8.curriculum import Progress
from v8.environment import Q_REF, Settings, V8StandEnv


class BalanceTest(unittest.TestCase):
    def test_independent_handoff_and_replay(self):
        self.assertEqual(Progress(stage='B1').next_stage, 'B2')
        self.assertIsNone(Progress(stage='B2').next_stage)
        self.assertEqual(Progress(stage='W1').next_stage, 'W2')
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), capture=True, stage='B1')
        self.addCleanup(env.close)
        obs, start = env.reset(seed=490059, options={'group': 'swing_left'})
        self.assertGreater(start['initial_tilt_deg'], env.cfg.b1_target_deg)
        self.assertGreaterEqual(min(env._foot_forces()), env.cfg.foot_force_min_n)
        np.testing.assert_array_equal(env.data.qvel, env.balance_source.data.qvel)
        np.testing.assert_array_equal(env.last_target, env.balance_source.last_target)
        self.assertEqual(obs.shape, (24,))
        self.assertIsNone(env.gait)
        action = np.full(6, 0.5)
        after, reward, _, _, info = env.step(action)
        np.testing.assert_allclose(env.last_target, Q_REF + action * env.action_range)
        self.assertEqual(info['milestone_bonus'], 0)
        self.assertFalse(info['is_success'])
        np.testing.assert_allclose(env.restore_start(info), obs)
        replay, replay_reward, *_ = env.step(action)
        np.testing.assert_allclose(after, replay)
        self.assertAlmostEqual(reward, replay_reward)

    def test_moderate_dynamic_handoff(self):
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), capture=True, stage='B2')
        self.addCleanup(env.close)
        obs, start = env.reset(seed=490059, options={'group': 'swing_right'})
        self.assertLessEqual(start['initial_tilt_deg'], 5.0)
        self.assertGreater(np.linalg.norm(env.gyro), 0.3)
        self.assertLessEqual(np.linalg.norm(env.gyro), 1.2)
        self.assertGreaterEqual(min(env._foot_forces()), 3.0)
        np.testing.assert_array_equal(env.data.qvel, env.balance_source.data.qvel)
        self.assertIsNone(env.push)
        self.assertIsNone(env.gait)
        _, reward, _, _, info = env.step(np.zeros(6))
        self.assertEqual(info['rew_linvel_penalty'], 0)
        np.testing.assert_allclose(env.restore_start(info), obs)
        self.assertAlmostEqual(env.step(np.zeros(6))[1], reward)
