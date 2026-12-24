import unittest

import numpy as np

from v8.bird_gait import BirdGait
from v8.environment import Settings, V8StandEnv
from v8.gait_demo import GaitDemo


class BirdGaitTest(unittest.TestCase):
    def test_w3_allows_motion_and_requires_every_step(self):
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage='W3')
        self.addCleanup(env.close)
        for group in ('swing_left', 'swing_right'):
            obs, _ = env.reset(seed=0, options={'group': group})
            self.assertEqual(obs.shape, (28,))
            sides = []
            while True:
                _, _, end, timeout, info = env.step(np.zeros(6))
                self.assertEqual(info['rew_linvel_penalty'], 0)
                if info['completed_steps'] > len(sides):
                    sides.append(info['swing_side'])
                if end or timeout:
                    break
            self.assertEqual(sides, [1, -1] * 6 if group == 'swing_left' else [-1, 1] * 6)
            self.assertGreater(info['dx_mm'], 50)
            self.assertTrue(info['is_success'])

    def test_w3_standing_cannot_pass(self):
        from unittest.mock import patch
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage='W3')
        self.addCleanup(env.close)
        env.reset(seed=0)
        with patch.object(BirdGait, 'action', return_value=np.zeros(6)):
            while True:
                _, _, end, timeout, info = env.step(np.zeros(6))
                if end or timeout:
                    break
        self.assertEqual(info['completed_steps'], 0)
        self.assertEqual(info['outcome'], 'Missed step')

    def test_alternating_support_and_landing(self):
        demo = GaitDemo(BirdGait(), 4)
        self.addCleanup(demo.env.close)
        for side in (1, -1):
            landed, fall, minimum, *_ = demo.run(0, side)
            self.assertFalse(fall)
            self.assertEqual(landed, 4)
            self.assertGreaterEqual(minimum, 5.0)

    def test_zero_residual_reproduces_single_step_and_stops(self):
        env = V8StandEnv(Settings(torque_mode='bm50-peak', w2_residual_scale=0.2), stage='W2')
        self.addCleanup(env.close)
        for group in ('swing_left', 'swing_right'):
            env.reset(seed=0, options={'group': group})
            while True:
                _, _, fall, done, info = env.step(np.zeros(6))
                if env.elapsed > 320:
                    np.testing.assert_array_equal(env.last_action, np.zeros(6))
                if fall or done:
                    break
            self.assertEqual(info['outcome'], 'PASS')
