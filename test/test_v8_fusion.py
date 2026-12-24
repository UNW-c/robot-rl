import unittest

import numpy as np

from v8.environment import Settings
from v8.fusion_preview import BalancePriority, FusionEnv


class FusionTest(unittest.TestCase):
    def test_direction_and_latch(self):
        gate = BalancePriority(Settings())
        self.assertFalse(gate.update(5, 1, 0, False))
        self.assertTrue(gate.update(5, 1, 1, False))
        self.assertTrue(gate.update(1, 0, 0, False))

    def test_preparation_override_and_same_side_retry(self):
        env = FusionEnv(Settings(torque_mode='bm50-peak'), stage='W3.1')
        self.addCleanup(env.close)
        env.reset(seed=490059, options={'group': 'swing_left'})
        while env.elapsed < env.step_start_ms:
            env.step(np.zeros(6))
        side = env.swing_side
        env.priority.active = True
        for _ in range(30):
            _, _, done, timeout, info = env.step(np.zeros(6))
            self.assertFalse(done or timeout or info['guided'])
            np.testing.assert_array_equal(env.last_action, np.zeros(6))
            if env.finish_tick(info):
                break
        self.assertFalse(env.priority.active)
        self.assertEqual(env.completed_steps, 0)
        self.assertEqual(env.swing_side, side)
        self.assertEqual(env.step_start_ms, env.elapsed)
