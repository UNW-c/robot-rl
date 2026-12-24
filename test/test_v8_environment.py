import unittest

import numpy as np

from v8.environment import EVAL_GROUPS, TORQUE_LIMIT, V8StandEnv, Settings


class V8StandEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Settings()
        cls.env = V8StandEnv(cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_reset_starts_upright_with_clearance(self):
        obs, info = self.env.reset(seed=7, options={'group': 'nominal'})
        self.assertEqual(obs.shape, (24,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertLess(info['initial_tilt_deg'], 0.5)
        self.assertLess(info['initial_joint_error_max_deg'], 0.1)
        self.assertAlmostEqual(self.env.data.qpos[2], 0.1904, delta=0.005)
        lfz, rfz = self.env._foot_forces()
        self.assertGreater(lfz + rfz, 10.0)

    def test_nominal_reset_is_reproducible(self):
        first, _ = self.env.reset(seed=123, options={'group': 'pitch'})
        qpos = self.env.data.qpos.copy()
        second, _ = self.env.reset(seed=123, options={'group': 'pitch'})
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(qpos, self.env.data.qpos)

    def test_zero_action_holds_standing_pose(self):
        obs, info = self.env.reset(seed=11, options={'group': 'nominal'})
        self.assertLess(info['initial_tilt_deg'], 0.5)
        terminated = truncated = False
        steps = 0
        info = {}
        while not (terminated or truncated) and steps < 500:
            action = self.env.action_space.sample() * 0.0
            obs, _, terminated, truncated, info = self.env.step(action)
            steps += 1
        self.assertTrue(terminated and info['is_success'], info)
        self.assertLessEqual(steps * self.cfg.period_ms, 4000)
        self.assertLess(info['tilt_deg'], 2.0)
        self.assertLess(info['joint_error_max_deg'], 2.0)
        self.assertGreater(info['rew_upright'], 0.005)

    def test_training_reset_uses_train_group(self):
        self.env.reset(seed=51)
        self.assertEqual(self.env.group, 'train')
        self.assertGreater(self.env.data.qpos[7], -1.0)
        self.assertTrue(np.isfinite(self.env.data.qpos).all())

    def test_actions_respect_torque_limit_and_observation_shape(self):
        self.env.reset(seed=21, options={'group': 'train'})
        rng = np.random.default_rng(21)
        for _ in range(80):
            obs, reward, terminated, truncated, info = self.env.step(rng.uniform(-1, 1, 6))
            self.assertEqual(obs.shape, (24,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(np.isfinite(reward))
            self.assertTrue(np.all(np.abs(self.env.data.ctrl) <= TORQUE_LIMIT + 1e-9))
            if terminated or truncated:
                break

    def test_bm50_peak_reaches_actuators_without_changing_roll_or_rated_env(self):
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage='W2')
        self.addCleanup(env.close)
        env.reset(seed=4)
        expected = np.array([TORQUE_LIMIT[0], 0.423 * 24 * 0.7396, 0.423 * 24 * 0.7396] * 2)
        np.testing.assert_allclose(env.model.actuator_ctrlrange[:, 1], expected)
        np.testing.assert_allclose(env.model.actuator_ctrlrange[:, 0], -expected)
        np.testing.assert_allclose(self.env.model.actuator_ctrlrange[:, 1], TORQUE_LIMIT)
        info = env.step(np.ones(6))[4]
        self.assertTrue(np.all(info['peak_torque'][[1, 2, 4, 5]] > 1.065024))
        self.assertTrue(np.all(info['peak_torque'] <= expected + 1e-8))

    def test_capture_frame_is_available(self):
        env = V8StandEnv(self.cfg, capture=True)
        try:
            env.reset(seed=31)
            _, _, _, _, info = env.step(np.zeros(6))
            self.assertIn('frame', info)
            start, current, target, torque, elapsed, reward = info['frame']
            self.assertEqual(start.shape, (env.model.nq,))
            self.assertEqual(current.shape, (env.model.nq,))
            self.assertEqual(target.shape, (6,))
            self.assertEqual(torque.shape, (6,))
            self.assertEqual(elapsed, self.cfg.period_ms)
            self.assertTrue(np.isfinite(reward))
            self.assertIn('initial', info)
            branch = V8StandEnv(self.cfg, capture=True)
            try:
                obs = branch.restore_start(info)
                self.assertEqual(obs.shape, (24,))
                self.assertTrue(np.isfinite(obs).all())
                _, _, _, _, branch_info = branch.step(np.zeros(6))
                self.assertIn('frame', branch_info)
            finally:
                branch.close()
        finally:
            env.close()

    def test_all_eval_groups_reset_inside_small_perturbation(self):
        for group in EVAL_GROUPS:
            obs, info = self.env.reset(seed=41, options={'group': group})
            self.assertTrue(np.isfinite(obs).all())
            self.assertLess(info['initial_tilt_deg'], 1.1)
            self.assertLessEqual(info['initial_joint_error_max_deg'], 1.01)


if __name__ == '__main__':
    unittest.main()
