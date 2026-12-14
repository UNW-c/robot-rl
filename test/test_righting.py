import unittest

import mujoco as mj
import numpy as np
from stable_baselines3.common.env_checker import check_env

from bm50.environment import POSES, RightingEnv, Settings, imu_up_from_euler


class RightingTests(unittest.TestCase):
    def test_push_ends_in_grounded_side_fall(self):
        env = RightingEnv()
        expected = {'x90': (0, 1), 'x-90': (0, -1), 'y90': (-1, 0), 'y-90': (1, 0)}
        self.assertEqual(set(POSES), set(expected))
        for pose, direction in expected.items():
            obs, info = env.reset(seed=7, options={'pose': pose})
            self.assertGreater(obs[8:10] @ direction, 0.8)
            self.assertTrue(70 <= info['tilt_deg'] <= 120)
            self.assertTrue(env._base_contact())
            self.assertTrue(6 <= info['push_n'] <= 8)
            np.testing.assert_array_equal(env.data.xfrc_applied, 0)
            self.assertAlmostEqual(env.data.time, 0.7)
            self.assertEqual(env.elapsed, 0)
            repeated, _ = env.reset(seed=7, options={'pose': pose})
            np.testing.assert_array_equal(repeated, obs)
        with self.assertRaises(ValueError):
            env.reset(options={'pose': 'x180'})
        with self.assertRaises(ValueError):
            RightingEnv(poses=('x180',))

    def test_sensor_only_observation(self):
        env = RightingEnv()
        check_env(env)
        env.reset(seed=7)
        obs, *_ = env.step([1, -1])
        d = env.data
        expected = np.r_[d.sensor('accelerometer').data / 9.81, d.sensor('gyro').data / 10,
                         d.sensor('A0_jointpos').data / np.deg2rad(110),
                         d.sensor('A1_jointpos').data / np.deg2rad(120)]
        np.testing.assert_allclose(obs[:8], expected, atol=1e-7)
        np.testing.assert_allclose(obs[8:], d.site('imu_site').xmat[6:9], atol=1e-7)
        d.qvel[:] = 100
        d.qpos[:] = 0
        d.xmat[:] = 0
        np.testing.assert_array_equal(obs, env._observe())

    def test_imu_up_for_fallen_poses(self):
        env = RightingEnv()
        for pose, roll, pitch in [('x90', 90, 0), ('x-90', -90, 0), ('y90', 0, 90),
                                  ('y-90', 0, -90)]:
            with self.subTest(pose=pose):
                mj.mj_resetDataKeyframe(env.model, env.data, env.model.key(pose).id)
                mj.mj_forward(env.model, env.data)
                obs = env._observe()
                np.testing.assert_allclose(obs[8:], imu_up_from_euler(roll, pitch), atol=1e-7)

    def test_heading_and_angle_wrap(self):
        env = RightingEnv()
        env.reset(seed=7)
        for yaw in (0, 125, -175):
            mj.mju_euler2Quat(env.data.qpos[3:7], np.deg2rad([yaw, 37, -64]), 'zyx')
            mj.mj_forward(env.model, env.data)
            np.testing.assert_allclose(env._observe()[8:], imu_up_from_euler(-64, 37), atol=1e-7)
        delta = imu_up_from_euler(179, 0) - imu_up_from_euler(-179, 0)
        self.assertLess(np.linalg.norm(delta), 0.035)

    def test_reference_and_joint_response(self):
        env = RightingEnv()
        env.reset(seed=7)
        mj.mj_resetData(env.model, env.data)
        env.data.qpos[2] = 1
        env.model.opt.gravity[:] = 0
        mj.mj_forward(env.model, env.data)
        # Isolate servo response from ground contact and gravity.
        target = np.deg2rad(30)
        for _ in range(10):
            env.step(target / env.limits)
        np.testing.assert_allclose(env.data.act / target, 0.95, atol=1e-5)
        np.testing.assert_allclose(env.data.qpos[7:] / target, 0.95, atol=0.02)
        env.model.opt.gravity[2] = -9.81
        env.reset(seed=7)
        np.testing.assert_array_equal(env.data.act, env.data.ctrl)

    def test_immediate_response_and_torque_cap(self):
        env = RightingEnv(Settings(period_ms=1))
        env.reset(options={'pose': 'y90', 'jitter_deg': 0})
        mj.mj_resetData(env.model, env.data)
        env.data.qpos[2] = 1
        mj.mj_forward(env.model, env.data)
        peak = np.zeros(2)
        for i in range(1000):
            env.step([1, -1] if i < 500 else [-1, 1])
            if i == 0:
                self.assertTrue(np.all(env.data.qvel[6:] * [1, -1] > 0))
            peak = np.maximum(peak, np.abs(env.data.qfrc_actuator[6:]))
        self.assertTrue(np.all(peak <= 0.423 + 1e-12))
        self.assertTrue(np.all(peak > 0.060))

    def test_peak_training_and_historical_replay(self):
        old = {'include_attitude': True, 'push_ms': 80}
        for cfg, cap in [(Settings(), 0.423), (Settings.from_saved(old), 0.060),
                         (Settings.from_saved(old, resume_training=True), 0.423)]:
            env = RightingEnv(cfg)
            np.testing.assert_allclose(np.rad2deg(env.limits), [110, 120])
            for sign in (-1, 1):
                # A large tracking error requests more torque than either limit permits.
                mj.mj_resetData(env.model, env.data)
                env.data.qpos[2] = 1
                env.data.act[:] = env.data.ctrl[:] = sign * env.limits
                mj.mj_step(env.model, env.data)
                np.testing.assert_allclose(env.data.qfrc_actuator[6:], [sign * cap] * 2,
                                           atol=1e-12, rtol=0)

    def test_hold_and_timeout(self):
        env = RightingEnv(Settings(episode_ms=1100))
        env.reset(options={'jitter_deg': 0})
        mj.mj_resetData(env.model, env.data)
        mj.mj_forward(env.model, env.data)
        for step in range(10):
            _, _, done, timeout, _ = env.step([0, 0])
            self.assertEqual(done, step == 9)
            self.assertFalse(timeout)
        env.reset(options={'pose': 'x90', 'jitter_deg': 0})
        for _ in range(22):
            _, _, done, timeout, _ = env.step([0, 0])
            self.assertFalse(done)
        self.assertTrue(timeout)
