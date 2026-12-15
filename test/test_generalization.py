import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np

from bm50.comparison import MeasuredEnv, TrainingWorker
from bm50.curriculum import CourseEnv, DEFAULTS, Progress
from bm50.generalization import SECTORS


class GeneralizationTests(unittest.TestCase):
    config = replace(DEFAULTS, c5=True, c4_guide=True)

    def make(self, cls=CourseEnv, **kwargs):
        env = cls(self.config, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_coverage_and_limits(self):
        env = self.make(TrainingWorker, rank=3)
        seen = set()
        for i in range(16):
            obs, info = env.reset(seed=180+i)
            seen.add(info['pose'])
            center = int(info['pose'][1:])
            self.assertLessEqual(abs((info['azimuth_deg'] - center + 180) % 360 - 180), 22.5)
            self.assertTrue(70 <= info['tilt_deg'] <= 120 and env._base_contact())
            self.assertLessEqual(np.abs(env.model.actuator_forcerange).max(), DEFAULTS.torque_limit_nm)
            self.assertTrue(0 <= info['delay_ms'] <= 20)
            self.assertAlmostEqual(np.linalg.norm(obs[8:11]), 1., places=6)
            self.assertEqual(obs.shape, (17,))
            np.testing.assert_allclose(env.model.geom_friction[:, 0], info['friction'])
        self.assertEqual(seen, set(SECTORS))

    def test_physical_delay_and_reset_isolation(self):
        env = self.make()
        for seed in range(50):
            _, info = env.reset(seed=seed, options={'sector': 'd045'})
            if info['delay_ms']:
                break
        self.assertGreater(env.delay_ms, 0)
        copy = mj.MjData(env.model)
        mj.mj_copyData(copy, env.model, env.data)
        mj.mj_step(env.model, copy, nstep=env.delay_ms)
        copy.ctrl[:] = [env.limits[0], -env.limits[1]]
        mj.mj_step(env.model, copy, nstep=100-env.delay_ms)
        env.step([1, -1])
        np.testing.assert_array_equal(env.data.qpos, copy.qpos)
        baseline = CourseEnv(DEFAULTS, level=4)
        self.addCleanup(baseline.close)
        options = dict(seed=83, options={'pose': 'x90'})
        np.testing.assert_array_equal(env.reset(**options)[0], baseline.reset(**options)[0])
        self.assertEqual(env.delay_ms, 0)
        for key in ('actuator_forcerange', 'geom_friction', 'actuator_dynprm'):
            np.testing.assert_array_equal(getattr(env.model, key), getattr(baseline.model, key))
        env.strength = 0.
        _, initial = env.reset(seed=1)
        self.assertEqual((initial['delay_ms'], initial['push_ms'], initial['response_ms']), (0, 80, 500))

    def test_noisy_snapshot_and_measured_rollout_match(self):
        worker = self.make(TrainingWorker, rank=0, capture=True)
        viewer = self.make()
        measured = self.make(MeasuredEnv)
        opts = dict(seed=112, options={'sector': 'd315'})
        start, params = worker.reset(**opts)
        np.testing.assert_array_equal(measured.reset(**opts)[0], start)
        for i, action in enumerate(([1, 0], [0, -1], [0, 0], [0.25, -0.6])):
            expected = worker.step(action)
            if i == 0:
                np.testing.assert_array_equal(viewer.restore_start(expected[-1]), start)
            for env in (viewer, measured):
                actual = env.step(action)
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-6)
                self.assertAlmostEqual(expected[1], actual[1])
                self.assertEqual(params['noise_seed'], actual[-1]['noise_seed'])

    def test_c5_gate_requires_both_courses_and_all_sectors(self):
        p = Progress(level=5, c5_start=1272832)
        p.record_mix({4: 1., 5: 1.})
        p.record_mix({4: 0.8, 5: 1.})
        self.assertEqual(p.streak, 0)
        p.record_mix({4: 1., 5: p.score([1.] * 7 + [0.8])})
        self.assertEqual(p.streak, 0)
        for _ in range(3):
            p.record_mix({4: 0.9, 5: 0.9})
        self.assertTrue(p.complete)
