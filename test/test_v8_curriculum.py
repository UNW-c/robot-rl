import unittest
from unittest.mock import patch

import numpy as np

from v8.curriculum import BALANCE_ORDER, REQUIRED_STREAK, STAGE_ORDER, STAGES, Progress
from v8.environment import Settings, V8StandEnv, W2_PEAK_CLEARANCE_M


class V8CurriculumTest(unittest.TestCase):
    def test_stage_specs_cover_order(self):
        self.assertEqual(BALANCE_ORDER, ('B1', 'B2'))
        self.assertTrue(set(BALANCE_ORDER).isdisjoint(STAGE_ORDER))
        self.assertCountEqual(STAGES, BALANCE_ORDER + STAGE_ORDER + ('B3.1',))
        self.assertEqual(STAGES['S1'].groups, ('nominal', 'pitch', 'roll', 'joint'))
        self.assertEqual(STAGES['S2'].groups, ('pitch', 'roll', 'joint', 'combined'))
        self.assertEqual(len(STAGES['S3'].groups), 4)
        self.assertEqual(STAGES['W1'].groups, ('lean_left', 'lean_right', 'center'))
        self.assertEqual(STAGES['W1'].obs_dim, 24)
        self.assertEqual(STAGES['W1'].hold_ms, 200)
        self.assertEqual(STAGES['W2'].groups, ('swing_left', 'swing_right'))
        self.assertEqual(STAGES['W2'].obs_dim, 26)

    def test_streak_requires_three_and_confirmation(self):
        progress = Progress(stage='S2')
        spec = STAGES['S2']
        passing = {group: 1.0 for group in spec.groups}
        score, eligible = progress.record(passing)
        self.assertEqual(score, 1.0)
        self.assertFalse(eligible)
        self.assertEqual(progress.streak, 1)
        progress.record(passing)
        score, eligible = progress.record(passing)
        self.assertTrue(eligible)
        self.assertEqual(progress.streak, REQUIRED_STREAK)
        passed, gate_score = progress.confirm(passing)
        self.assertTrue(passed)
        self.assertEqual(gate_score, 1.0)
        self.assertEqual(progress.passed_stages, ['S2'])
        self.assertTrue(progress.awaiting_review)
        self.assertEqual(progress.next_stage, 'S3')

    def test_weak_group_resets_streak(self):
        progress = Progress(stage='S2')
        spec = STAGES['S2']
        passing = {group: 1.0 for group in spec.groups}
        progress.record(passing)
        weak = dict(passing, roll=0.5)
        score, eligible = progress.record(weak)
        self.assertEqual(score, 0.5)
        self.assertFalse(eligible)
        self.assertEqual(progress.streak, 0)

    def test_failed_confirmation_resets_streak(self):
        progress = Progress(stage='S2')
        spec = STAGES['S2']
        passing = {group: 1.0 for group in spec.groups}
        for _ in range(REQUIRED_STREAK):
            _, eligible = progress.record(passing)
        self.assertTrue(eligible)
        failed = dict(passing, pitch=0.8)
        passed, score = progress.confirm(failed)
        self.assertFalse(passed)
        self.assertEqual(score, 0.8)
        self.assertEqual(progress.streak, 0)
        self.assertFalse(progress.awaiting_review)
        self.assertNotIn('S2', progress.passed_stages)

    def test_auto_advance_and_final_complete(self):
        progress = Progress(stage='S1')
        spec = STAGES['S1']
        passing = {group: 1.0 for group in spec.groups}
        for _ in range(REQUIRED_STREAK):
            progress.record(passing)
        self.assertTrue(progress.confirm(passing)[0])
        self.assertTrue(progress.advance_auto())
        self.assertEqual(progress.stage, 'S2')
        self.assertEqual(progress.streak, 0)
        self.assertFalse(progress.awaiting_review)
        progress.override_stage('S3')
        s3 = {group: 1.0 for group in STAGES['S3'].groups}
        for _ in range(REQUIRED_STREAK):
            progress.record(s3)
        self.assertTrue(progress.confirm(s3)[0])
        self.assertFalse(progress.complete)
        self.assertEqual(progress.next_stage, 'W1')
        progress.override_stage('W1')
        w1 = {group: 1.0 for group in STAGES['W1'].groups}
        for _ in range(REQUIRED_STREAK):
            progress.record(w1)
        self.assertTrue(progress.confirm(w1)[0])
        self.assertFalse(progress.complete)
        self.assertEqual(progress.next_stage, 'W2')
        progress.override_stage('W2')
        w2 = {group: 1.0 for group in STAGES['W2'].groups}
        for _ in range(REQUIRED_STREAK):
            progress.record(w2)
        self.assertTrue(progress.confirm(w2)[0])
        self.assertEqual(progress.next_stage, 'W3.0')
        self.assertTrue(progress.advance_auto())
        for _ in range(REQUIRED_STREAK):
            progress.record(w2)
        self.assertTrue(progress.confirm(w2)[0])
        self.assertEqual(progress.next_stage, 'W3.1')
        self.assertTrue(progress.advance_auto())
        for _ in range(REQUIRED_STREAK):
            progress.record(w2)
        self.assertTrue(progress.confirm(w2)[0])
        self.assertEqual(progress.next_stage, 'W3')
        self.assertTrue(progress.advance_auto())
        w3 = {group: 1.0 for group in STAGES['W3'].groups}
        for _ in range(REQUIRED_STREAK):
            progress.record(w3)
        self.assertTrue(progress.confirm(w3)[0])
        self.assertTrue(progress.complete)
        self.assertIsNone(progress.next_stage)
        self.assertFalse(progress.advance_auto())

    def test_progress_roundtrip(self):
        progress = Progress(stage='S2', streak=2, checks=4, passed_stages=['S1'])
        restored = Progress.from_dict(progress.to_dict())
        self.assertEqual(restored.stage, 'S2')
        self.assertEqual(restored.streak, 2)
        self.assertEqual(restored.passed_stages, ['S1'])


class V8StageEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Settings()

    def test_s2_combined_reset_has_spin_and_is_valid(self):
        env = V8StandEnv(self.cfg, stage='S2')
        try:
            _, info = env.reset(seed=13, options={'group': 'combined'})
            self.assertEqual(info['stage'], 'S2')
            self.assertTrue(np.isfinite(env.data.qpos).all())
            self.assertLess(info['initial_tilt_deg'], 5.0)
            self.assertAlmostEqual(float(np.linalg.norm(env.data.qvel[3:6])), 0.5, places=2)
            self.assertGreater(env.data.qpos[2], 0.18)
        finally:
            env.close()

    def test_s3_push_is_configured_and_physical(self):
        env = V8StandEnv(self.cfg, stage='S3')
        try:
            env.reset(seed=17, options={'group': 'push_x+'})
            self.assertIsNotNone(env.push)
            self.assertEqual(env.push['direction'], (1.0, 0.0))
            self.assertEqual(env.push['force_n'], 1.5)
            self.assertEqual(env.push['start_ms'], 1000)
            max_tilt = 0.0
            for _ in range(140):
                _, _, terminated, truncated, info = env.step(np.zeros(6))
                max_tilt = max(max_tilt, info['tilt_deg'])
                if terminated or truncated:
                    break
            self.assertTrue(np.isfinite(env.data.qpos).all())
            self.assertGreater(env.push['force_n'], 0.0)
            self.assertAlmostEqual(float(np.abs(env.data.xfrc_applied).max()), 0.0, places=6)
            self.assertGreater(max_tilt, 0.0)
        finally:
            env.close()

    def test_w1_pose_derived_target_and_reward(self):
        env = V8StandEnv(self.cfg, stage='W1')
        try:
            obs, info = env.reset(seed=23, options={'group': 'lean_left'})
            self.assertEqual(obs.shape, (24,))
            self.assertEqual(info['stage'], 'W1')
            self.assertGreater(info['target_left_ratio'], 0.52)
            for _ in range(20):
                obs, _, terminated, truncated, info = env.step(np.zeros(6))
                if terminated or truncated:
                    break
            self.assertGreater(info['rew_shift'], 0.0)
            obs, info = env.reset(seed=23, options={'group': 'lean_right'})
            self.assertLess(info['target_left_ratio'], 0.48)
            obs, info = env.reset(seed=23, options={'group': 'center'})
            self.assertAlmostEqual(info['target_left_ratio'], 0.5, delta=0.02)
            steps = 0
            while steps < 100:
                obs, _, terminated, truncated, info = env.step(np.zeros(6))
                steps += 1
                if terminated or truncated or info['is_success']:
                    break
            self.assertTrue(info['is_success'], info)
            self.assertFalse(terminated)
            self.assertGreater(info['rew_shift'], 0.0)
        finally:
            env.close()

    def test_w1_capture_restores_pose_target(self):
        env = V8StandEnv(self.cfg, capture=True, stage='W1')
        try:
            env.reset(seed=29, options={'group': 'lean_left'})
            _, _, _, _, info = env.step(np.zeros(6))
            self.assertGreater(info['target_left_ratio'], 0.52)
            branch = V8StandEnv(self.cfg, capture=True, stage='W1')
            try:
                obs = branch.restore_start(info)
                self.assertEqual(obs.shape, (24,))
                self.assertTrue(np.isfinite(obs).all())
                self.assertAlmostEqual(branch.target_left_ratio, info['target_left_ratio'])
            finally:
                branch.close()
        finally:
            env.close()

    def test_w2_shape_reward_peaks_when_swing_knee_matches(self):
        env = V8StandEnv(self.cfg, stage='W2')
        self.addCleanup(env.close)

        def matching_reference(key, phase):
            if key == 'clearance_mm':
                return 0.0
            if key == 'knee_deg':
                return np.degrees(env.data.joint(knee).qpos[0])
            features = ('leg_length_mm', 'leg_lat_deg', 'leg_sag_deg')
            return env._leg_features(env.swing_side)[features.index(key)]

        for group, knee in [('swing_left', 'L_knee_pitch'), ('swing_right', 'R_knee_pitch')]:
            with self.subTest(group=group):
                env.reset(seed=0, options={'group': group})
                prep = np.array([0.02, -0.15, 0.22, 0.13, -0.1, -0.32])
                lift = np.array([-0.6, 0.6, -1, 0.6, -0.5, 1])
                with patch.object(env, '_reference_value', matching_reference):
                    for action in [np.zeros(6)] * 20 + [prep] * 5 + [lift] * 7:
                        info = env.step(action if group == 'swing_left' else np.roll(action, 3))[4]
                self.assertNotAlmostEqual(env.data.joint('L_knee_pitch').qpos[0],
                                          env.data.joint('R_knee_pitch').qpos[0])
                self.assertGreater(info['swing_clearance_mm'], 5.0)
                progress = min(1.0, info['swing_clearance_mm'] / (1000 * W2_PEAK_CLEARANCE_M))
                expected = self.cfg.w_gait_shape * self.cfg.period_ms / 1000.0 * progress
                self.assertAlmostEqual(info['rew_gait_shape'], expected, places=10)

    def test_w2_dynamic_band_ends_after_swing_and_preserves_fall_limit(self):
        env = V8StandEnv(self.cfg, stage='W2')
        self.addCleanup(env.close)
        env.reset(seed=0, options={'group': 'swing_left'})
        for _ in range(39):
            env.step(np.zeros(6))
        with patch.object(env, '_tilt_deg', return_value=6.0):
            during = env.step(np.zeros(6))[4]
            after = env.step(np.zeros(6))[4]
        self.assertAlmostEqual(during['rew_upright'], 0.01)
        self.assertLess(after['rew_upright'], during['rew_upright'])
        env.reset(seed=0, options={'group': 'swing_left'})
        with patch.object(env, '_tilt_deg', return_value=21.0):
            _, reward, terminated, _, info = env.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertEqual(info['outcome'], 'Fall')
        self.assertLess(reward, 0.0)

    def test_w2_unsupported_clearance_does_not_earn_shape(self):
        env = V8StandEnv(self.cfg, stage='W2')
        self.addCleanup(env.close)
        env.reset(seed=0, options={'group': 'swing_left'})
        for _ in range(25):
            env.step(np.zeros(6))
        with patch.object(env, '_foot_forces', return_value=(0, 0)), \
                patch.object(env, '_foot_clearance', return_value=W2_PEAK_CLEARANCE_M):
            env.step(np.zeros(6))
            info = env.step(np.zeros(6))[4]
        self.assertEqual(info['rew_gait_shape'], 0.0)

    def test_w2_train_and_eval_share_loaded_start(self):
        env = V8StandEnv(self.cfg, stage='W2')
        self.addCleanup(env.close)
        for seed in (0, 3, 17):
            train, _ = env.reset(seed=seed)
            for group in STAGES['W2'].groups:
                obs, _ = env.reset(seed=seed, options={'group': group})
                np.testing.assert_allclose(obs[:-2], train[:-2])
                self.assertGreaterEqual(min(env._foot_forces()), self.cfg.foot_force_min_n)
                self.assertEqual(env.elapsed, 0)
                for _ in range(40):
                    info = env.step(np.zeros(6))[4]
                    self.assertFalse(info['swing_unloaded'])
                    self.assertEqual(info['rew_gait_shape'], 0.0)
                    self.assertEqual(info['milestone_bonus'], 0.0)

    def test_w2_unload_requires_sustained_opposite_support(self):
        env = V8StandEnv(self.cfg, stage='W2')
        self.addCleanup(env.close)
        env.reset(seed=9, options={'group': 'swing_right'})
        forces = [(0, 0), (0, 0), (25, 0), (25, 0), (25, 0)]
        with patch.object(env, '_foot_forces', side_effect=forces):
            events = [env.step(np.zeros(6))[4]['milestone_bonus'] for _ in forces]
        self.assertEqual(events, [0, 0, 0, 0.5, 0])

    def test_w2_observation_side_and_capture(self):
        env = V8StandEnv(self.cfg, stage='W2')
        try:
            obs, info = env.reset(seed=31, options={'group': 'swing_left'})
            self.assertEqual(obs.shape, (26,))
            self.assertAlmostEqual(float(obs[-2]), 1.0)
            self.assertAlmostEqual(float(obs[-1]), 0.0)
            self.assertEqual(info['swing_side'], 1)
            self.assertAlmostEqual(info['target_left_ratio'], 0.0)
            obs, info = env.reset(seed=31, options={'group': 'swing_right'})
            self.assertAlmostEqual(float(obs[-2]), -1.0)
            self.assertEqual(info['swing_side'], -1)
            self.assertAlmostEqual(info['target_left_ratio'], 1.0)
            env_capture = V8StandEnv(self.cfg, capture=True, stage='W2')
            try:
                start, _ = env_capture.reset(seed=31, options={'group': 'swing_left'})
                _, _, _, _, cap_info = env_capture.step(np.zeros(6))
                self.assertEqual(cap_info['swing_side'], 1)
                branch = V8StandEnv(self.cfg, capture=True, stage='W2')
                try:
                    branch_obs = branch.restore_start(cap_info)
                    np.testing.assert_allclose(branch_obs, start, atol=1e-7)
                    self.assertEqual(branch_obs.shape, (26,))
                    self.assertEqual(branch.swing_side, 1)
                finally:
                    branch.close()
            finally:
                env_capture.close()
        finally:
            env.close()

    def test_s3_capture_restores_push(self):
        env = V8StandEnv(self.cfg, capture=True, stage='S3')
        try:
            env.reset(seed=19, options={'group': 'push_y-'})
            _, _, _, _, info = env.step(np.zeros(6))
            self.assertEqual(info['push']['direction'], (0.0, -1.0))
            branch = V8StandEnv(self.cfg, capture=True, stage='S3')
            try:
                branch.restore_start(info)
                self.assertEqual(branch.push['direction'], (0.0, -1.0))
                _, _, _, _, branch_info = branch.step(np.zeros(6))
                self.assertIn('frame', branch_info)
            finally:
                branch.close()
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
