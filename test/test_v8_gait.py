import unittest

import numpy as np

from v8.bird_gait import BirdGait
from v8.environment import Settings, V8StandEnv
from v8.gait_demo import GaitDemo


class BirdGaitTest(unittest.TestCase):
    def test_recovery_needs_return_not_just_slowing_far_from_reference(self):
        from v8.environment import LandingRecovery
        cfg = Settings(active_recovery=True)
        score = LandingRecovery(cfg, 4.25, 0.75)
        self.assertEqual(score.advance(4.54, 0.27, False), (0, 0, 0))
        self.assertGreater(score.advance(2, 0.6, False)[0], 0)
        self.assertGreater(score.advance(2, 0.1, False)[1], 0)
        score.advance(4, 0.7, False)
        self.assertEqual(score.advance(2, 0.1, False), (0, 0, 0))
        self.assertGreater(score.advance(2, 0.1, True)[2], score.quality(4.54, 0.27))

    def test_active_training_skips_both_pulses_but_preserves_return(self):
        from v8.train import LandingStart
        cfg = Settings(torque_mode='bm50-peak', active_recovery=True)
        env = LandingStart(V8StandEnv(cfg, stage='W3.1', capture=True))
        self.addCleanup(env.close)
        env.reset(seed=490059, options={'group': 'swing_right'})
        frames = []
        total = 0.0
        while True:
            self.assertTrue(env.unwrapped.recontacted)
            _, reward, done, timeout, info = env.step(np.zeros(6))
            total += reward
            frames.extend(info.get('guided_frames', []))
            frames.append(info)
            if done or timeout:
                break
        self.assertEqual([i['swing_side'] for i in frames if i['handoff_quality'] > 0], [-1, 1])
        self.assertEqual(len(frames)*cfg.period_ms, env.unwrapped.elapsed)
        self.assertAlmostEqual(total, sum(i['reward_total'] for i in frames))

    def test_w31_returns_control_to_generator_on_each_swing(self):
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage='W3.1')
        self.addCleanup(env.close)
        env.reset(seed=490059, options={'group': 'swing_right'})
        handoffs = []
        for _ in range(env.cfg.episode_ms // env.cfg.period_ms):
            guided = not env.recontacted
            pulse = env.gait.action(env.elapsed - env.step_start_ms + env.gait.start_ms,
                                    env.swing_side, 1)
            _, _, done, timeout, info = env.step(np.ones(6) if guided else np.zeros(6))
            self.assertEqual(info['guided'], guided)
            if guided:
                np.testing.assert_array_equal(env.last_action, pulse)
                if info['recontacted']:
                    handoffs.append(info['swing_side'])
            if done or timeout:
                break
        self.assertEqual(handoffs, [-1, 1])
        self.assertEqual(env.completed_steps, 2)
        self.assertFalse(Settings.from_saved({}).w31_landing_only)

    def test_w30_training_starts_at_live_landing_and_replays_full_step(self):
        from v8.train import LandingStart
        cfg = Settings(torque_mode='bm50-peak')
        train = LandingStart(V8StandEnv(cfg, capture=True, stage='W3.0'))
        replay = V8StandEnv(cfg, stage='W3.0')
        self.addCleanup(train.close)
        self.addCleanup(replay.close)
        for group in ('swing_left', 'swing_right'):
            landing, meta = train.reset(seed=490059, options={'group': group})
            self.assertEqual(landing.shape, (28,))
            self.assertTrue(train.unwrapped.recontacted)
            self.assertEqual(train.unwrapped.completed_steps, 0)
            action = np.ones(6)
            obs, _, _, _, info = train.step(action)
            intro = info['guided_frames']
            self.assertEqual(len(intro) * cfg.period_ms, meta['landing_ms'])
            replay.restore_start(intro[0])
            for _ in intro:
                previous, reward, _, _, step = replay.step(-action)
                self.assertTrue(step['guided'])
                self.assertEqual(reward, 0)
            np.testing.assert_allclose(previous, landing, atol=1e-6)
            np.testing.assert_allclose(replay.step(action)[0], obs, atol=1e-6)
            self.assertFalse(info['guided'])
            self.assertNotIn('guided_frames', train.step(action)[-1])

    def test_recovery_precedes_counting_and_replay_matches(self):
        cfg = Settings(torque_mode='bm50-peak')
        env = V8StandEnv(cfg, capture=True, stage='W3.1')
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=490059, options={'group': 'swing_right'})
        counted = []
        landed = set()
        for tick in range(cfg.episode_ms // cfg.period_ms):
            _, _, end, timeout, info = env.step(np.zeros(6))
            if tick == 0:
                first = info
            if info['phase'] == 'Recover':
                landed.add(info['swing_side'])
                self.assertEqual(info['completed_steps'], len(counted))
            if info['completed_steps'] > len(counted):
                self.assertIn(info['swing_side'], landed)
                self.assertGreaterEqual(info['held_ms'], 50)
                self.assertGreaterEqual(info['rew_recovery'], cfg.recovery_bonus)
                counted.append(info['swing_side'])
            if end or timeout:
                break
        self.assertEqual(counted, [-1, 1])
        self.assertTrue(info['is_success'])
        np.testing.assert_allclose(env.restore_start(first), obs, atol=1e-6)
        self.assertEqual(env.completed_steps, 0)

    def test_unsettled_landing_cannot_trigger_second_pulse(self):
        from unittest.mock import patch
        env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage='W3.1')
        self.addCleanup(env.close)
        env.reset(seed=490059, options={'group': 'swing_right'})
        with patch.object(env, '_tilt_deg', return_value=7.0):
            for _ in range(100):
                _, _, end, timeout, info = env.step(np.zeros(6))
                if env.elapsed > 600:
                    np.testing.assert_array_equal(env.last_action, np.zeros(6))
                if end or timeout:
                    break
        self.assertTrue(end)
        self.assertTrue(info['recontacted'])
        self.assertEqual(info['completed_steps'], 0)
        self.assertEqual(info['outcome'], 'Unstable')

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
