import csv
import io
import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env

from stable_baselines3.common.vec_env import DummyVecEnv

from bm50.comparison import ComparisonLog, LiftWorker, MeasuredEnv, TrainingWorker
from bm50.curriculum import DEFAULTS, CourseEnv, POSES, Progress, reset_target
from bm50.exploration import RightingPolicy
from bm50.lift import HANDOFF_MS, in_handoff, off_axis_cost
from bm50.training_view import Playback


class CurriculumTests(unittest.TestCase):
    def test_full_c4_single_worker_shows_actual_timeout_across_updates(self):
        env = TrainingWorker(replace(DEFAULTS, c4_guide=True), level=4, rank=0, capture=True)
        self.addCleanup(env.close)
        env.c4_only = True
        policy = RightingPolicy(env.observation_space, env.action_space, lambda _: 0.0003)
        viewer = Playback(env.cfg, 1, policy)
        self.assertFalse(viewer.branches)
        for i in range(8):
            obs, initial = env.reset(seed=50+i)
            self.assertEqual((env.course, env.pose, env.lift_start), (4, POSES[i % 4], 'full'))
            self.assertGreaterEqual(initial['tilt_deg'], 70)
        for step in range(80):
            next_obs, _, done, timeout, info = env.step([0., 0.])
            viewer.feed(info, policy, 4, 20 - step % 20, torch.tensor(obs))
            obs = next_obs
        self.assertTrue(timeout and not done)
        self.assertEqual(info['outcome'], 'No lift')
        self.assertEqual((info['worker'], info['episode_id']), (0, 8))
        viewer.advance()
        frames = viewer.samples[0].playing
        self.assertEqual(len(frames), 80)
        np.testing.assert_array_equal(frames[-1][1], env.data.qpos)
        self.assertIn('#8  No lift', frames[-1][2])
        frames.clear()
        viewer.advance()
        self.assertFalse(frames or viewer.replaying)
        progress = Progress(level=4, c4_only=True)
        for _ in range(3):
            progress.record([1.] * 4)
        self.assertTrue(progress.complete)
        self.assertEqual(progress.levels, (4,))

    def test_lift_task_stops_without_crediting_full_recovery(self):
        cfg = replace(DEFAULTS, c4_guide=True)
        worker = LiftWorker(cfg, level=2, rank=0, capture=True)
        self.addCleanup(worker.close)
        worker.mixed = True
        worker.bridge_probability = 0.
        worker.reset(seed=44)
        for ms in range(0, worker.horizon_ms, cfg.period_ms):
            _, reward, done, _, info = worker.step(reset_target(worker.pose, ms))
            if done:
                break
        self.assertTrue(info['lift_end'] and info['lift_reached'])
        self.assertFalse(info['is_success'])
        self.assertEqual(info['frame'][-1], reward)
        worker.reset(seed=44)
        for _ in range(worker.horizon_ms // cfg.period_ms):
            _, _, done, _, info = worker.step([0., 0.])
        self.assertTrue(done)
        self.assertFalse(info['lift_reached'])
        worker.prepare_comparison(4, {})
        self.assertIsInstance(worker.evaluation, MeasuredEnv)
        _, rows = worker.compare([('x90', 44)])
        self.assertEqual(rows[0][5], cfg.episode_ms)

    def test_low_tilt_coefficients_survive_ppo_update_and_checkpoint_swap(self):
        env = CourseEnv()
        self.addCleanup(env.close)
        def new_policy():
            return RightingPolicy(env.observation_space, env.action_space, lambda _: 0.0003)
        policy = new_policy()
        obs = torch.zeros(3, 17)
        obs[:, 10] = torch.tensor([1., 0.82, 0.])
        before = policy.get_distribution(obs).distribution.mean.detach().clone()
        policy.protect_upright(policy)
        policy.optimizer.zero_grad()
        policy.get_distribution(obs).distribution.mean.sum().backward()
        policy.optimizer.step()
        after = policy.get_distribution(obs).distribution.mean.detach().clone()
        torch.testing.assert_close(before[0], after[0])
        self.assertFalse(torch.equal(before[2], after[2]))
        copy = new_policy()
        legacy = new_policy()
        copy.load_state_dict(policy.state_dict())
        torch.testing.assert_close(copy.get_distribution(obs).distribution.mean, after)
        actions, _, probs = copy(obs)
        _, shuffled, _ = copy.evaluate_actions(obs.flip(0), actions.flip(0))
        torch.testing.assert_close(probs, shuffled.flip(0))
        copy.load_state_dict(legacy.state_dict())
        torch.testing.assert_close(copy.get_distribution(obs).distribution.mean,
                                   legacy.get_distribution(obs).distribution.mean)

    def test_stall_cost_requires_loaded_longitudinal_support(self):
        axis = (-0.84, 0., 0.54)
        loaded = (0.75, 1.)
        self.assertGreater(off_axis_cost(axis, loaded, (1., 1.)), off_axis_cost(axis, loaded, (1., 0.)))
        self.assertEqual(off_axis_cost(axis, (0., 0.2), (0., 1.)), 0.)
        self.assertEqual(off_axis_cost((0., 0., 1.), loaded, (1., 1.)), 0.)

    def test_lift_training_starts_and_full_fall_evaluation(self):
        cfg = replace(DEFAULTS, c4_guide=True)
        training = CourseEnv(cfg, level=4, rank=0, capture=True)
        evaluation = CourseEnv(cfg, level=4)
        baseline = CourseEnv(level=4)
        for env in (training, evaluation, baseline):
            self.addCleanup(env.close)
        starts = {p: [] for p in POSES}
        training.mixed = True
        for i in range(16):
            training.deck = [4]
            obs, initial = training.reset(seed=200+i)
            starts[training.pose].append(training.lift_start)
            if training.lift_start == 'handoff':
                self.assertTrue(training._at_handoff(initial['tilt_deg']))
            result = training.step([0.1, -0.3])
            np.testing.assert_allclose(evaluation.restore_start(result[-1]), obs, atol=1e-6)
            actual = evaluation.step([0.1, -0.3])
            np.testing.assert_allclose(actual[0], result[0], atol=1e-6)
            self.assertAlmostEqual(actual[1], result[1])
        for pose, sequence in starts.items():
            self.assertEqual(sequence, ['handoff', 'bridge', 'full', 'full'])
            for level in (1, 2, 3, 4, 5):
                evaluation.level = baseline.level = level
                args = dict(seed=911, options={'pose': pose})
                np.testing.assert_array_equal(evaluation.reset(**args)[0], baseline.reset(**args)[0])
                if level == 4:
                    self.assertEqual(evaluation.lift_start, 'full')
                else:
                    self.assertEqual(evaluation.step([0, 0])[1:], baseline.step([0, 0])[1:])

    def test_lift_progress_and_directional_handoff(self):
        env = CourseEnv(replace(DEFAULTS, c4_guide=True), level=4)
        self.addCleanup(env.close)
        self.assertFalse(in_handoff(26, (99, 0), -1.2))
        self.assertFalse(in_handoff(26, (99, 110), 1.2))
        for pose in POSES:
            rewards = []
            for scale in (-1, 0, 1):
                env.reset(seed=44, options={'pose': pose})
                rewards.append(env.step(scale * np.array(reset_target(pose, 0)))[1])
            self.assertLess(rewards[0], rewards[1])
            self.assertLess(rewards[1], rewards[2])
            for ms in range(100, HANDOFF_MS[pose], 100):
                _, _, done, _, info = env.step(reset_target(pose, ms))
            self.assertTrue(info['handoff'])
            self.assertFalse(done)
            self.assertEqual(env.held, 0)

    def test_mixed_quota_and_side_coverage(self):
        env = CourseEnv(level=2, rank=3)
        self.addCleanup(env.close)
        env.mixed = True
        sides = []
        for block in range(2):
            counts = Counter()
            for j in range(20):
                obs, info = env.reset(seed=17 if not (block or j) else None)
                self.assertEqual(obs.shape, (17,))
                counts[env.course] += 1
                if env.course == 4:
                    sides.append(env.pose)
                    self.assertTrue(70 <= info['tilt_deg'] <= 120)
                    self.assertTrue(env._base_contact())
            self.assertEqual(counts, {1: 2, 2: 5, 3: 8, 4: 5})
        self.assertEqual(set(sides[:4]), set(POSES))
        self.assertEqual(sides[4:8], sides[:4])

    def test_mix_requires_every_course_and_all_four_sides(self):
        p = Progress(level=2, mixed=True)
        scores = {1: 1., 2: 1., 3: 0.9, 4: 0.9}
        p.record_mix(scores)
        p.record_mix(scores)
        p.record_mix({**scores, 4: Progress(level=4).score([1., 1., 1., 0.8])})
        self.assertEqual(p.streak, 0)
        for _ in range(3):
            p.record_mix(scores)
        self.assertTrue(p.complete)
        self.assertEqual(p.levels, (1, 2, 3, 4))

    def test_evaluation_preserves_training_state_and_orders_partial_batch(self):
        pool = DummyVecEnv([lambda i=i: TrainingWorker(level=2, rank=i) for i in range(2)])
        self.addCleanup(pool.close)
        pool.seed(75)
        start = pool.reset()
        policy = RightingPolicy(pool.observation_space, pool.action_space, lambda _: 0.0003)
        model = SimpleNamespace(num_timesteps=42, policy=policy)
        stream = io.StringIO()
        jobs = [('x90', 150), ('y90', 151), ('x-90', 152)]
        results = ComparisonLog(pool, stream).run(model, 2, jobs, None, lambda _: True)
        np.testing.assert_array_equal(pool.env_method('_observe'), start)
        records = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([(r['pose'], int(r['seed']), r['method']) for r in records],
                         [(pose, seed, name) for pose, seed in jobs for name in ('current', 'zero')])
        single = CourseEnv(level=2)
        self.addCleanup(single.close)
        for (pose, seed), (success, elapsed, info) in zip(jobs, results, strict=True):
            obs, _ = single.reset(seed=seed, options={'pose': pose})
            while True:
                obs, _, done, timeout, expected = single.step(policy.predict(obs, deterministic=True)[0])
                if done or timeout:
                    break
            self.assertEqual((success, elapsed, info), (done, single.elapsed, expected))

    def test_measuring_motor_load_preserves_the_trajectory(self):
        training = CourseEnv(level=2)
        measured = MeasuredEnv(training.cfg)
        measured.level = 2
        for env in (training, measured):
            env.reset(seed=82, options={'pose': 'x90'})
        for target in ([1, -1], [-1, 1], [0, 0]):
            expected, *rest = training.step(target)
            actual, *stats = measured.step(target)
            np.testing.assert_allclose(actual, expected, atol=1e-7)
            self.assertEqual(rest, stats)
        self.assertGreater(measured.work, 0)
        self.assertTrue(np.all(measured.peak_ms <= measured.elapsed))
        self.assertGreater(measured.max_spin, 0)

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
        viewer = Playback(env.cfg, 3, policy)
        viewer.set_best(policy, 3)
        obs, _ = env.reset(seed=8, options={'pose': 'y90'})
        reference = []
        for t in range(viewer.horizon):
            action = policy.predict(obs, deterministic=True)[0]
            next_obs, _, done, timeout, info = env.step(action)
            viewer.feed(info, policy, 3, 256 - t, torch.tensor(obs))
            reference.append(env.data.qpos.copy())
            if done or timeout:
                break
            self.assertFalse(viewer.queue)
            obs = next_obs
        self.assertEqual(len(viewer.queue), 1)
        for expected in reference:
            viewer.advance()
            for sample in viewer.samples:
                np.testing.assert_allclose(sample.playing.popleft()[1], expected, atol=1e-9)
        viewer.advance()
        self.assertTrue(viewer.replaying)
        for sample in viewer.samples:
            np.testing.assert_allclose(sample.playing[0][1], reference[0], atol=1e-9)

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
