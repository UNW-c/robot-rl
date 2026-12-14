"""CPU PPO with independent curriculum gates and a single optional training window."""
import argparse
import csv
import json
import logging
import os
import shutil
import time
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from .curriculum import COURSES, DEFAULTS, POSES, REQUIRED_STREAK, THRESHOLDS, CourseEnv, Progress
from .environment import Settings
from .exploration import COURSE_CAP_DEG, LIMITS_DEG, QUIET_DEG, RightingPolicy


log = logging.getLogger(__name__)
ROLLOUT = 256


def background():
    torch.set_num_threads(1)
    if os.name == 'nt':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def worker(cfg, rank, level, samples):
    background()
    return CourseEnv(cfg, level, rank, capture=bool(samples) and rank == 0)


class Supervisor:
    def __init__(self, args, progress, policy, view):
        self.args, self.progress, self.policy, self.view = args, progress, policy, view
        self.start = policy.num_timesteps
        self.target = self.start + args.steps
        self.score = '--'
        self.cpu = psutil.cpu_percent(interval=0.15)
        self.sampled = self.reported = time.monotonic()
        self.closed = False
        self.best = None
        if args.resume:
            name = f'best_c{progress.level}.zip'
            if (args.resume / name).exists():
                shutil.copyfile(args.resume / name, args.out / name)
                self.best = tuple(policy.best_result)
                if view:
                    view.load_best(args.out / name)

    def tick(self, state):
        while not self.closed:
            now = time.monotonic()
            if now - self.sampled >= 1:
                self.cpu = psutil.cpu_percent()
                self.sampled = now
            steps = self.policy.num_timesteps
            p = self.progress
            if now - self.reported >= 10:
                log.info('C%d steps=%d/%d system_cpu=%.1f%% %s', p.level, steps, self.target, self.cpu, state)
                self.reported = now
            busy = self.cpu >= self.args.cpu_limit
            if self.view:
                pct = min(100., 100 * (steps - self.start) / self.args.steps)
                title = (f'C{p.level}/{len(COURSES)}  {COURSES[p.level-1]}\n'
                         f'Steps  {steps:,} / {self.target:,}   {pct:.1f}%\n'
                         f'CPU  {self.cpu:.0f}%   {self.args.workers} workers')
                details = (f'Eval  {self.score}   Goal  {THRESHOLDS[p.level-1]:.0%}\n'
                           f'Pass streak  {p.streak} / {REQUIRED_STREAK}')
                self.closed = not self.view.update(title, details, 'Yielding CPU' if busy else state)
            if not busy and not (self.view and self.view.paused):
                break
            time.sleep(0.05)
        return not self.closed

    def callback(self, local, _global):
        if self.view:
            # Only compare complete episodes collected by one frozen PPO policy.
            remaining = local['n_rollout_steps'] - local['n_steps']
            self.view.feed(local['infos'][0], self.policy.policy, self.progress.level,
                           remaining, local['obs_tensor'][0])
        return self.tick('Sampling')

    def evaluate(self, env, writer, baseline=False):
        p = self.progress
        env.level = p.level
        total = len(POSES) * self.args.trials
        seed = self.args.seed + (2000000 if baseline else 1000000) + p.checks * total
        times = []
        rates = []
        for i, pose in enumerate(POSES):
            wins = 0
            for j in range(self.args.trials):
                trial = seed + i * self.args.trials + j
                obs, _ = env.reset(seed=trial, options={'pose': pose})
                while True:
                    if not self.tick(f'Evaluating  {i*self.args.trials+j+1} / {total}'):
                        return
                    action, _ = self.policy.predict(obs, deterministic=True)
                    obs, _, done, timeout, info = env.step(action)
                    if done or timeout:
                        break
                wins += int(done)
                times.append(env.elapsed)
                writer.writerow([self.policy.num_timesteps, p.level, pose, trial, int(done),
                                 info['best_tilt_deg'], info['tilt_deg']])
            rates.append(wins / self.args.trials)
        level = p.level
        score = p.score(rates)
        result = (score, float(np.mean(rates)), -float(np.mean(times)))
        if self.best is None or result > self.best:
            self.best = result
            self.save(f'best_c{level}.zip')
            if self.view:
                self.view.set_best(self.policy.policy)
            log.info('New best C%d at %d, score=%.1f%%, average time=%.0f ms',
                     level, self.policy.num_timesteps, score * 100, -result[2])
        if not baseline:
            p.record(rates)
        if p.level != level:
            self.best = None
            self.policy.policy.set_course(p.level)
            if self.view:
                self.view.set_best(None)
        self.score = f'{score:.1%}' if p.level == level else '--'
        log.info('C%d evaluation at %d: rates=%s score=%.1f%% next=C%d streak=%d',
                 level, self.policy.num_timesteps, rates, score*100, p.level, p.streak)

    def save(self, name='ppo.zip'):
        # Keep the course and the optimizer together when resuming a checkpoint.
        self.policy.course_progress = asdict(self.progress)
        self.policy.best_result = self.best
        dest = self.args.out
        tmp = dest / 'checkpoint.zip'
        self.policy.save(tmp)
        tmp.replace(dest / name)
        if name != 'ppo.zip':
            return
        status = dict(**asdict(self.progress), steps=self.policy.num_timesteps, goal=self.target)
        (dest / 'course.json').write_text(json.dumps(status, indent=2), encoding='utf-8')


def train(args):
    background()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    cfg = DEFAULTS
    progress = Progress()
    if args.resume:
        cfg = Settings.from_saved(json.loads((args.resume / 'settings.json').read_text(encoding='utf-8')))
        if not cfg.curriculum:
            raise ValueError('Use a 17-input curriculum run to resume')
    args.noise_caps_deg = COURSE_CAP_DEG
    args.quiet_deg = QUIET_DEG
    args.out.mkdir(parents=True, exist_ok=False)
    logging.getLogger().addHandler(logging.FileHandler(args.out / 'training.log', encoding='utf-8'))
    log.info('Output %s, CPU workers=%d, viewer samples=%d', args.out.resolve(), args.workers, args.samples)
    (args.out / 'settings.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    (args.out / 'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    env = SubprocVecEnv([partial(worker, cfg, rank, progress.level, args.samples)
                        for rank in range(args.workers)], start_method='spawn')
    monitor = VecMonitor(env, str(args.out / 'episodes'),
                         info_keywords=('pose', 'is_success', 'best_tilt_deg', 'tilt_deg', 'course'))
    test = CourseEnv(cfg)
    view = None
    try:
        if args.resume:
            policy = PPO.load(args.resume / 'ppo.zip', env=monitor, device='cpu',
                              custom_objects={'policy_class': RightingPolicy})
            progress = Progress(**policy.course_progress)
            if progress.complete:
                progress.complete, progress.streak = False, 0
            env.set_attr('level', progress.level)
            env.seed(args.seed + policy.num_timesteps)
        else:
            policy = PPO(RightingPolicy, monitor, n_steps=ROLLOUT, batch_size=128, n_epochs=6,
                         gamma=0.99, gae_lambda=0.96, seed=args.seed, device='cpu')
        if not np.allclose(np.rad2deg(test.limits), LIMITS_DEG):
            raise ValueError('Noise schedule needs the BM50 joint ranges')
        policy.policy.set_course(progress.level)
        policy.target_kl = 0.015
        policy.set_logger(configure(str(args.out), ['csv']))
        if args.samples:
            from .training_view import TrainingView
            view = TrainingView(cfg, args.samples, policy.policy)
        supervisor = Supervisor(args, progress, policy, view)
        interval = ROLLOUT * args.workers * args.check_every
        with (args.out / 'course_eval.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['steps', 'course', 'pose', 'seed', 'success', 'best_tilt_deg', 'final_tilt_deg'])
            try:
                if args.resume and supervisor.best is None:
                    supervisor.evaluate(test, writer, baseline=True)
                    stream.flush()
                while policy.num_timesteps < supervisor.target and not progress.complete:
                    if not supervisor.tick('Starting'):
                        break
                    remaining = supervisor.target - policy.num_timesteps
                    policy.learn(total_timesteps=min(interval, remaining), reset_num_timesteps=False,
                                 callback=supervisor.callback)
                    if supervisor.closed:
                        break
                    previous = progress.level
                    supervisor.evaluate(test, writer)
                    stream.flush()
                    if supervisor.closed:
                        break
                    if previous != progress.level:
                        env.set_attr('level', progress.level)
                    supervisor.save()
            except KeyboardInterrupt:
                log.info('Training interrupted')
            finally:
                supervisor.save()
                log.info('Saved after %d steps, C%d, complete=%s', policy.num_timesteps,
                         progress.level, progress.complete)
    finally:
        if view:
            view.close()
        test.close()
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cpu-limit', type=float, default=70, help='yield on high system CPU usage (percent)')
    parser.add_argument('--samples', type=int, choices=range(4), default=3, help='0 disables the window')
    parser.add_argument('--steps', type=int, default=262144, help='additional sampling budget')
    parser.add_argument('--check-every', type=int, default=8, help='rollouts per evaluation')
    parser.add_argument('--trials', type=int, default=12, help='independent trials per direction per check')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs') / datetime.now().strftime('cpu_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not 0 < args.cpu_limit <= 100 or min(args.steps, args.check_every, args.trials, args.workers) <= 0:
        parser.error('Invalid CPU limit, workers or training budget')
    train(args)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
