"""CPU PPO with independent curriculum gates and a single optional training window."""
import argparse
import csv
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from .comparison import ComparisonLog, LiftWorker, ReturnWorker, TrainingWorker
from .curriculum import C3_POSES, COURSES, DEFAULTS, MIX_COUNTS, POSES, REQUIRED_STREAK, THRESHOLDS, Progress
from .environment import Settings
from .exploration import COURSE_CAP_DEG, LIMITS_DEG, QUIET_DEG, RETURN_NOISE_DEG, RightingPolicy
from .generalization import PUSH_FIELDS, RAMP_STEPS, SECTORS, Variation


log = logging.getLogger(__name__)
ROLLOUT = 256
RETURN_LR = 0.0015


def background():
    torch.set_num_threads(1)
    if os.name == 'nt':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def worker(cfg, rank, level, samples, cpu_ids=None, focus=False, tune_return=False):
    background()
    if cpu_ids:
        psutil.Process().cpu_affinity(cpu_ids)
    cls = ReturnWorker if tune_return else LiftWorker if focus else TrainingWorker
    return cls(cfg, level, rank, capture=bool(samples) and rank == 0)


class Supervisor:
    def __init__(self, args, progress, policy, view):
        self.args, self.progress, self.policy, self.view = args, progress, policy, view
        self.start = policy.num_timesteps
        self.target = self.start + args.steps
        self.score = '--'
        self.cpu = psutil.cpu_percent(interval=0.15)
        self.sampled = self.reported = time.monotonic()
        self.closed = False
        self.best = {}
        self.scores = {}
        if args.resume:
            saved = getattr(policy, 'course_bests', {})
            for level in progress.levels:
                name = f'best_c{level}.zip'
                result = saved.get(str(level))
                if result is None and level == progress.level:
                    result = getattr(policy, 'best_result', None)
                if result is not None and (args.resume / name).exists():
                    shutil.copyfile(args.resume / name, args.out / name)
                    self.best[level] = tuple(result)
                    if view:
                        view.load_best(args.out / name, level)

    def tick(self, state):
        while not self.closed:
            now = time.monotonic()
            if now - self.sampled >= 1:
                self.cpu = psutil.cpu_percent()
                self.sampled = now
            steps = self.policy.num_timesteps
            p = self.progress
            if now - self.reported >= 10:
                log.info('%s steps=%d/%d system_cpu=%.1f%% %s', 'Mix' if p.mixed else f'C{p.level}',
                         steps, self.target, self.cpu, state)
                self.reported = now
            busy = self.cpu >= self.args.cpu_limit
            if self.view:
                pct = min(100., 100 * (steps - self.start) / self.args.steps)
                course = 'Mix C1-C4' if p.mixed else f'C{p.level}/{len(COURSES)}  {COURSES[p.level-1]}'
                if self.args.c4_focus:
                    course = 'C4 lift / Eval C1-C4'
                if self.args.tune_return:
                    course = 'C5 joint return / Eval C4-C5'
                title = (f'{course}\n'
                         f'Steps  {steps:,} / {self.target:,}   {pct:.1f}%\n'
                         f'CPU  {self.cpu:.0f}%   {self.args.workers} workers')
                details = (f'Eval  {self.score}   Goal  {THRESHOLDS[p.level-1]:.0%}\n'
                           f'Pass streak  {p.streak} / {REQUIRED_STREAK}')
                if p.mixed or self.args.c5:
                    details = '\n'.join(f'C{i}  {self.scores.get(i, "--")} / {THRESHOLDS[i-1]:.0%}'
                                        for i in p.levels) + f'\nPass streak  {p.streak} / {REQUIRED_STREAK}'
                self.closed = not self.view.update(title, details, 'Yielding CPU' if busy else state)
            if not busy and not (self.view and self.view.paused):
                break
            time.sleep(0.05)
        return not self.closed

    def callback(self, local, _global):
        if self.view:
            # Only compare complete episodes collected by one frozen PPO policy.
            remaining = local['n_rollout_steps'] - local['n_steps']
            info = local['infos'][0]
            level = info['course'] if self.progress.mixed else self.progress.level
            self.view.feed(info, self.policy.policy, level,
                           remaining, local['obs_tensor'][0])
        return self.tick('Sampling')

    def evaluate(self, comparison, writer, baseline=False):
        p = self.progress
        rates = {}
        for level in p.levels:
            values = self._evaluate_course(comparison, writer, level, baseline)
            if values is None:
                return
            rates[level] = values
        if not baseline:
            if p.mixed or self.args.c5:
                p.record_mix({i: Progress(level=i).score(v) for i, v in rates.items()})
            else:
                p.record(rates[p.level])
                self.policy.policy.set_course(p.level)
        self.score = self.scores.get(p.level, '--')
        log.info('Next=%s streak=%d', 'Mix C1-C4' if p.mixed else f'C{p.level}', p.streak)

    def _evaluate_course(self, comparison, writer, level, baseline):
        p = self.progress
        best = self.args.out / f'best_c{level}.zip' if level in self.best else None
        groups = SECTORS if self.args.c5 and level == 5 else C3_POSES if level == 3 else POSES
        total = len(groups) * self.args.trials
        seed = self.args.seed + (2000000 if baseline else 1000000) + p.checks * total
        if p.mixed or self.args.c5:
            seed += level * 10000000
        jobs = [(pose, seed + i * self.args.trials + j)
                for i, pose in enumerate(groups) for j in range(self.args.trials)]
        results = comparison.run(self.policy, level, jobs, best,
                                 lambda n: self.tick(f'Eval C{level}  {n} / {total}'))
        if results is None:
            return
        times = []
        wins = dict.fromkeys(groups, 0)
        for (pose, trial), (done, elapsed, info) in zip(jobs, results, strict=True):
            wins[pose] += int(done)
            times.append(elapsed)
            row = [self.policy.num_timesteps, level, pose, trial, int(done),
                   info['best_tilt_deg'], info['tilt_deg'], int(info['handoff']), info['outcome']]
            if self.args.c5:
                row.extend([elapsed, *(info.get(k, '') for k in PUSH_FIELDS)])
            writer.writerow(row)
        rates = [wins[pose] / self.args.trials for pose in groups]
        score = Progress(level=level).score(rates)
        self.scores[level] = f'{score:.1%}'
        result = (score, float(np.mean(rates)), -float(np.mean(times)))
        if level == 4:
            result += (-float(np.mean([info['best_tilt_deg'] for _, _, info in results])),)
        if level not in self.best or result > self.best[level]:
            self.best[level] = result
            self.save(f'best_c{level}.zip')
            if self.view:
                self.view.set_best(self.policy.policy, level)
            log.info('New best C%d at %d, score=%.1f%%, average time=%.0f ms',
                     level, self.policy.num_timesteps, score * 100, -result[2])
        log.info('C%d evaluation at %d: rates=%s score=%.1f%%', level, self.policy.num_timesteps,
                 rates, score*100)
        return rates

    def save(self, name='ppo.zip'):
        # Keep the course and the optimizer together when resuming a checkpoint.
        self.policy.course_progress = asdict(self.progress)
        self.policy.course_bests = {str(k): v for k, v in self.best.items()}
        self.policy.best_result = self.best.get(self.progress.level)
        dest = self.args.out
        tmp = dest / 'checkpoint.zip'
        self.policy.save(tmp)
        tmp.replace(dest / name)
        if name != 'ppo.zip':
            return
        status = dict(**asdict(self.progress), steps=self.policy.num_timesteps, goal=self.target,
                      scores=self.scores)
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
        prior = json.loads((args.resume / 'run.json').read_text(encoding='utf-8'))
        args.tune_return = args.tune_return or prior.get('tune_return', False)
        if args.tune_return and not cfg.c5:
            raise ValueError('--tune-return requires a C5 run')
        if cfg.c5 and (args.c4_focus or args.c4_only or args.mixed):
            raise ValueError('Resume C5 without C4-only or mixed mode flags')
        args.c5 = args.c5 or cfg.c5
        if not (args.mixed or args.c4_focus or args.c5):
            args.c4_only = args.c4_only or prior.get('c4_only', False)
        args.mixed = not (args.c4_only or args.c5) and (args.mixed or prior.get('mixed', False))
    if args.c5:
        if args.c4_only or args.c4_focus or cfg.period_ms != DEFAULTS.period_ms:
            raise ValueError('C5 requires a 10 Hz curriculum checkpoint without C4-only flags')
        args.checkpoint = 'ppo.zip' if cfg.c5 else 'best_c4.zip'
        if args.tune_return:
            if not prior.get('tune_return'):
                args.checkpoint = 'best_c5.zip'
            args.return_lr = RETURN_LR
            args.return_noise_deg = RETURN_NOISE_DEG
        if not (args.resume / args.checkpoint).is_file():
            raise FileNotFoundError(args.resume / args.checkpoint)
        args.variation = asdict(Variation())
        args.ramp_steps = RAMP_STEPS
        cfg = replace(cfg, c5=True, c4_guide=True)
    if args.c4_focus:
        args.c4_guide = args.mixed = True
        args.lift_horizon_ms = LiftWorker.horizon_ms
        args.bridge_probability = LiftWorker.bridge_probability
    if args.c4_guide:
        cfg = replace(cfg, c4_guide=True)
    args.c4_guide = cfg.c4_guide
    if args.mixed and not args.c4_focus:
        args.mix_counts = MIX_COUNTS
    args.worker_cpus = None
    if args.samples and hasattr(psutil.Process(), 'cpu_affinity'):
        available = sorted(psutil.Process().cpu_affinity())
        # Leave logical processors free for the viewer, PPO and other applications.
        budget = max(1, int(len(available) * args.cpu_limit / 100) - 1)
        args.worker_cpus = available[-min(budget, args.workers):]
    args.noise_caps_deg = COURSE_CAP_DEG
    args.quiet_deg = QUIET_DEG
    args.out.mkdir(parents=True, exist_ok=False)
    logging.getLogger().addHandler(logging.FileHandler(args.out / 'training.log', encoding='utf-8'))
    log.info('Output %s, CPU workers=%d, viewer samples=%d', args.out.resolve(), args.workers, args.samples)
    (args.out / 'settings.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    (args.out / 'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    env = SubprocVecEnv([partial(worker, cfg, rank, progress.level, args.samples, args.worker_cpus,
                                 args.c4_focus, args.tune_return)
                        for rank in range(args.workers)], start_method='spawn')
    fields = ('pose', 'is_success', 'best_tilt_deg', 'tilt_deg', 'course', 'lift_start', 'handoff')
    if args.c4_focus:
        fields += ('lift_reached',)
    if args.c4_only or args.c5:
        fields += ('worker', 'episode_id', 'outcome', 'held_ms', 'spin_rad_s', 'a0_deg', 'a1_deg')
    if args.c5:
        fields += PUSH_FIELDS
    monitor = VecMonitor(env, str(args.out / 'episodes'), info_keywords=fields)
    view = None
    try:
        if args.resume:
            overrides = {'n_steps': args.rollout} if args.rollout else {}
            if args.tune_return:
                overrides['learning_rate'] = args.return_lr
            policy = PPO.load(args.resume / (args.checkpoint if args.c5 else 'ppo.zip'), env=monitor, device='cpu',
                              custom_objects={'policy_class': RightingPolicy}, **overrides)
            progress = Progress(**policy.course_progress)
            if progress.complete:
                progress.complete, progress.streak = False, 0
            env.set_attr('level', progress.level)
            env.seed(args.seed + policy.num_timesteps)
        else:
            policy = PPO(RightingPolicy, monitor, n_steps=args.rollout or ROLLOUT, batch_size=128, n_epochs=6,
                         gamma=0.99, gae_lambda=0.96, seed=args.seed, device='cpu')
        if args.c5:
            if args.tune_return:
                if progress.c5_start is None or progress.level != 5:
                    raise ValueError('Expected a C5 policy with saved course progress')
                if not policy.policy.tuning_return:
                    progress.streak = 0
                    policy.policy.tune_return()
                log.info('C5 return tuning, frozen lift, lr=%g', args.return_lr)
            if progress.c5_start is None:
                progress = Progress(level=5, c5_start=policy.num_timesteps)
                policy.course_bests = {}
                policy.best_result = None
            env.set_attr('level', 5)
            log.info('C5 from %s at %d, 8 sectors plus C4, full perturbations in evaluation',
                     args.checkpoint, policy.num_timesteps)
        elif args.c4_only:
            if not progress.c4_only:
                progress = Progress(level=4, checks=progress.checks, c4_only=True)
            env.set_attr('level', 4)
            env.set_attr('c4_only', True)
            log.info('C4 only, full side falls, %d ms horizon, resumed at %d steps',
                     cfg.episode_ms, policy.num_timesteps)
        elif args.mixed and not progress.mixed:
            progress.mixed, progress.c4_only, progress.streak = True, False, 0
        if progress.mixed:
            env.set_attr('mixed', True)
            if args.c4_focus:
                if not hasattr(policy.policy.upright, 'w0'):
                    policy.policy.protect_upright(policy.policy)
                log.info('C4 lift training, %d ms horizon, full C1-C4 evaluation', args.lift_horizon_ms)
            else:
                log.info('Mixed courses C1-C4: %s episodes per block', MIX_COUNTS)
        policy.policy.set_course(max(progress.levels))
        policy.target_kl = 0.015
        policy.set_logger(configure(str(args.out), ['csv']))
        if args.samples:
            from .training_view import TrainingView
            view = TrainingView(cfg, args.samples, policy.policy)
        supervisor = Supervisor(args, progress, policy, view)
        batch = policy.n_steps * policy.n_envs
        interval = batch * args.check_every
        log.info('PPO rollout %d x %d = %d steps, evaluate every %d steps',
                 policy.n_envs, policy.n_steps, batch, interval)
        with ((args.out / 'course_eval.csv').open('x', encoding='utf-8', newline='') as stream,
              (args.out / 'comparison.csv').open('x', encoding='utf-8', newline='') as comparisons):
            comparison = ComparisonLog(env, comparisons)
            if not np.allclose(np.rad2deg(env.get_attr('limits', indices=0)[0]), LIMITS_DEG):
                raise ValueError('Noise schedule needs the BM50 joint ranges')
            writer = csv.writer(stream)
            columns = ['steps', 'course', 'pose', 'seed', 'success', 'best_tilt_deg', 'final_tilt_deg',
                       'handoff', 'outcome']
            if args.c5:
                columns.extend(['elapsed_ms', *PUSH_FIELDS])
            writer.writerow(columns)
            try:
                if any(level not in supervisor.best for level in progress.levels) and (args.resume or progress.mixed):
                    supervisor.evaluate(comparison, writer, baseline=True)
                    stream.flush()
                    comparisons.flush()
                    if args.c5 and not supervisor.closed:
                        supervisor.save()
                while policy.num_timesteps < supervisor.target and not progress.complete:
                    if not supervisor.tick('Starting'):
                        break
                    remaining = supervisor.target - policy.num_timesteps
                    start = time.monotonic()
                    start_steps = policy.num_timesteps
                    if args.c5:
                        strength = 1. if args.tune_return else min(1., (start_steps - progress.c5_start) / RAMP_STEPS)
                        env.set_attr('strength', strength)
                        log.info('C5 randomization %.0f%% on subsequent resets', 100 * strength)
                    policy.learn(total_timesteps=min(interval, remaining), reset_num_timesteps=False,
                                 callback=supervisor.callback)
                    if supervisor.closed:
                        break
                    previous = progress.level
                    sampled = time.monotonic()
                    supervisor.evaluate(comparison, writer)
                    stream.flush()
                    comparisons.flush()
                    if supervisor.closed:
                        break
                    elapsed = time.monotonic() - start
                    log.info('Cycle train=%.2fs eval=%.2fs overall=%.0f steps/s', sampled - start,
                             elapsed - (sampled - start), (policy.num_timesteps - start_steps) / elapsed)
                    if previous != progress.level:
                        env.set_attr('level', progress.level)
                    supervisor.save()
            except KeyboardInterrupt:
                log.info('Training interrupted')
            finally:
                supervisor.save()
                log.info('Saved after %d steps, courses=%s, complete=%s', policy.num_timesteps,
                         progress.levels, progress.complete)
    finally:
        if view:
            view.close()
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--mixed', action='store_true', help='Mix C1-C4 by episode and evaluate all four')
    parser.add_argument('--c4-guide', action='store_true', help='C4 reverse resets and lift progress reward')
    parser.add_argument('--c4-focus', action='store_true', help='Train C4 acquisition from a balancing checkpoint')
    parser.add_argument('--c4-only', action='store_true', help='Only complete C4 falls, including return and hold')
    parser.add_argument('--c5', action='store_true', help='Transfer best_c4.zip to randomized all-azimuth falls')
    parser.add_argument('--tune-return', action='store_true', help='Fine-tune upright joint inputs from best_c5.zip')
    parser.add_argument('--rollout', type=int, help='samples per worker per PPO update, including on resume')
    parser.add_argument('--cpu-limit', type=float, default=70, help='yield on high system CPU usage (percent)')
    parser.add_argument('--samples', type=int, choices=range(4), default=3, help='0 disables the window')
    parser.add_argument('--steps', type=int, default=262144, help='additional sampling budget')
    parser.add_argument('--check-every', type=int, default=8, help='rollouts per evaluation')
    parser.add_argument('--trials', type=int, default=12, help='independent trials per direction per check')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs') / datetime.now().strftime('cpu_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if args.tune_return and not args.resume:
        parser.error('--tune-return requires --resume with a C5 run')
    if args.c5 and (not args.resume or args.c4_only or args.c4_focus or args.mixed):
        parser.error('--c5 requires --resume and is separate from the C4 and mixed modes')
    if args.c4_only and (args.c4_focus or args.mixed):
        parser.error('--c4-only cannot be combined with --c4-focus or --mixed')
    if args.c4_focus and not args.resume:
        parser.error('--c4-focus needs --resume with a balancing policy')
    if not 0 < args.cpu_limit <= 100 or min(args.steps, args.check_every, args.trials, args.workers) <= 0:
        parser.error('Invalid CPU limit, workers or training budget')
    if args.rollout is not None and args.rollout < DEFAULTS.episode_ms // DEFAULTS.period_ms:
        parser.error('Rollout must accommodate one full comparison episode')
    train(args)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
