"""Paired C4 and full-strength C5 holdout for saved deterministic policies."""
import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .curriculum import CourseEnv, POSES
from .environment import Settings
from .generalization import PUSH_FIELDS, SECTORS
from .parallel import background


class ReturnTrace:
    """Measure from first balanced sample, without credit for transient band entries."""
    fields = ('balance_ms', 'a0_return_ms', 'a1_return_ms', 'both_return_ms',
              'a0_rebound_deg', 'a1_rebound_deg', 'hold_mae_deg', 'lost_balance')

    def __init__(self):
        self.start = None
        self.errors = []
        self.lost_balance = False

    def sample(self, env):
        if self.start is None:
            if not env.still_ms:
                return
            self.start = env.elapsed
        self.errors.append(np.abs(np.degrees(env.data.qpos[7:])))
        self.lost_balance |= not env.still_ms

    def metrics(self, cfg, success):
        if not success:
            return (self.start, *([None] * 6), self.lost_balance if self.errors else None)
        errors = np.asarray(self.errors)
        outside = errors > cfg.home_deg
        settled = len(errors) - np.argmax(outside[::-1], axis=0)
        elapsed = np.where(outside.any(axis=0), settled, 0) * cfg.period_ms
        # Largest excursion beyond the tolerance after each motor first entered it.
        entered = np.maximum.accumulate(~outside, axis=0)
        rebound = np.maximum(0., (errors * entered).max(axis=0) - cfg.home_deg)
        held = errors[-(cfg.hold_ms // cfg.period_ms):]
        return (self.start, *elapsed, elapsed.max(), *rebound, held.mean(), self.lost_balance)


def evaluate(env, policies, trials, seed, writer):
    for level, groups, key in ((4, POSES, 'pose'), (5, SECTORS, 'sector')):
        env.level = level
        counts = {path: Counter() for path in policies}
        times = {path: [] for path in policies}
        returns = {path: [] for path in policies}
        for group in groups:
            for _ in range(trials):
                seed += 1
                reference = None
                for path, policy in policies.items():
                    obs, initial = env.reset(seed=seed, options={key: group})
                    state = np.concatenate((obs, env.data.qpos, env.data.qvel, env.data.qacc_warmstart,
                                            env.data.ctrl, env.data.act))
                    if reference is None:
                        reference = state, initial
                    elif not np.array_equal(reference[0], state) or initial != reference[1]:
                        raise RuntimeError(f'Unpaired C{level} reset at seed {seed}')
                    trace = ReturnTrace()
                    while True:
                        obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
                        trace.sample(env)
                        if done or timeout:
                            break
                    metrics = trace.metrics(env.cfg, done)
                    if done:
                        counts[path][group] += 1
                        times[path].append(env.elapsed)
                        returns[path].append(metrics)
                    writer.writerow([path, policy.num_timesteps, level, group, seed, int(done), env.elapsed,
                                     info['outcome'], info['held_ms'], info['best_tilt_deg'], info['tilt_deg'],
                                     *(initial.get(field, '') for field in PUSH_FIELDS), *metrics])
        for path, wins in counts.items():
            logging.info('C%d %s %d/%d by direction %s, success mean %.0f ms', level, path, sum(wins.values()),
                         trials * len(groups), [wins[g] for g in groups], np.mean(times[path]) if times[path] else np.nan)
            if returns[path]:
                values = np.asarray(returns[path])
                logging.info('Mean ms to balance / A0 / A1 / both %s, both p95 %.0f ms, mean rebound %s deg, '
                             'hold MAE %.3f deg, balance interruptions %d', values[:, :4].mean(0).round(1),
                             np.percentile(values[:, 3], 95), values[:, 4:6].mean(0).round(2),
                             values[:, 6].mean(), values[:, 7].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='C5 training folder')
    parser.add_argument('baseline', type=Path, help='reference C4 or C5 checkpoint')
    parser.add_argument('--best-only', action='store_true', help='compare baseline and best_c5.zip only')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=24)
    parser.add_argument('--seed', type=int, default=81000000)
    args = parser.parse_args()
    cfg = Settings.from_saved(json.loads((args.run / 'settings.json').read_text(encoding='utf-8')))
    if not cfg.c5 or args.trials < 1 or args.seed < 0:
        parser.error('Expected a C5 run, positive trial count and nonnegative seed')
    background()
    paths = [args.baseline, args.run / 'best_c5.zip']
    if not args.best_only:
        paths.append(args.run / 'ppo.zip')
    policies = {path: PPO.load(path, device='cpu') for path in paths}
    with CourseEnv(cfg) as env, args.out.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['checkpoint', 'steps', 'course', 'pose', 'seed', 'success', 'elapsed_ms',
                         'outcome', 'held_ms', 'best_tilt_deg', 'final_tilt_deg', *PUSH_FIELDS, *ReturnTrace.fields])
        evaluate(env, policies, args.trials, args.seed, writer)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
