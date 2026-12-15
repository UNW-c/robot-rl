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


def evaluate(env, policies, trials, seed, writer):
    for level, groups, key in ((4, POSES, 'pose'), (5, SECTORS, 'sector')):
        env.level = level
        counts = {path: Counter() for path in policies}
        times = {path: [] for path in policies}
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
                    while True:
                        obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
                        if done or timeout:
                            break
                    if done:
                        counts[path][group] += 1
                        times[path].append(env.elapsed)
                    writer.writerow([path, policy.num_timesteps, level, group, seed, int(done), env.elapsed,
                                     info['outcome'], info['held_ms'], info['best_tilt_deg'], info['tilt_deg'],
                                     *(initial.get(field, '') for field in PUSH_FIELDS)])
        for path, wins in counts.items():
            logging.info('C%d %s %d/%d by direction %s, success mean %.0f ms', level, path, sum(wins.values()),
                         trials * len(groups), [wins[g] for g in groups], np.mean(times[path]) if times[path] else np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='C5 training folder')
    parser.add_argument('baseline', type=Path, help='original best_c4.zip')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=24)
    parser.add_argument('--seed', type=int, default=81000000)
    args = parser.parse_args()
    cfg = Settings.from_saved(json.loads((args.run / 'settings.json').read_text(encoding='utf-8')))
    if not cfg.c5 or args.trials < 1 or args.seed < 0:
        parser.error('Expected a C5 run, positive trial count and nonnegative seed')
    background()
    paths = (args.baseline, args.run / 'best_c5.zip', args.run / 'ppo.zip')
    policies = {path: PPO.load(path, device='cpu') for path in paths}
    with CourseEnv(cfg) as env, args.out.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['checkpoint', 'steps', 'course', 'pose', 'seed', 'success', 'elapsed_ms',
                         'outcome', 'held_ms', 'best_tilt_deg', 'final_tilt_deg', *PUSH_FIELDS])
        evaluate(env, policies, args.trials, args.seed, writer)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
