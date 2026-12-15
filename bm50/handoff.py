"""Compare physical handoff states on paired falls with a frozen PPO policy."""
import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .curriculum import CourseEnv, POSES, reset_target
from .environment import Settings
from .lift import HANDOFF_MS, in_handoff, rising_rate
from .parallel import background


class HandoffStudy:
    def __init__(self, run):
        cfg = Settings.from_saved(json.loads((run / 'settings.json').read_text(encoding='utf-8')))
        if not cfg.curriculum or cfg.period_ms != 100:
            raise ValueError('Expected a 10 Hz curriculum policy')
        self.env = CourseEnv(cfg, level=4)
        self.policy = PPO.load(run / 'ppo.zip', device='cpu')

    def trial(self, pose, seed, prefix_ms):
        env = self.env
        obs, _ = env.reset(seed=seed, options={'pose': pose})
        # Count the prefix against the same eight-second deadline for every candidate.
        for t in range(0, prefix_ms, env.cfg.period_ms):
            env._advance(reset_target(pose, t))
        if prefix_ms:
            obs = env._observe()
        x, y, z = obs[8:11]
        tilt = np.degrees(np.arccos(np.clip(z, -1., 1.)))
        rate = rising_rate(env.data.xmat[env.base, 6:9], env.data.qvel[3:6])
        angles = np.degrees(env.data.qpos[7:])
        state = [tilt, *angles, x, y, rate, int(in_handoff(tilt, angles, rate))]
        while True:
            obs, _, done, timeout, _ = env.step(self.policy.predict(obs, deterministic=True)[0])
            if done or timeout:
                return [pose, seed, prefix_ms, int(done), env.elapsed, *state]

    def run(self, path, trials, seed, validate):
        with path.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pose', 'seed', 'prefix_ms', 'success', 'elapsed_ms', 'tilt_deg',
                             'a0_deg', 'a1_deg', 'up_x', 'up_y', 'up_z_rate', 'in_handoff'])
            for i, pose in enumerate(POSES):
                times = (0, 100, 200, 300, 400) if pose.startswith('x') else (0, 200, 500, 1000, 1100, 1200)
                if validate:
                    times = (0, HANDOFF_MS[pose])
                for ms in times:
                    rows = [self.trial(pose, seed + i * trials + j, ms) for j in range(trials)]
                    writer.writerows(rows)
                    mean = np.mean([r[3:] for r in rows], axis=0)
                    logging.info('%s %4d ms win %.1f%% time %.0f tilt %.1f joints %.1f %.1f '
                                 'up_xy %.2f %.2f dz/dt %.2f in_gate %.1f%%', pose, ms,
                                 100 * mean[0], *mean[1:-1], 100 * mean[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--trials', type=int, default=12)
    parser.add_argument('--seed', type=int, default=9200000)
    parser.add_argument('--validate', action='store_true', help='check selected times on fresh falls')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('Expected positive trial count')
    background()
    study = HandoffStudy(args.run)
    try:
        study.run(args.out, args.trials, args.seed, args.validate)
    finally:
        study.env.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
