"""Measure W5.0 posture and physical travel in four unrendered, held-out runs."""
import argparse
import csv
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .environment import Settings, V8StandEnv


class FreeStrideProbe:
    def __init__(self, folder):
        cfg = Settings.from_saved(json.loads((folder / 'settings.json').read_text(encoding='utf-8')))
        self.env = V8StandEnv(replace(cfg, episode_ms=20000), stage='W5.0')
        path = folder / 'stage_W5.0.zip'
        if not path.exists():
            path = folder / 'best_W5.0.zip'
        logging.info('Probe: %s', path)
        self.policy = PPO.load(path, device='cpu')

    def run(self, group, seed):
        e = self.env
        obs, _ = e.reset(seed=seed, options={'group': group})
        samples = []
        last_dx = 0.0
        n = 0
        while True:
            obs, _, done, timeout, info = e.step(self.policy.predict(obs, deterministic=True)[0])
            if info['outcome'] != 'Fall':
                pitch = np.degrees(np.arcsin(np.clip(-e._up_vector()[0], -1, 1)))
                samples.append([info['torso_z_mm'], pitch, *np.degrees(e.data.qpos[7:13])])
                last_dx, n = info['dx_mm'], e.completed_steps
            if done or timeout:
                break
        data = np.asarray(samples)
        seconds = len(samples) * e.cfg.period_ms / 1000
        row = dict(group=group, seed=seed, outcome=info['outcome'], elapsed_ms=e.elapsed,
                   steps=n, dx_mm=last_dx, speed_mm_s=last_dx / seconds if seconds else None,
                   mm_per_step=last_dx / n if n else None, samples=len(samples))
        if samples:
            row.update(height_mm=data[:, 0].mean(), pitch_deg=data[:, 1].mean())
            spans = np.ptp(data[:, 2:], axis=0).reshape(2, 3).mean(axis=0)
            row.update(zip(('roll_span', 'hip_pitch_span', 'knee_span'), spans.tolist()))
        return row

    def measure(self, folder):
        rows = [self.run(('swing_left', 'swing_right')[i % 2], 9500857 + i) for i in range(4)]
        self.env.close()
        with (folder / 'probe_20s.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(max(rows, key=len)))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            logging.info('%s', row)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    FreeStrideProbe(args.folder).measure(args.folder)
