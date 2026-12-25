"""Uninterrupted W4 inference beyond the five-second training horizon."""
import argparse
import csv
import json
import logging
from dataclasses import replace
from pathlib import Path

from stable_baselines3 import PPO

from .environment import Settings, V8StandEnv


class EnduranceEnv(V8StandEnv):
    def __init__(self, cfg):
        if cfg.episode_ms == 20000:
            self.horizon = 60000
            super().__init__(replace(cfg, episode_ms=self.horizon, w4_total_min_mm=740.0), stage='W4.1')
            self.reference_ms = self.gait.start_ms + 48 * self.gait.step_ms
            return
        super().__init__(cfg, stage='W4')
        self.horizon = 20000
        self.reference_ms = self.gait.start_ms + 48 * self.gait.step_ms
        self.cfg = replace(cfg, episode_ms=self.horizon)
        self.step_goal = (self.horizon - self.gait.start_ms + self.gait.step_ms - 1) // self.gait.step_ms

    def run(self, policy, seed, group):
        obs, _ = self.reset(seed=seed, options={'group': group})
        row: dict = dict(group=group, seed=seed, dx10=None, dy10=None, steps_at_48=None, cycles_at_48=None)
        while True:
            obs, _, done, timeout, info = self.step(policy.predict(obs, deterministic=True)[0])
            if self.elapsed == 10000:
                row.update(dx10=info['dx_mm'], dy10=info['dy_mm'])
            if self.elapsed == self.reference_ms:
                row.update(steps_at_48=self.completed_steps, cycles_at_48=self.forward_cycles)
            if done or timeout:
                row.update(ms=self.elapsed, steps=self.completed_steps, dx=info['dx_mm'], dy=info['dy_mm'],
                           fall=int(info['outcome'] == 'Fall'))
                return row


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    cfg = Settings.from_saved(json.loads((folder / 'settings.json').read_text(encoding='utf-8')))
    long_run = cfg.episode_ms == 20000
    stage = 'W4.1' if long_run else 'W4'
    checkpoint = folder / f'stage_{stage}.zip'
    if not checkpoint.exists():
        checkpoint = folder / f'best_{stage}.zip'
    policy = PPO.load(checkpoint, device='cpu')
    env = EnduranceEnv(cfg)
    logging.info('Endurance checkpoint %s', checkpoint)
    base = 9100157 if long_run else 8100053
    rows = [env.run(policy, base + i, ('swing_left', 'swing_right')[i % 2]) for i in range(4 if long_run else 8)]
    env.close()
    with (folder / f'endurance_{env.horizon // 1000}s.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        logging.info('%s', row)
