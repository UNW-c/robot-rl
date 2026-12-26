"""Build the W5.3a degree table from deterministic same-state policy differences."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .environment import FREE_RANGE_DEG, GAIT_RANGE_RAD, Q_REF, Settings, V8StandEnv


@torch.no_grad()
def extract(base_path, teacher_path):
    base = PPO.load(base_path, device='cpu')
    teacher = PPO.load(teacher_path, device='cpu')
    cfg = Settings.from_saved(json.loads(teacher_path.with_name('settings.json').read_text(encoding='utf-8')))
    env = V8StandEnv(cfg, stage='W5.1')
    traces = []
    try:
        for trial in range(4):
            obs, _ = env.reset(seed=831700 + trial, options={'group': 'backward', 'swing_side': 1 - 2*(trial % 2)})
            trace = []
            for tick in range(1000):
                side = env.swing_side
                old = base.predict(obs[:28], deterministic=True)[0]
                obs, _, done, cut, info = env.step(teacher.predict(obs, deterministic=True)[0])
                # Canonical order: swing triple, support triple, including the 200 ms startup.
                target = env.last_target if side > 0 else np.roll(env.last_target, 3)
                gait = env.gait.action(200 + (tick - 20) % 40 * 10, 1, 1) if tick >= 20 else np.zeros(6)
                trace.append(np.degrees(target - Q_REF) - np.degrees(gait * GAIT_RANGE_RAD) - old * FREE_RANGE_DEG)
                if done or cut:
                    break
            if len(trace) != 1000 or info['outcome'] != 'PASS':
                raise ValueError(f'Incomplete backward demonstration: {trial}')
            logging.info('Teacher trial %d: %.3f mm', trial, info['ds_fwd_mm'])
            traces.append(trace)
    finally:
        env.close()
    mean = np.mean(traces, axis=0)
    return np.vstack((mean[:20], mean[100:980].reshape(-1, 40, 6).mean(axis=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('teacher', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    table = extract(args.base, args.teacher)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write('[\n' + ',\n'.join('  ' + json.dumps(row.tolist(), allow_nan=False) for row in table) + '\n]\n')
    logging.info('Frames: %s, peak degrees: %s', table.shape, np.max(np.abs(table), axis=0))
