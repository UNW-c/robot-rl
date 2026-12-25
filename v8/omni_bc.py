"""Warm-start the arc policy from two frozen experts in physical target space."""
import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .environment import GAIT_RANGE_RAD, Q_REF, Settings, V8StandEnv
from .omni import COMMANDS, LEGACY_WZ_MAX, OMNI_ARCH, VX_MAX, WZ_MAX


class Teacher:
    def __init__(self, path, stage):
        saved = json.loads((path.parent / 'settings.json').read_text(encoding='utf-8'))
        cfg = Settings.from_saved(saved)
        if not cfg.mirror_symmetry or cfg.omni_wz_max != LEGACY_WZ_MAX:
            raise ValueError('Expected mirrored legacy expert')
        self.env = V8StandEnv(cfg, stage=stage)
        self.policy = PPO.load(path, device='cpu')

    def collect(self, group, seed, side):
        env = self.env
        source = group if env.omni else ('swing_left' if side > 0 else 'swing_right')
        obs, _ = env.reset(seed=seed, options={'group': source, 'swing_side': side})
        vx, wz = COMMANDS[group]
        examples = []
        while True:
            # Save the pre-action phase and side; a step can switch feet.
            sign = env.swing_side
            x = np.r_[obs[:28], vx / VX_MAX, sign * wz / WZ_MAX]
            base = env.gait.conditioned_action(env.elapsed, env.first_side, env.gait_slots, vx)
            obs, _, done, timeout, info = env.step(self.policy.predict(obs, deterministic=True)[0])
            y = np.clip((env.last_target - Q_REF - base * GAIT_RANGE_RAD) / env.action_range, -1, 1)
            examples.append((x, np.roll(y, 3) if sign < 0 else y))
            if done or timeout:
                if info['outcome'] != 'Fall' and env.elapsed == 10000:
                    return examples
                return []


class WarmStart:
    def __init__(self, forward, omni):
        self.forward = Teacher(forward, 'W5.0')
        self.omni = Teacher(omni, 'W5.1')
        cfg = replace(self.omni.env.cfg, omni_wz_max=WZ_MAX, conditioned_gait=True)
        self.env = V8StandEnv(cfg, stage='W5.1')
        self.student = PPO('MlpPolicy', self.env, policy_kwargs={'net_arch': OMNI_ARCH},
                           device='cpu', seed=1357, n_steps=512, batch_size=128, verbose=0)

    def fit(self, path):
        examples = []
        for index, group in enumerate(COMMANDS):
            teacher = self.forward if not index else self.omni
            # Prior independent gate seeds, excluded from the new PPO evaluation.
            start = 890857 if not index else 1091257 + index * 10000
            for trial in range(4):
                batch = teacher.collect(group, start + trial, 1 if trial % 2 == 0 else -1)
                if batch:
                    examples.extend(batch)
                    logging.info('%s: %d surviving frames, seed=%d', group, len(batch), start + trial)
                    break
            else:
                raise RuntimeError(f'No surviving demonstration for {group}')
        self.forward.env.close()
        self.omni.env.close()
        x, y = [torch.as_tensor(np.stack(values), dtype=torch.float32) for values in zip(*examples)]
        net = self.student.policy
        actor = torch.nn.Sequential(net.mlp_extractor.policy_net, net.action_net)
        opt = torch.optim.Adam(actor.parameters(), lr=0.002)
        updates = 1800
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.00005)
        for _ in range(updates):
            idx = torch.randint(len(x), (256,))
            loss = torch.nn.functional.mse_loss(actor(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        with torch.no_grad():
            mse = torch.nn.functional.mse_loss(actor(x), y).item()
            logging.info('BC net_arch=%s MSE=%.8f action head norm=%.6f', OMNI_ARCH, mse, net.action_net.weight.norm().item())
        self.student.save(path)

    def openings(self):
        for group in COMMANDS:
            obs, _ = self.env.reset(seed=1357, options={'group': group, 'swing_side': 1})
            for _ in range(200):
                obs, _, done, timeout, info = self.env.step(self.student.predict(obs, deterministic=True)[0])
                if done or timeout:
                    break
            logging.info('Opening %s %d ms, steps=%d ds=%.1f mm yaw=%.1f deg %s', group,
                         self.env.elapsed, self.env.completed_steps, info['ds_fwd_mm'], info['delta_yaw_deg'], info['outcome'])
        self.env.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    for name in ('forward', 'omni', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    warm = WarmStart(args.forward, args.omni)
    warm.fit(args.out)
    warm.openings()
