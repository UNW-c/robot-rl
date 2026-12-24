"""B3 frozen-policy preview on gated W3.1 strides."""
import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .balance_preview import BalancePreview
from .bird_gait import BirdGait
from .curriculum import STAGES
from .environment import Settings, V8StandEnv


class BalancePriority:
    def __init__(self, cfg, lookahead_s=0.05):
        self.cfg = cfg
        self.lookahead_s = lookahead_s
        self.active = False

    def update(self, tilt, spin, outward, settling):
        # Do not penalize ordinary roll or yaw during swing. Latch until transfer.
        projected = tilt + np.degrees(outward * self.lookahead_s)
        risk = tilt > self.cfg.w2_tilt_band_deg or (
            tilt > self.cfg.b2_target_deg and projected > self.cfg.w2_tilt_band_deg)
        residual = settling and (tilt > self.cfg.b2_target_deg or spin > self.cfg.max_spin)
        self.active = bool(self.active or risk or residual)
        return self.active


class FusionEnv(V8StandEnv):
    def step(self, action):
        return self._step(action, balance_override=self.priority.active)

    def _start_sequence(self):
        super()._start_sequence()
        self.priority = BalancePriority(self.cfg)
        self.retry_hold = 0

    def select_balance(self):
        previous = self.priority.active
        active = self.priority.update(self._tilt_deg(), np.linalg.norm(self.gyro),
                                      self._outward_rate(), self.recontacted and self.clock_phase >= 1)
        if active and not previous:
            self.held_ms = 0
        return active

    def finish_tick(self, info):
        if info['phase'] == 'Transfer':
            self.priority.active = False
        if not self.priority.active or self.lift_reached:
            self.retry_hold = 0
            return False
        # An interrupted preparation is not a step. Retry the same foot after settling.
        stable = (self._tilt_deg() <= self.cfg.b2_target_deg and np.linalg.norm(self.gyro) <= self.cfg.max_spin
                  and self.cfg.height_min_m <= self.data.qpos[2] <= self.cfg.height_max_m
                  and min(self._foot_forces()) >= self.cfg.foot_force_min_n)
        self.retry_hold = self.retry_hold + self.cfg.period_ms if stable else 0
        if self.retry_hold < STAGES['B2'].hold_ms:
            return False
        self._next_foot(change_side=False)
        self.priority.active = False
        self.retry_hold = 0
        return True


class FusionPreview(BalancePreview):
    def __init__(self, walk, balance, steps=2):
        cfg = Settings.from_saved(json.loads((walk.parent / 'settings.json').read_text(encoding='utf-8')))
        gait = BirdGait()
        horizon = gait.start_ms + steps * (gait.step_ms + cfg.recovery_timeout_ms)
        self.env = FusionEnv(replace(cfg, episode_ms=max(cfg.episode_ms, horizon)), stage='W3.1')
        self.env.step_goal = steps
        self.walk = PPO.load(walk, device='cpu')
        self.balance = PPO.load(balance, device='cpu')

    def title(self, side):
        return f'B3   {side}脚起步   W3.1 行走 / B2 平衡优先'

    def record(self, group, seed):
        e = self.env
        obs, _ = e.reset(seed=seed, options={'group': group})
        frames = []
        while True:
            was_active = e.priority.active
            active = e.select_balance()
            if active and not was_active:
                phase = '落地后' if e.recontacted else ('摆动' if e.lift_reached else '准备/卸载')
                logging.info('%s %d ms %s接管 tilt=%.2f spin=%.2f', group, e.elapsed, phase,
                             e._tilt_deg(), np.linalg.norm(e.gyro))
            if active:
                action = self.balance.predict(obs[:24], deterministic=True)[0]
            elif e.recontacted:
                action = self.walk.predict(obs, deterministic=True)[0]
            else:
                action = np.zeros(6)
            obs, _, done, timeout, info = e.step(action)
            mode = 'B2 接管' if active else 'W3.1 行走'
            if done or timeout:
                mode = info['outcome']
            elif e.finish_tick(info):
                obs = e._observe()
                mode = '回稳重试'
            elif info['phase'] == 'Transfer':
                mode = '回稳换脚'
            label = (f'{e.elapsed} ms  {mode}  {e.completed_steps}/{e.step_goal}  倾角 {info["tilt_deg"]:.2f}°  '
                     f'{info["spin_rad_s"]:.2f} rad/s  {info["dx_mm"]:.1f} mm')
            frames.append((e.data.qpos.copy(), label))
            if done or timeout or mode.startswith('回稳'):
                logging.info('%s %s', group, label)
            if done or timeout:
                return frames


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    for name in ('walk', 'balance', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=490059)
    parser.add_argument('--steps', type=int, choices=(2, 4, 8, 12), default=2)
    args = parser.parse_args()
    FusionPreview(args.walk, args.balance, args.steps).show(args.out, args.seed)
