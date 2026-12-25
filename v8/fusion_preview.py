"""B3 frozen-policy preview on gated W3.1 strides."""
import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from gymnasium import spaces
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


class ArbitrationEnv(FusionEnv):
    """Train arbitration and optional recovery offsets around two frozen controllers."""

    def __init__(self, cfg, capture=False, *, walk=None, balance=None, course='B3.1'):
        self.course = course
        super().__init__(cfg, capture=capture, stage='W3.1')
        self.walk = walk if walk is not None else PPO.load(cfg.fusion_walk, device='cpu')
        self.balance = balance if balance is not None else PPO.load(cfg.fusion_balance, device='cpu')
        self.step_goal = 12 if course == 'B3.2' else 4
        self.residual_scale = cfg.b32_residual_scale if course == 'B3.2' else 0.0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7 if self.residual_scale else 1,), dtype=np.float32)
        self.fixed_gate = False

    def _start_sequence(self):
        super()._start_sequence()
        self.takeovers = 0
        self.best_forward_mm = 0.0

    def decide(self, action):
        if self.fixed_gate:
            return self.select_balance()
        tilt, rate = self._tilt_deg(), self._tilt_rate()
        settling = self.recontacted and self.clock_phase >= 1
        # Project signed tilt velocity: inward momentum can safely finish the correction.
        limit = self.cfg.b2_target_deg + float(np.clip(action[0], -1, 1)) * (
            self.cfg.tilt_deg - self.cfg.b2_target_deg)
        forecast = tilt + np.degrees(rate * self.priority.lookahead_s)
        request = settling and (forecast > limit or tilt > self.cfg.tilt_deg)
        return self.priority.update(tilt, 0.0, max(rate, 0.0), False) or request

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Invalid fusion action')
        was_active = self.priority.active
        focused = self.course == 'B3.2' and self.cfg.b32_recovery_focus
        # Charge delay only while a loaded landing is still diverging, never for returning roll.
        urgent = (focused and not was_active and self.recontacted and self.clock_phase >= 1
                  and self._tilt_deg() >= self.cfg.b2_target_deg and self._tilt_rate() > 0)
        active = bool(self.decide(action))
        self.priority.active = active
        if active and not was_active:
            self.held_ms = 0
            self.takeovers += 1
        if active:
            command = self.balance.predict(self._observe()[:24], deterministic=True)[0]
        elif self.recontacted:
            command = self.walk.predict(self._observe(), deterministic=True)[0]
        else:
            command = np.zeros(6)
        local = self.elapsed + self.cfg.period_ms - self.step_start_ms
        delta = None
        if self.residual_scale and (active or self.recontacted) and not self.fixed_gate:
            delta = self.residual_scale * np.clip(action[1:], -1.0, 1.0)
        obs, reward, done, timeout, info = self._step(command, balance_override=active, recovery_delta=delta)
        if not (done or timeout) and self.finish_tick(info):
            obs = self._observe()
        # One bounded efficiency bonus per recovered step, never for skipping balance alone.
        bonus = 0.0
        if info['phase'] in ('Transfer', 'Pass'):
            bonus = self.cfg.recovery_bonus * self.gait.step_ms / local
            if self.course == 'B3.2':
                # Only credit new forward ground at stable handoffs, capped at 10 mm per step.
                forward = max(0.0, info['dx_mm'] - self.best_forward_mm)
                self.best_forward_mm += forward
                forward_weight = 0.25 if focused else 1.0
                bonus += forward_weight * self.cfg.recovery_bonus * min(forward / 10.0, 1.0)
        if focused:
            # No payment for switching: avoid manufacturing repeated takeovers.
            if urgent and not active:
                bonus -= self.cfg.recovery_bonus * self.cfg.period_ms / self.gait.prepare_ms
            if local > self.gait.step_ms and info['phase'] == 'Recover' and not info['held_ms']:
                bonus -= self.cfg.recovery_bonus * self.cfg.period_ms / max(self.cfg.period_ms, self.cfg.recovery_timeout_ms)
            if info['outcome'] == 'Unstable':
                bonus -= 2.0 * self.cfg.recovery_bonus
        reward += bonus
        info.update(stage=self.course, balance_active=active, takeovers=self.takeovers,
                    reward_total=reward, rew_continuity=bonus)
        if self.capture:
            info['frame'] = (*info['frame'][:-1], reward)
        return obs, reward, done, timeout, info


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
