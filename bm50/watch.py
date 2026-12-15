"""Watch one live BM50 environment in the official MuJoCo viewer."""
import argparse
import json
import logging
import time
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import mujoco.viewer
import torch
from stable_baselines3 import PPO

from .curriculum import policy_env
from .environment import POSES, Settings
from .generalization import SECTORS


class LiveViewer(gym.Wrapper):
    def __init__(self, env, label, speed=1.0):
        super().__init__(env)
        self.label = label
        self.speed = speed
        self.paused = False
        self.deadline = time.monotonic()
        # Keep GUI perturbations and extra forward passes out of the PPO rollout.
        self.display = mj.MjData(env.model)
        self.window = mujoco.viewer.launch_passive(
            env.model, self.display, key_callback=self._key,
            show_left_ui=False, show_right_ui=False)
        with self.window.lock():
            self.window.cam.lookat[:] = (-0.04, 0.09, 0.145)
            self.window.cam.distance = 0.58
            self.window.cam.azimuth = 215
            self.window.cam.elevation = -18

    def _key(self, key):
        if key == 32:
            self.paused = not self.paused

    def _show(self, status):
        if not self.window.is_running():
            return
        with self.window.lock():
            mj.mj_copyData(self.display, self.env.model, self.env.data)
        self.window.set_texts((mj.mjtFont.mjFONT_NORMAL, None, f'{self.label}   {self.env.pose}   {self.speed:g}x',
                               f'{self.env.elapsed/1000:.2f} s   {status}'))
        self.window.sync(state_only=True)
        while self.paused and self.window.is_running():
            time.sleep(0.03)
            self.window.sync(state_only=True)
            self.deadline = time.monotonic()

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        with self.window.lock():
            self.window.cam.lookat[:] = (self.env.data.xpos[self.env.base] + self.env.data.site('tip').xpos) / 2
        self._show('')
        self.deadline = time.monotonic()
        return result

    def step(self, action):
        result = self.env.step(action)
        if self.window.is_running():
            self.deadline += self.env.cfg.period_ms / (1000 * self.speed)
            time.sleep(max(0, self.deadline - time.monotonic()))
            self.deadline = max(self.deadline, time.monotonic())
            self._show('Upright' if result[2] else f"{result[4]['tilt_deg']:.1f} deg")
        return result

    def close(self):
        self.window.close()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/ppo_imu_attitude500'))
    parser.add_argument('--pose', choices=(*POSES, *SECTORS), default=POSES[0])
    parser.add_argument('--seed', type=int, default=10046)
    parser.add_argument('--speed', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.speed <= 10:
        parser.error('Speed must be in (0, 10]')
    torch.set_num_threads(1)
    cfg = json.loads((args.run / 'settings.json').read_text(encoding='utf-8'))
    if args.pose in SECTORS and not cfg.get('c5'):
        parser.error('Sector replay needs a C5 run')
    policy = PPO.load(args.run / 'ppo.zip', device='cpu')
    env = LiveViewer(policy_env(Settings.from_saved(cfg)), f'PPO   Seed {args.seed}', args.speed)
    try:
        while env.window.is_running():
            key = 'sector' if args.pose in SECTORS else 'pose'
            obs, _ = env.reset(seed=args.seed, options={key: args.pose})
            while env.window.is_running():
                obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
                if done or timeout:
                    logging.info('Success=%s, elapsed=%d ms, tilt=%.4f deg',
                                 done, env.unwrapped.elapsed, info['tilt_deg'])
                    time.sleep(1)
                    break
    finally:
        env.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
