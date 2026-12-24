"""Replay a balance handoff with a frozen 24-input policy."""
import argparse
import logging
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from .curriculum import BALANCE_ORDER, STAGES
from .environment import Settings, V8StandEnv


class BalancePreview:
    def __init__(self, checkpoint, stage='B1'):
        self.env = V8StandEnv(Settings(torque_mode='bm50-peak'), stage=stage)
        self.policy = PPO.load(checkpoint, device='cpu')

    def record(self, group, seed):
        env = self.env
        obs, start = env.reset(seed=seed, options={'group': group})
        frames = []

        def capture(phase):
            stats = (f'{env.elapsed} ms   {phase}   倾角 {env._tilt_deg():.2f}°   '
                     f'角速度 {np.linalg.norm(env.gyro):.2f} rad/s   保持 {env.held_ms} ms')
            frames.append((env.data.qpos.copy(), stats))

        capture('接管')
        logging.info('%s source=%d ms %s', group, start['source_ms'], frames[0][1])
        while True:
            obs, _, done, timeout, info = env.step(self.policy.predict(obs, deterministic=True)[0])
            capture(info['outcome'] or ('保持' if env.held_ms else '寻稳'))
            if done or timeout:
                logging.info('%s %s', group, frames[-1][1])
                return frames

    def title(self, side):
        spec = STAGES[self.env.stage]
        return f'{side}脚落地后接管   {spec.stage}   目标 ≤ {self.env.balance_target_deg:g}°，保持 {spec.hold_ms} ms'

    def show(self, folder, seed):
        folder.mkdir(exist_ok=False)
        clips = [self.record(group, seed) for group in STAGES[self.env.stage].groups]
        model = self.env.model
        data = mj.MjData(model)
        camera = mj.MjvCamera()
        camera.lookat[:] = [0, 0, 0.14]
        camera.distance, camera.azimuth, camera.elevation = 0.52, 60, -8

        def pose(frame):
            data.qpos[:] = frame[0]
            mj.mj_forward(model, data)

        with mj.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as view:
            with view.lock():
                view.cam.lookat[:] = camera.lookat
                view.cam.distance = camera.distance
                view.cam.azimuth = camera.azimuth
                view.cam.elevation = camera.elevation
            for clip in clips:
                for i, frame in enumerate(clip):
                    if not view.is_running():
                        break
                    with view.lock():
                        pose(frame)
                    view.sync()
                    time.sleep(1 if i == 0 else 0.02)
        images = []
        font = ImageFont.truetype('msyh.ttc', 16)
        length = max(map(len, clips))
        with mj.Renderer(model, height=320, width=520) as renderer:
            for i in sorted(set(range(0, length, 2)) | {len(c)-1 for c in clips}):
                image = Image.new('RGB', (1040, 400), '#151820')
                draw = ImageDraw.Draw(image)
                for x, side, clip in zip((0, 520), ('左', '右'), clips):
                    frame = clip[min(i, len(clip)-1)]
                    pose(frame)
                    renderer.update_scene(data, camera=camera)
                    image.paste(Image.fromarray(renderer.render()), (x, 40))
                    draw.text((x+12, 8), self.title(side),
                              font=font, fill='#8fead6')
                    draw.text((x+12, 369), frame[1], font=font)
                images.append(image)
        images[0].save(folder / 'start.png')
        images[-1].save(folder / 'last.png')
        images[0].save(folder / 'balance.gif', save_all=True, append_images=images[1:],
                       duration=[1000] + [40]*(len(images)-2) + [1400], loop=0)
        self.env.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=490059)
    parser.add_argument('--stage', choices=BALANCE_ORDER, default='B1')
    args = parser.parse_args()
    BalancePreview(args.checkpoint, args.stage).show(args.out, args.seed)
