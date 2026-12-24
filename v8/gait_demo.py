"""Independent contact-based validation and real-time replay of V8 alternating steps."""
import argparse
import logging
import time

import numpy as np

from .bird_gait import BirdGait
from .environment import Settings, V8StandEnv, W2_MIN_CLEARANCE_M


class GaitDemo:
    def __init__(self, gait, steps):
        self.gait = gait
        self.steps = steps
        self.end = gait.start_ms + steps * gait.step_ms
        self.env = V8StandEnv(Settings(torque_mode='bm50-peak', episode_ms=self.end + 1000), stage='W2')

    def run(self, seed, first, viewer=None):
        e = self.env
        e.reset(seed=seed, options={'group': 'swing_left' if first > 0 else 'swing_right'})
        height = np.zeros(self.steps)
        landed = np.zeros(self.steps, dtype=bool)
        lifted = np.zeros(self.steps, dtype=bool)
        yaw = []
        tilt = 0.0
        start = time.perf_counter()
        while True:
            k = (e.elapsed - self.gait.start_ms) // self.gait.step_ms
            command = self.gait.action(e.elapsed, first, self.steps)
            _, _, fall, done, info = e.step(command)
            mat = e.data.xmat[e.torso]
            yaw.append(np.arctan2(mat[3], mat[0]))
            tilt = max(tilt, info['tilt_deg'])
            if 0 <= k < self.steps:
                side = (k + int(first < 0)) % 2
                forces = (info['lfz_n'], info['rfz_n'])
                h = e._foot_clearance('LR'[side])
                if forces[1-side] >= e.cfg.foot_force_min_n and forces[side] <= 1.0:
                    height[k] = max(height[k], h * 1000)
                    lifted[k] |= h >= W2_MIN_CLEARANCE_M
                elif lifted[k] and forces[side] >= e.cfg.foot_force_min_n:
                    landed[k] = True
            if viewer is not None:
                if not viewer.is_running():
                    return None
                viewer.cam.lookat[:2] = e.data.qpos[:2]
                viewer.sync()
                time.sleep(max(0, start + e.elapsed / 1000 - time.perf_counter()))
            if fall or done:
                break
        delta = np.degrees(np.unwrap(yaw) - yaw[0])
        return [landed.sum(), fall, height.min(), height.mean(), height.max(), tilt,
                delta[-1], np.max(np.abs(delta)), e.data.qpos[0] * 1000, e.data.qpos[1] * 1000]

    def show(self, seed):
        import mujoco.viewer
        with mujoco.viewer.launch_passive(self.env.model, self.env.data) as viewer:
            viewer.cam.distance = 0.75
            viewer.cam.lookat[2] = 0.15
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -14
            for first in (1, -1):
                result = self.run(seed, first, viewer)
                if result is None:
                    break
                logging.info('First side %d: %s', first, np.round(result, 2))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('--step-ms', type=int, default=400)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--amplitude', type=float, default=0.72)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trials', type=int, default=0, help='paired seeds without viewer')
    args = parser.parse_args()
    if args.steps < 1 or args.step_ms < 120 or args.step_ms % 10 or not 0 < args.amplitude <= 1:
        parser.error('Expected positive steps, step-ms >=120 in 10 ms increments, amplitude in (0,1]')
    demo = GaitDemo(BirdGait(step_ms=args.step_ms, amplitude=args.amplitude), args.steps)
    try:
        logging.info('landed,fall,min/mean/max clearance mm,tilt deg,end/peak yaw deg,x/y mm')
        if args.trials:
            rows = np.array([demo.run(seed, side) for seed in range(args.seed, args.seed + args.trials)
                             for side in (1, -1)])
            logging.info('Complete without fall: %d/%d; min/mean/max: %s',
                         np.sum((rows[:, 0] == args.steps) & (rows[:, 1] == 0)), len(rows),
                         np.array([rows.min(0), rows.mean(0), rows.max(0)]).round(2))
        else:
            demo.show(args.seed)
    finally:
        demo.env.close()
