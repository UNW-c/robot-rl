"""Single MuJoCo scene for bounded, real-time playback of training samples."""
from collections import deque
from copy import deepcopy
from time import monotonic
from xml.etree import ElementTree as ET

import mujoco as mj
import mujoco.viewer
import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file

from .curriculum import CourseEnv
from .environment import MODEL_DIR, MODEL_FILES


def scene(cfg, count):
    root = ET.parse(MODEL_DIR / MODEL_FILES[cfg.torque_limit_nm]).getroot()
    root.set('model', 'BM50 R4 | CPU PPO | Training')
    root.find('compiler').set('meshdir', str(MODEL_DIR / 'meshes'))
    for name in ('keyframe', 'actuator', 'sensor'):
        root.remove(root.find(name))
    world = root.find('worldbody')
    body = world.find('body')
    world.remove(body)
    ET.SubElement(world, 'replicate', count=str(count)).append(body)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Sample:
    def __init__(self, name):
        self.name = name
        self.playing = deque()
        self.label = name + '\nWaiting'
        self.total = 0.

    def push(self, info, sigma=0.):
        first, last, ms, target, reward = info['frame']
        if 'initial' in info:
            self.total = 0.
            self.offset = first[:2].copy()
        self.total += reward
        a0, a1 = np.rad2deg(last[7:])
        phase = 'PASS' if info['is_success'] else info['phase']
        label = (f"{self.name}  C{info['course']}  {phase}\n"
                 f'A0  {target[0]:+.1f} / {a0:+.1f} deg\n'
                 f'A1  {target[1]:+.1f} / {a1:+.1f} deg\n'
                 f"Noise {sigma:.1f}  Tilt {info['tilt_deg']:.1f}\n"
                 f"Hold {info['held_ms']/1000:.1f}s  R {self.total:+.2f}\n"
                 f'{ms/1000:.1f}s  Step {reward:+.2f}')
        self.playing.append((first, last, label))

    def draw(self, dest, fraction):
        if not self.playing:
            return
        start, end, self.label = self.playing[0]
        # Shortest quaternion interpolation, for display only.
        dest[:] = (1 - fraction) * start + fraction * end
        if start[3:7] @ end[3:7] < 0:
            dest[3:7] -= 2 * fraction * end[3:7]
        dest[3:7] /= np.linalg.norm(dest[3:7])
        dest[:2] -= self.offset
        if fraction >= 1:
            self.playing.popleft()


class Comparison:
    """One sampled trajectory and up to two deterministic branches from the same state."""
    def __init__(self, cfg, count, policy):
        self.samples = [Sample(name) for name in ('Explore', 'Current', 'Best')[:count]]
        self.branches = [(CourseEnv(cfg, capture=True), deepcopy(policy)) for _ in range(count - 1)]
        self.period = cfg.period_ms
        self.horizon = cfg.episode_ms // self.period
        self.best = None
        self.recording = False
        self.active = []

    def set_best(self, policy):
        self.best = deepcopy(policy.state_dict()) if policy is not None else None

    def load_best(self, path):
        _, parameters, _ = load_from_zip_file(path, device='cpu', load_data=False)
        self.best = parameters['policy']

    def feed(self, info, policy, level, remaining, obs):
        if 'initial' in info:
            self.recording = False
            if (self.active or info['course'] != level or remaining < self.horizon
                    or any(s.playing for s in self.samples)):
                return
            self.recording = True
            self.active = []
            for i, (env, frozen) in enumerate(self.branches):
                sample = self.samples[i + 1]
                if i == 1 and self.best is None:
                    sample.label = 'Best\nAwaiting evaluation'
                    continue
                frozen.load_state_dict(policy.state_dict() if i == 0 else self.best)
                self.active.append((env, frozen, sample, env.restore_start(info)))
        if self.recording:
            self.samples[0].push(info, policy.sigma_deg(obs)[0].item())

    def advance(self):
        # Advance each deterministic copy only at playback speed, outside PPO.
        pending = []
        for env, policy, sample, obs in self.active:
            if not sample.playing:
                obs, _, done, timeout, info = env.step(policy.predict(obs, deterministic=True)[0])
                sample.push(info)
                if done or timeout:
                    continue
            pending.append((env, policy, sample, obs))
        self.active = pending


class TrainingView(Comparison):
    def __init__(self, cfg, count, policy):
        super().__init__(cfg, count, policy)
        self.model = scene(cfg, count)
        self.data = mj.MjData(self.model)
        self.paused = False
        self.last = self.begin = monotonic()
        self.spacing = (np.arange(count) - (count - 1) / 2) * 0.68
        self.data.qpos.reshape(count, -1)[:, 0] = self.spacing
        mj.mj_forward(self.model, self.data)
        self.window = mujoco.viewer.launch_passive(self.model, self.data, key_callback=self._key,
                                                  show_left_ui=False, show_right_ui=False)
        with self.window.lock():
            self.window.cam.lookat[:] = (0, 0, 0.13)
            self.window.cam.distance = 0.78 + 0.48 * (count - 1)
            self.window.cam.azimuth = 90
            self.window.cam.elevation = -22
            self.window.opt.geomgroup[3] = 0

    def _key(self, key):
        if key == 32:
            self.paused = not self.paused

    def update(self, title, details, status):
        if not self.window.is_running():
            return False
        now = monotonic()
        if now - self.last < 1 / 30:
            return True
        self.last = now
        if not self.paused:
            fraction = min(1., (now - self.begin) * 1000 / self.period)
            self.advance()
            with self.window.lock():
                poses = self.data.qpos.reshape(len(self.samples), -1)
                for sample, pose, x in zip(self.samples, poses, self.spacing):
                    if sample.playing:
                        sample.draw(pose, fraction)
                        pose[0] += x
            if fraction >= 1:
                self.begin = max(self.begin + self.period / 1000, now - 1 / 30)
        else:
            self.begin = now
        grid, font = mj.mjtGridPos, mj.mjtFont.mjFONT_NORMAL
        state = 'PAUSED' if self.paused else status
        slots = {1: [grid.mjGRID_BOTTOM], 2: [grid.mjGRID_BOTTOMLEFT, grid.mjGRID_BOTTOMRIGHT],
                 3: [grid.mjGRID_BOTTOMLEFT, grid.mjGRID_BOTTOM, grid.mjGRID_BOTTOMRIGHT]}
        texts = [(font, grid.mjGRID_TOPLEFT, title, ''),
                 (font, grid.mjGRID_TOPRIGHT, f'{details}\n{state}', ''),
                 (font, grid.mjGRID_TOP, 'Target / actual\nSpace  Pause', '')]
        texts.extend((font, pos, sample.label, '') for pos, sample in zip(slots[len(self.samples)], self.samples))
        self.window.set_texts(texts)
        self.window.sync(state_only=True)
        return True

    def close(self):
        self.window.close()
        for env, _ in self.branches:
            env.close()
