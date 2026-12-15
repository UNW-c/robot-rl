"""Single MuJoCo scene for bounded, real-time playback of training samples."""
from collections import deque
from copy import deepcopy
import logging
from threading import Event, Thread
from time import perf_counter, sleep
from xml.etree import ElementTree as ET

import mujoco as mj
import mujoco.viewer
import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file

from .curriculum import CourseEnv
from .environment import MODEL_DIR, MODEL_FILES

log = logging.getLogger(__name__)
FRAME_RATE = 60
BUFFER_EPISODES = 5
RESULT_SECONDS = 1.5
SIDE = {'x90': '-Y', 'x-90': '+Y', 'y90': '+X', 'y-90': '-X'}


def scene(cfg, count):
    root = ET.parse(MODEL_DIR / MODEL_FILES[cfg.torque_limit_nm]).getroot()
    root.set('model', 'BM50 R4 | CPU PPO | Training')
    ET.SubElement(root.find('visual'), 'quality', offsamples='0')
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
        phase = info.get('outcome') or info['phase']
        direction = SIDE.get(info['pose'], '') if info['course'] > 1 else ''
        if 'azimuth_deg' in info:
            direction = f"{info['azimuth_deg']:.1f} deg"
        if 'episode_id' in info:
            direction += f"  #{info['episode_id']}"
        elif info['course'] == 4:
            direction += ' ' + info['lift_start']
        label = (f"{self.name}  C{info['course']} {direction}  {phase}\n"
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
        self.best = {}
        self.active = []

    def set_best(self, policy, level):
        self.best[level] = deepcopy(policy.state_dict())

    def load_best(self, path, level):
        _, parameters, _ = load_from_zip_file(path, device='cpu', load_data=False)
        self.best[level] = parameters['policy']

    def start(self, info, state, best):
        self.active = []
        for i, (env, frozen) in enumerate(self.branches):
            sample = self.samples[i + 1]
            if i == 1 and best is None:
                sample.label = 'Best\nAwaiting evaluation'
                continue
            frozen.load_state_dict(state if i == 0 else best)
            self.active.append((env, frozen, sample, env.restore_start(info)))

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


class Playback(Comparison):
    """Producer snapshots complete rollouts. Only the display thread touches playback state."""
    def __init__(self, cfg, count, policy):
        super().__init__(cfg, count, policy)
        self.queue = deque(maxlen=BUFFER_EPISODES)
        self.pending = None
        self.clip = None
        self.replaying = False
        self.single_worker = count == 1

    def feed(self, info, policy, level, remaining, obs):
        if 'initial' in info:
            self.pending = None
            if self.single_worker:
                # No comparison network. Keep real samples even across PPO updates.
                self.pending = (None, None, [])
            elif info['course'] == level and remaining >= self.horizon:
                self.pending = (deepcopy(policy.state_dict()), self.best.get(level), [])
        if self.pending is None:
            return
        frames = self.pending[2]
        frames.append((info, policy.sigma_deg(obs)[0].item()))
        if info['is_success'] or info.get('lift_end') or len(frames) >= self.horizon:
            self.queue.append(self.pending)
            self.pending = None

    def advance(self):
        if not self.active and not any(sample.playing for sample in self.samples):
            if self.single_worker and not self.queue:
                return
            self.replaying = not self.queue
            if self.queue:
                self.clip = self.queue.popleft()
            if self.clip is None:
                return
            state, best, frames = self.clip
            self.start(frames[0][0], state, best)
            for info, sigma in frames:
                self.samples[0].push(info, sigma)
        super().advance()


class TrainingView(Playback):
    def __init__(self, cfg, count, policy):
        super().__init__(cfg, count, policy)
        self.model = scene(cfg, count)
        self.data = mj.MjData(self.model)
        self.paused = False
        self.result_time = 0.
        self.status = ('BM50', '', 'Starting')
        self.stop = Event()
        self.intervals = {name: deque(maxlen=36000) for name in ('sampling', 'evaluation')}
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
            self.window.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            self.window.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.thread = Thread(target=self._loop, name='bm50-view', daemon=True)
        self.thread.start()

    def _key(self, key):
        if key == 32:
            self.paused = not self.paused

    def update(self, title, details, status):
        self.status = (title, details, status)
        return not self.stop.is_set()

    def _loop(self):
        last = deadline = perf_counter()
        self.elapsed = 0.
        try:
            while not self.stop.is_set() and self.window.is_running():
                now = perf_counter()
                title, details, status = self.status
                self._draw(now - last, title, details, status)
                if self.clip is not None and not self.paused:
                    phase = 'evaluation' if status.startswith('Eval') else 'sampling'
                    self.intervals[phase].append(1000 * (now - last))
                last = now
                deadline = max(deadline + 1 / FRAME_RATE, perf_counter())
                # Python 3.11 uses a high-resolution waitable timer on Windows.
                sleep(max(0., deadline - perf_counter()))
        except Exception:
            log.exception('Viewer stopped unexpectedly')
        finally:
            self.stop.set()

    def _draw(self, dt, title, details, status):
        if not self.paused and self.result_time > 0:
            self.result_time = max(0., self.result_time - dt)
        elif not self.paused:
            self.advance()
            self.elapsed += min(dt, self.period / 1000) if self.clip else 0.
            fraction = min(1., self.elapsed * 1000 / self.period)
            with self.window.lock():
                poses = self.data.qpos.reshape(len(self.samples), -1)
                for sample, pose, x in zip(self.samples, poses, self.spacing):
                    if sample.playing:
                        sample.draw(pose, fraction)
                        pose[0] += x
                        if self.single_worker and not sample.playing:
                            self.result_time = RESULT_SECONDS
            if fraction >= 1:
                self.elapsed -= self.period / 1000
            if self.single_worker and not self.samples[0].playing:
                self.elapsed = 0.
        grid, font = mj.mjtGridPos, mj.mjtFont.mjFONT_NORMAL
        state = 'PAUSED' if self.paused else status
        if self.replaying and self.clip is not None:
            state += '  Replay'
        slots = {1: [grid.mjGRID_BOTTOM], 2: [grid.mjGRID_BOTTOMLEFT, grid.mjGRID_BOTTOMRIGHT],
                 3: [grid.mjGRID_BOTTOMLEFT, grid.mjGRID_BOTTOM, grid.mjGRID_BOTTOMRIGHT]}
        texts = [(font, grid.mjGRID_TOPLEFT, title, ''),
                 (font, grid.mjGRID_TOPRIGHT, f'{details}\n{state}', ''),
                 (font, grid.mjGRID_TOP, 'Target / actual\nSpace  Pause', '')]
        texts.extend((font, pos, sample.label, '') for pos, sample in zip(slots[len(self.samples)], self.samples))
        if texts != getattr(self, '_texts', None):
            self.window.set_texts(texts)
            self._texts = texts
        self.window.sync(state_only=True)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.window.close()
        for phase, ms in self.intervals.items():
            if ms:
                log.info('Viewer %s: %d syncs, %.1f Hz, p95=%.1f ms, max=%.1f ms, gaps>100ms=%d',
                         phase, len(ms), 1000 / np.mean(ms), np.percentile(ms, 95), max(ms),
                         np.count_nonzero(np.asarray(ms) > 100))
        for env, _ in self.branches:
            env.close()
