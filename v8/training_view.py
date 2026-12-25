from collections import deque
from copy import deepcopy
from multiprocessing import get_context
from threading import Event, Thread
from time import perf_counter, sleep
from xml.etree import ElementTree as ET
import logging
import queue

import mujoco as mj
import mujoco.viewer
import numpy as np

from .curriculum import REQUIRED_STREAK, STAGES
from .environment import MODEL_DIR, MODEL_XML, V8StandEnv, WALKING_STAGES
from .supervisor_panel import supervisor_panel_main


log = logging.getLogger(__name__)
FRAME_RATE = 60
BUFFER_EPISODES = 5
RESULT_SECONDS = 1.2
GROUP_ZH = {'train': '训练扰动', 'nominal': '无扰动', 'pitch': '俯仰扰动', 'roll': '侧倾扰动',
            'joint': '关节扰动', 'combined': '复合扰动', 'push_x+': '+X 推', 'push_x-': '-X 推',
            'push_y+': '+Y 推', 'push_y-': '-Y 推', 'lean_left': '左倾工况',
            'lean_right': '右倾工况', 'center': '居中工况', 'swing_left': '抬左脚',
            'swing_right': '抬右脚'}
PHASE_ZH = {'Balance': '调整中', 'Hold': '保持中', 'Pass': '通过', 'Fall': '倒地',
            'Shift': '移重中', 'Unload': '卸载中', 'Lift': '抬脚中', 'Settle': '回稳中',
            'Recover': '落地回稳', 'Transfer': '换脚准备'}
OUTCOME_ZH = {'PASS': '通过', 'Fall': '倒地', 'Hold short': '保持不足', 'Timeout': '超时',
              'Load error': '载荷偏差', 'No unload': '未卸载', 'Lift short': '抬脚不足',
              'No recontact': '未落地', 'Unstable': '未回稳', 'Missed step': '漏步'}


def scene(count):
    root = ET.parse(MODEL_XML).getroot()
    root.set('model', 'V8_Bird_R2 | S1 微屈站立 | 监督视图')
    ET.SubElement(root.find('visual'), 'quality', offsamples='0')
    root.find('compiler').set('meshdir', str(MODEL_DIR / 'meshes'))
    for name in ('keyframe', 'actuator', 'sensor'):
        node = root.find(name)
        if node is not None:
            root.remove(node)
    world = root.find('worldbody')
    body = world.find('body')
    world.remove(body)
    ET.SubElement(world, 'replicate', count=str(count)).append(body)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def _angle(value):
    return f'{value:+.1f}'


def _label(name, info, sigma, total, frame):
    start, qpos, target, tau, elapsed, reward = frame
    target_deg = np.degrees(target)
    actual_deg = np.degrees(qpos[7:13])
    outcome = info.get('outcome') or ''
    phase = OUTCOME_ZH.get(outcome, PHASE_ZH.get(info.get('phase'), outcome or '进行中'))
    if info.get('landing_only') and not outcome and info['phase'] != 'Transfer':
        phase = ('引导迈步' if info['guided'] else f'主动回稳 {info["held_ms"]} ms')
    group = GROUP_ZH.get(info.get('group'), info.get('group', ''))
    if 'balance_active' in info and not outcome:
        phase = 'B2 平衡接管' if info['balance_active'] else 'W3.1 行走'
    if info.get('stage') == 'W1':
        force_line = (f'左载 目标 {100 * info["target_left_ratio"]:.0f}%  '
                      f'实际 {100 * info["left_load_ratio"]:.1f}%  '
                      f'足力 {info["lfz_n"]:.1f}/{info["rfz_n"]:.1f} N')
    elif info.get('stage') in WALKING_STAGES:
        side = '左' if info.get('swing_side', 1) > 0 else '右'
        force_line = (f'摆动{side} 净空 {info.get("swing_clearance_mm", 0.0):.1f}mm  '
                      f'力 {info.get("swing_force_n", 0.0):.1f}N  '
                      f'支撑 {info.get("support_force_n", 0.0):.1f}N')
    else:
        force_line = f'足底法向力  左 {info["lfz_n"]:.1f} N / 右 {info["rfz_n"]:.1f} N'
    lines = [
        f'{name}  [{group}]  {phase}',
        f'时间 {elapsed / 1000:.2f} s   倾角 {info["tilt_deg"]:.2f}°   高度 {info["torso_z_mm"]:.1f} mm',
        '目标 / 实际  (°)',
        f'左 滚 {_angle(target_deg[0])}/{_angle(actual_deg[0])}  俯 {_angle(target_deg[1])}/{_angle(actual_deg[1])}  '
        f'膝 {_angle(target_deg[2])}/{_angle(actual_deg[2])}',
        f'右 滚 {_angle(target_deg[3])}/{_angle(actual_deg[3])}  俯 {_angle(target_deg[4])}/{_angle(actual_deg[4])}  '
        f'膝 {_angle(target_deg[5])}/{_angle(actual_deg[5])}',
        force_line,
        (f'完成 {info["completed_steps"]}/{info["step_goal"]} 步  前移 {info["dx_mm"]:.0f} mm  奖励 {total:+.2f}'
         if info.get('step_goal') else f'连续保持 {info["held_ms"] / 1000:.1f} s   累计奖励 {total:+.2f}'),
        f'本步奖励 {reward:+.4f}   探索噪声 σ={sigma:.2f}',
    ]
    return '\n'.join(lines)


class Sample:
    def __init__(self, name):
        self.name = name
        self.playing = deque()
        self.label = f'{name}\n等待回合画面…'
        self.total = 0.0

    def reset(self):
        self.playing.clear()
        self.label = f'{self.name}\n等待回合画面…'
        self.total = 0.0

    def push(self, info, sigma=0.0):
        frame = info['frame']
        if 'initial' in info:
            self.total = 0.0
        self.total += frame[5]
        self.label = _label(self.name, info, sigma, self.total, frame)
        self.playing.append((frame[0], frame[1], self.label))

    def draw(self, dest, fraction):
        if not self.playing:
            return
        start, end, self.label = self.playing[0]
        dest[:] = (1.0 - fraction) * start + fraction * end
        if start[3:7] @ end[3:7] < 0:
            dest[3:7] -= 2.0 * fraction * end[3:7]
        dest[3:7] /= np.linalg.norm(dest[3:7])
        if fraction >= 1.0:
            self.playing.popleft()


class Comparison:
    def __init__(self, cfg, count, policy, stage='S1'):
        self.samples = [Sample(name) for name in ('探索', '当前', '最佳')[:count]]
        def branch():
            if stage in ('B3.1', 'B3.2'):
                from .fusion_preview import ArbitrationEnv
                return ArbitrationEnv(cfg, capture=True, course=stage)
            return V8StandEnv(cfg, capture=True, stage=stage)
        self.branches = [(branch(), deepcopy(policy))
                         for _ in range(max(0, count - 1))]
        self.count = count
        self.period = cfg.period_ms
        self.horizon = cfg.episode_ms // cfg.period_ms
        self.best = None
        self.active = []

    def set_best(self, policy):
        self.best = deepcopy(policy.state_dict())

    def start(self, info, state, best):
        self.active = []
        for index, (env, frozen) in enumerate(self.branches):
            sample = self.samples[index + 1]
            sample.reset()
            if index == 1 and best is None:
                sample.label = '最佳\n等待首次评估…'
                continue
            frozen.load_state_dict(state if index == 0 else best)
            obs = env.restore_start(info)
            self.active.append((env, frozen, sample, obs))

    def advance(self):
        pending = []
        for env, policy, sample, obs in self.active:
            if not sample.playing:
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, done, timeout, info = env.step(action)
                sample.push(info, 0.0)
                if done or timeout:
                    continue
            pending.append((env, policy, sample, obs))
        self.active = pending


class Playback(Comparison):
    def __init__(self, cfg, count, policy, stage='S1'):
        super().__init__(cfg, count, policy, stage)
        self.queue = deque(maxlen=BUFFER_EPISODES)
        self.pending = None
        self.clip = None
        self.replaying = False
        self.single_worker = count == 1

    def feed(self, info, policy, sigma):
        if 'initial' in info:
            self.pending = None
            if self.single_worker:
                self.pending = (None, None, [])
            else:
                self.pending = (deepcopy(policy.state_dict()), self.best, [])
        if self.pending is None:
            return
        frames = self.pending[2]
        frames.append((info, sigma))
        if info.get('is_success') or info.get('outcome') or len(frames) >= self.horizon:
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
    def __init__(self, cfg, count, policy, target_steps, workers=1, stage='S1'):
        super().__init__(cfg, count, policy, stage)
        self.target_steps = target_steps
        self.workers = workers
        self.stage = stage
        self.stage_name = STAGES[stage].name
        self.streak = 0
        self.required_streak = REQUIRED_STREAK
        self.awaiting_review = False
        self.steps = 0
        self.sigma = 0.0
        self.cpu = 0.0
        self.eval_text = '等待首次评估'
        self.paused = False
        self.result_time = 0.0
        self.status = ('V8_Bird_R2 · S1 微屈站立', '等待训练数据…', '')
        self.stop = Event()
        self.model = scene(count)
        self.data = mj.MjData(self.model)
        self.spacing = (np.arange(count) - (count - 1) / 2.0) * 0.52
        self.data.qpos.reshape(count, -1)[:, 0] = self.spacing
        mj.mj_forward(self.model, self.data)
        self.window = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=self._key, show_left_ui=False, show_right_ui=False)
        track_body = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, f'Torso{count // 2}')
        with self.window.lock():
            if track_body >= 0:
                self.window.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
                self.window.cam.trackbodyid = track_body
            else:
                self.window.cam.lookat[:] = (0.0, 0.0, 0.12)
            self.window.cam.distance = 0.64 + 0.42 * (count - 1)
            self.window.cam.azimuth = 140
            self.window.cam.elevation = -15
            self.window.opt.geomgroup[3] = 0
            self.window.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            self.window.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.panel = None
        self.panel_queue = None
        self.panel_stop = None
        try:
            context = get_context('spawn')
            self.panel_queue = context.Queue(maxsize=1)
            self.panel_stop = context.Event()
            self.panel = context.Process(target=supervisor_panel_main,
                                         args=(self.panel_queue, self.panel_stop), daemon=True)
            self.panel.start()
        except Exception:
            log.exception('Could not launch Chinese HUD overlay')
            self.panel = None
        self.intervals = []
        self.thread = Thread(target=self._loop, name='v8-view', daemon=True)
        self.thread.start()

    def _key(self, key):
        if key == 32:
            self.paused = not self.paused

    def feed(self, info, steps, sigma, policy):
        self.steps = steps
        self.sigma = sigma
        super().feed(info, policy, sigma)

    def set_eval(self, result):
        self.eval_text = f'最低 {100 * result["min_rate"]:.1f}% / 平均 {100 * result["mean_rate"]:.1f}%'

    def set_cpu(self, value):
        self.cpu = float(value)

    def reset_eval(self):
        self.eval_text = '等待首次评估'

    def set_stage(self, stage):
        self.stage = stage
        self.stage_name = STAGES[stage].name
        for env, _ in self.branches:
            env.stage = stage
        self.queue.clear()
        self.pending = None
        self.clip = None
        self.active = []
        for sample in self.samples:
            sample.reset()

    def set_progress(self, progress):
        self.stage = progress.stage
        self.stage_name = STAGES[progress.stage].name
        self.streak = progress.streak
        self.awaiting_review = progress.awaiting_review

    def _publish_panel(self):
        if self.panel_queue is None or self.panel is None or not self.panel.is_alive():
            return
        state = '已暂停（空格继续）' if self.paused else '运行中（空格暂停）'
        gate = '等待 review' if self.awaiting_review else f'连续达标 {self.streak}/{self.required_streak}'
        payload = {
            'title': f'V8_Bird_R2 · {self.stage_name}',
            'status': (f'训练步数 {self.steps:,} / {self.target_steps:,}    '
                       f'最近评估：{self.eval_text}    探索噪声 σ={self.sigma:.2f}    {gate}\n'
                       f'系统 CPU {self.cpu:.0f}%    {self.workers} 线程    '
                       f'{state}    画面从左到右：探索 / 当前 / 最佳'),
            'count': len(self.samples),
            'panels': [sample.label for sample in self.samples],
        }
        try:
            while True:
                self.panel_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.panel_queue.put_nowait(payload)
        except queue.Full:
            pass

    def _loop(self):
        last = deadline = perf_counter()
        self.elapsed = 0.0
        last_panel = 0.0
        try:
            while not self.stop.is_set() and self.window.is_running():
                now = perf_counter()
                self.intervals.append(1000.0 * (now - last))
                self._draw(now - last)
                if now - last_panel >= 0.1:
                    self._publish_panel()
                    last_panel = now
                last = now
                deadline = max(deadline + 1.0 / FRAME_RATE, perf_counter())
                sleep(max(0.0, deadline - perf_counter()))
        except Exception:
            log.exception('Viewer stopped unexpectedly')
        finally:
            self.stop.set()

    def _draw(self, dt):
        if not self.paused and self.result_time > 0:
            self.result_time = max(0.0, self.result_time - dt)
        elif not self.paused:
            self.advance()
            self.elapsed += min(dt, self.period / 1000.0) if self.clip else 0.0
            fraction = min(1.0, self.elapsed * 1000.0 / self.period)
            with self.window.lock():
                poses = self.data.qpos.reshape(len(self.samples), -1)
                for sample, pose, x in zip(self.samples, poses, self.spacing):
                    if sample.playing:
                        sample.draw(pose, fraction)
                        pose[0] += x
                        if self.single_worker and not sample.playing:
                            self.result_time = RESULT_SECONDS
            if fraction >= 1.0:
                self.elapsed -= self.period / 1000.0
            if self.single_worker and not self.samples[0].playing:
                self.elapsed = 0.0
        self.window.sync(state_only=True)

    def is_running(self):
        if self.stop.is_set() or not self.window.is_running():
            return False
        if self.panel is not None and (not self.panel.is_alive() or self.panel_stop.is_set()):
            return False
        return True

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        if self.intervals:
            values = np.asarray(self.intervals)
            log.info('Viewer: %d frames, %.1f Hz, p95=%.1f ms, max=%.1f ms',
                     len(values), 1000.0 / np.mean(values), np.percentile(values, 95), np.max(values))
        self.window.close()
        if self.panel is not None:
            try:
                if self.panel_queue is not None:
                    self.panel_queue.put_nowait(None)
            except Exception:
                pass
            if self.panel_stop is not None:
                self.panel_stop.set()
            self.panel.join(timeout=2.0)
            if self.panel.is_alive():
                self.panel.terminate()
        for env, _ in self.branches:
            env.close()
