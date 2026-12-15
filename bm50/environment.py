from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path
from xml.etree import ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / 'models/bm50_r4'
# Names follow the legacy rotation axes, not the horizontal force axes.
PUSH_XY = {'x90': (0, -1), 'x-90': (0, 1), 'y90': (1, 0), 'y-90': (-1, 0)}
POSES = tuple(PUSH_XY)
RATED_NM = 0.060
PEAK_NM = 0.423
MODEL_FILES = {RATED_NM: 'self_rising_bm50.xml', PEAK_NM: 'self_rising_bm50_peak.xml'}
REMAINING_ERROR = 0.05
GYRO_SCALE_RAD_S = 10.0
GRAVITY_M_S2 = 9.81


@dataclass(frozen=True)
class Settings:
    include_attitude: bool = True
    response_ms: int = 500
    reset_ms: int = 100
    push_ms: int = 80
    push_min_n: float = 6.0
    push_max_n: float = 8.0
    fall_ms: int = 520
    period_ms: int = 50
    episode_ms: int = 8000
    hold_ms: int = 500
    tilt_deg: float = 15.0
    max_spin: float = 0.5
    # Simulation-only position servo estimates, not measured driver gains.
    kp: float = 1.0
    kv: float = 0.02
    jitter_deg: float = 2.0
    torque_limit_nm: float = PEAK_NM
    curriculum: bool = False
    home_deg: float = 5.0
    c4_guide: bool = False
    c5: bool = False

    @classmethod
    def from_saved(cls, saved, *, resume_training=False):
        config = dict(saved)
        config.setdefault('include_attitude', False)
        # Older runs used the rated model. Only migrate them when training again.
        if resume_training:
            config['torque_limit_nm'] = PEAK_NM
        else:
            config.setdefault('torque_limit_nm', RATED_NM)
        if 'push_ms' not in config:
            # Legacy reset_ms was a free-fall delay, not upright settling time.
            config.pop('reset_ms', None)
        return cls(**config)


def imu_up_from_euler(roll_deg: float, pitch_deg: float) -> np.ndarray:
    """World up in IMU axes for ZYX yaw-pitch-roll; heading cancels out."""
    roll, pitch = radians(roll_deg), radians(pitch_deg)
    return np.array([-sin(pitch), cos(pitch) * sin(roll), cos(pitch) * cos(roll)])


def position_model(cfg: Settings) -> mj.MjModel:
    # Keep the original XML usable by the passive C baseline.
    limit = cfg.torque_limit_nm
    if limit not in MODEL_FILES:
        raise ValueError(f'No BM50 model for torque limit {limit} N·m')
    root = ET.parse(MODEL_DIR / MODEL_FILES[limit]).getroot()
    root.find('compiler').set('meshdir', str(MODEL_DIR / 'meshes'))
    # An isolated step reaches 95% of the requested reference at response_ms.
    timeconst = -cfg.response_ms / (1000 * np.log(REMAINING_ERROR))
    for motor in root.findall('actuator/motor'):
        joint = root.find(f".//joint[@name='{motor.get('joint')}']")
        motor.tag = 'position'
        motor.attrib.update(ctrlrange=joint.get('range'), kp=str(cfg.kp), kv=str(cfg.kv),
                            timeconst=str(timeconst))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.actuator_actearly[:] = True  # Use the updated reference on the very first physics step.
    if not (model.nu == 2 and model.actuator_forcelimited.all()
            and np.all(model.actuator_forcerange == [-limit, limit])
            and np.all(model.actuator_gear[:, 0] == 1)):
        raise ValueError(f'Expected two unit-gear actuators limited to ±{limit} N·m')
    return model


class RightingEnv(gym.Env):
    def __init__(self, cfg=Settings(), poses=POSES):
        super().__init__()
        self.cfg = cfg
        self.delay_ms = 0
        self.poses = tuple(poses)
        if not self.poses or not set(self.poses) <= set(POSES):
            raise ValueError('Select a side fall direction')
        if not (0 < cfg.push_min_n <= cfg.push_max_n and cfg.push_ms > 0 and cfg.fall_ms > 0):
            raise ValueError('Invalid push parameters')
        if (cfg.response_ms <= 0 or cfg.reset_ms < 0 or cfg.period_ms <= 0 or cfg.hold_ms <= 0
                or cfg.episode_ms < cfg.hold_ms
                or cfg.episode_ms % cfg.period_ms or cfg.hold_ms % cfg.period_ms):
            raise ValueError('Invalid response, control period, hold or episode time')
        self.model = position_model(cfg)
        self.data = mj.MjData(self.model)
        if not np.isclose(self.model.opt.timestep, 0.001):
            raise ValueError('The R4 model must use 1 ms physics steps')
        self.base = self.model.body('base_link').id
        self.push_body = self.model.body('link1').id
        self.ground = self.model.geom('ground').id
        self.limits = self.model.actuator_ctrlrange[:, 1].copy()
        self.accel = self.data.sensor('accelerometer').data
        self.gyro = self.data.sensor('gyro').data
        self.positions = [self.data.sensor(name).data for name in ('A0_jointpos', 'A1_jointpos')]
        self.attitude = self.data.sensor('attitude').data if cfg.include_attitude else None
        self.imu_rotation = np.empty(9)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(11 if cfg.include_attitude else 8,), dtype=np.float32)

    def _observe(self):
        angles = np.concatenate(self.positions)
        features = [self.accel / GRAVITY_M_S2, self.gyro / GYRO_SCALE_RAD_S, angles / self.limits]
        if self.attitude is not None:
            # Equivalent to imu_up_from_euler, including at pitch +/-90 degrees.
            mj.mju_quat2Mat(self.imu_rotation, self.attitude)
            features.append(self.imu_rotation[6:9])
        return np.concatenate(features, dtype=np.float32)

    def _base_contact(self):
        return any(self.ground in pair and self.base in self.model.geom_bodyid[pair]
                   for pair in self.data.contact.geom)

    def _push(self, direction, jitter, duration, force_range, fall_target=None):
        cfg, d = self.cfg, self.data
        mj.mj_resetDataKeyframe(self.model, d, self.model.key('x0').id)
        d.qpos[7:] += self.np_random.uniform(-jitter, jitter, 2)
        d.act[:] = d.ctrl[:] = d.qpos[7:]
        if cfg.reset_ms:
            mj.mj_step(self.model, d, nstep=cfg.reset_ms)
        force = self.np_random.uniform(*force_range)
        d.xfrc_applied[self.push_body, :2] = direction * force
        mj.mj_step(self.model, d, nstep=duration)
        d.xfrc_applied.fill(0)
        if fall_target is not None:
            d.ctrl[:] = fall_target
        mj.mj_step(self.model, d, nstep=cfg.fall_ms)
        mj.mj_forward(self.model, d)
        return force

    def _push_to_side(self, jitter):
        cfg, d = self.cfg, self.data
        direction = np.asarray(PUSH_XY[self.pose])
        for _ in range(8):
            force = self._push(direction, jitter, cfg.push_ms, (cfg.push_min_n, cfg.push_max_n))
            up = d.xmat[self.base, 6:9]
            tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
            if 70 <= tilt <= 120 and -up[:2] @ direction > 0.8 and self._base_contact():
                return {'pose': self.pose, 'push_n': force, 'tilt_deg': tilt}
        raise RuntimeError(f'No valid grounded side fall for {self.pose}; check push settings')

    def _initial_state(self, opts, jitter):
        return self._push_to_side(jitter)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self.pose = opts['pose'] if 'pose' in opts else str(self.np_random.choice(self.poses))
        if self.pose not in self.poses:
            raise ValueError(self.pose)
        jitter = np.deg2rad(opts.get('jitter_deg', self.cfg.jitter_deg))
        info = self._initial_state(opts, jitter)
        self.elapsed = self.held = 0
        self.best_up = float(np.clip(self.data.xmat[self.base, 8], -1, 1))
        return self._observe(), info

    def _integrate(self, target):
        if self.delay_ms:
            mj.mj_step(self.model, self.data, nstep=self.delay_ms)
        self.data.ctrl[:] = target
        mj.mj_step(self.model, self.data, nstep=self.cfg.period_ms - self.delay_ms)

    def _advance(self, action):
        cfg, d = self.cfg, self.data
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError('Expected two finite normalized target angles')
        self._integrate(np.clip(command, -1, 1) * self.limits)
        mj.mj_forward(self.model, d)
        self.elapsed += cfg.period_ms
        up = float(np.clip(d.xmat[self.base, 8], -1, 1))
        tilt = float(np.degrees(np.arccos(up)))
        progress = max(0.0, up - self.best_up)
        self.best_up = max(self.best_up, up)
        return up, tilt, progress

    def step(self, action):
        cfg, d = self.cfg, self.data
        up, tilt, progress = self._advance(action)
        on_base = tilt <= cfg.tilt_deg and self._base_contact()
        steady = on_base and np.linalg.norm(d.qvel[3:6]) <= cfg.max_spin
        self.held = self.held + cfg.period_ms if steady else 0
        success = self.held >= cfg.hold_ms
        # Reward lifting the base, with a distinct bonus for completing the hold.
        reward = 5 * progress + up * cfg.period_ms / 1000
        reward += float(steady) * cfg.period_ms / cfg.hold_ms + 10 * success
        info = {'pose': self.pose, 'tilt_deg': tilt, 'is_success': success,
                'best_tilt_deg': float(np.degrees(np.arccos(self.best_up)))}
        timeout = self.elapsed >= cfg.episode_ms and not success
        return self._observe(), float(reward), success, timeout, info
