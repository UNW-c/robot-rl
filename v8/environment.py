from collections import deque
from dataclasses import dataclass
from json import loads
from math import cos, radians, sin
from pathlib import Path
from xml.etree import ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np

from .bird_gait import BirdGait
from .curriculum import PUSH_DIRECTIONS, RESET_GROUPS, STAGES


MODEL_DIR = Path(__file__).resolve().parents[1] / 'models/v8_bird_r2'
MODEL_XML = MODEL_DIR / 'v8_bird_r2.xml'
MOTOR_DATA = loads((MODEL_DIR / 'motor_data.json').read_text(encoding='utf-8'))
GAIT_REFERENCE = loads((Path(__file__).resolve().parent / 'gait_reference.json').read_text(encoding='utf-8'))

CLOCK_START_MS = 250.0
CLOCK_SWING_MS = 150.0
W2_MIN_CLEARANCE_M = 0.005
W2_PEAK_CLEARANCE_M = 0.009
W2_UNLOAD_FORCE_N = 1.0
W2_SETTLE_MS = 200
W2_RESET_ATTEMPTS = 10
W3_STEPS = 12

JOINTS = tuple(MOTOR_DATA['joints'])
TORQUE_LIMIT = np.asarray(MOTOR_DATA['continuous_Nm'], dtype=np.float64)
RATED_SPEED = np.asarray(MOTOR_DATA['rated_rad_s'], dtype=np.float64)
NO_LOAD_SPEED = np.asarray(MOTOR_DATA['no_load_rad_s'], dtype=np.float64)
SPEED_SPAN = NO_LOAD_SPEED - RATED_SPEED
GEAR_RATIO = np.asarray(MOTOR_DATA['ratio'], dtype=np.float64)
BM50_AXES = np.array([name.endswith(('_hip_pitch', '_knee_pitch')) for name in JOINTS])

STAND_PITCH_DEG = 24.5
STAND_HIP_DEG = 29.5
STAND_KNEE_DEG = -76.0
Q_REF = np.radians([0.0, STAND_HIP_DEG, STAND_KNEE_DEG,
                    0.0, STAND_HIP_DEG, STAND_KNEE_DEG])
TORSO_Z_REF_M = 0.1904
PITCH_REF = radians(STAND_PITCH_DEG)
UP_REF = np.array([-sin(PITCH_REF), 0.0, cos(PITCH_REF)])
GYRO_SCALE = 10.0
OBS_JOINT_SCALE = radians(30.0)
OBS_JOINT_VEL_SCALE = 5.0
EVAL_GROUPS = ('nominal', 'pitch', 'roll', 'joint')
SNAPSHOT = mj.mjtState.mjSTATE_INTEGRATION


def _quat_from_rpy(roll, pitch, yaw):
    cr, sr = cos(roll / 2), sin(roll / 2)
    cp, sp = cos(pitch / 2), sin(pitch / 2)
    cy, sy = cos(yaw / 2), sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


@dataclass(frozen=True)
class Settings:
    period_ms: int = 10
    episode_ms: int = 5000
    hold_ms: int = 2000
    tilt_deg: float = 5.0
    fall_tilt_deg: float = 20.0
    max_spin: float = 0.3
    max_lin_vel: float = 0.03
    height_min_m: float = 0.175
    height_max_m: float = 0.205
    fall_height_m: float = 0.120
    joint_tol_deg: float = 5.0
    foot_force_min_n: float = 3.0
    foot_force_window_ms: int = 20
    kp: tuple = (30.0, 26.0, 26.0, 30.0, 26.0, 26.0)
    kd: tuple = (0.9, 0.75, 0.75, 0.9, 0.75, 0.75)
    action_range_deg: tuple = (5.0, 10.0, 10.0, 5.0, 10.0, 10.0)
    reset_roll_deg: float = 0.5
    reset_pitch_deg: float = 1.0
    reset_joint_deg: float = 1.0
    gravity_compensation: bool = True
    joint_sigma_deg: float = 5.0
    upright_sigma_deg: float = 3.0
    height_sigma_m: float = 0.010
    # Swing P95 in walk.npz, measured relative to the standing reference.
    w2_tilt_band_deg: float = 6.80
    w2_spin_band_rad_s: float = 1.76
    w2_height_band_m: float = 0.00947
    w_pose: float = 1.5
    w_upright: float = 1.0
    w_height: float = 0.5
    w_contact: float = 0.4
    w_spin: float = 1.0
    w_linvel: float = 2.0
    w_joint_vel: float = 0.2
    w_torque: float = 0.2
    w_smooth: float = 0.02
    w_shift: float = 2.0
    w_unload: float = 1.0
    w_lift: float = 2.0
    w_leg_shorten: float = 1.5
    w_gait_shape: float = 1.0
    shift_sigma: float = 0.07
    success_bonus: float = 10.0
    fall_penalty: float = 5.0
    torque_mode: str = 'rated'
    w2_residual_scale: float | None = None
    w3_residual_scale: float = 0.05

    def torque_limits(self):
        limits = TORQUE_LIMIT.copy()
        if self.torque_mode == 'bm50-peak':
            output = (MOTOR_DATA['bm50_peak_before_external_gearing_Nm']
                      * GEAR_RATIO * np.asarray(MOTOR_DATA['efficiency']))
            limits[BM50_AXES] = output[BM50_AXES]
        elif self.torque_mode != 'rated':
            raise ValueError(f'Unknown torque mode: {self.torque_mode}')
        return limits

    @classmethod
    def from_saved(cls, saved):
        config = dict(saved)
        for key in ('kp', 'kd', 'action_range_deg'):
            if key in config:
                config[key] = tuple(config[key])
        return cls(**config)


def load_model():
    root = ET.parse(MODEL_XML).getroot()
    root.find('compiler').set('meshdir', str(MODEL_DIR / 'meshes'))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def lowest_foot_z(model, data):
    min_z = 1e9
    for side in ('L', 'R'):
        for suffix in ('flat', 'fwd1', 'fwd2', 'aft1', 'aft2'):
            gid = model.geom(f'{side}_foot_{suffix}').id
            if model.geom_type[gid] == mj.mjtGeom.mjGEOM_BOX:
                z_low = data.geom_xpos[gid, 2] - abs(data.geom_xmat[gid, 6:]) @ model.geom_size[gid]
            else:
                half_len = model.geom_size[gid, 1]
                radius = model.geom_size[gid, 0]
                z_low = data.geom_xpos[gid, 2] - abs(data.geom_xmat[gid, 8]) * half_len - radius
            min_z = min(min_z, z_low)
    return min_z


class V8StandEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, cfg=Settings(), capture=False, stage='S1'):
        super().__init__()
        if stage not in STAGES:
            raise ValueError(f'Unknown V8 stage: {stage}')
        self.cfg = cfg
        self.capture = capture
        self.stage = stage
        self.gait = None
        if stage == 'W3':
            self.gait = BirdGait()
            if cfg.episode_ms != self.gait.start_ms + W3_STEPS * self.gait.step_ms or cfg.period_ms != 10:
                raise ValueError('W3 requires a full 12-step episode at 100 Hz')
            if not 0 <= cfg.w3_residual_scale <= 1:
                raise ValueError('W3 residual scale must be in [0, 1]')
        if stage == 'W2' and cfg.w2_residual_scale is not None:
            if not 0 <= cfg.w2_residual_scale <= 1:
                raise ValueError('W2 residual scale must be in [0, 1]')
            self.gait = BirdGait()
        self.push = None
        self.target_left_ratio = 0.5
        self.swing_side = 1
        self.clock_phase = 0.0
        self.swing_unloaded = False
        self.lift_reached = False
        self.recontacted = False
        self.success_achieved = False
        self.model = load_model()
        self.data = mj.MjData(self.model)
        if not np.isclose(self.model.opt.timestep, 0.001):
            raise ValueError('V8_Bird_R2 requires 1 ms physics steps')
        if self.model.nu != 6 or self.model.nq != 13 or self.model.nv != 12:
            raise ValueError('V8_Bird_R2 must expose 6 actuators, 13 positions and 12 velocities')
        if tuple(self.model.joint(i).name for i in range(1, 7)) != JOINTS:
            raise ValueError('Unexpected V8 joint order')
        if tuple(self.model.actuator(i).name for i in range(6)) != tuple(f'motor_{name}' for name in JOINTS):
            raise ValueError('Unexpected V8 actuator order')
        if not np.allclose(self.model.actuator_ctrlrange[:, 1], TORQUE_LIMIT):
            raise ValueError('V8 continuous torque limits do not match motor_data.json')
        self.torque_limit = cfg.torque_limits()
        self.model.actuator_ctrlrange[:] = np.column_stack((-self.torque_limit, self.torque_limit))
        if not np.all(self.model.actuator_gear[:, 0] == 1):
            raise ValueError('V8 actuators must have unit gear')
        if cfg.period_ms % 10 or cfg.period_ms <= 0 or cfg.episode_ms % cfg.period_ms:
            raise ValueError('Period must divide 1 s and episode duration')
        self.substeps = cfg.period_ms
        self.kp = np.asarray(cfg.kp, dtype=np.float64)
        self.kd = np.asarray(cfg.kd, dtype=np.float64)
        self.action_range = np.radians(np.asarray(cfg.action_range_deg, dtype=np.float64))
        self.joint_sigma = radians(cfg.joint_sigma_deg)
        self.upright_sigma = radians(cfg.upright_sigma_deg)
        self.force_window = max(1, cfg.foot_force_window_ms // cfg.period_ms)
        self.torso = self.model.body('Torso').id
        self.floor = self.model.geom('floor').id
        self.foot_site_l = self.model.site('L_foot').id
        self.foot_site_r = self.model.site('R_foot').id
        self.hip_body_l = self.model.body('L_Thigh').id
        self.hip_body_r = self.model.body('R_Thigh').id
        self.knee_qpos = {
            1: self.data.joint('L_knee_pitch').qpos,
            -1: self.data.joint('R_knee_pitch').qpos,
        }
        self.swing_leg_length_ref = 0.0
        self.orientation = self.data.sensor('orientation').data
        self.gyro = self.data.sensor('gyro').data
        self.rotation = np.empty(9)
        self.weight = float(self.model.body_mass.sum() * 9.81)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(STAGES[stage].obs_dim,), dtype=np.float32)

    def _up_vector(self):
        mj.mju_quat2Mat(self.rotation, self.orientation)
        return self.rotation[6:9].copy()

    def _tilt_deg(self, up=None):
        up = self._up_vector() if up is None else up
        return float(np.degrees(np.arccos(np.clip(up @ UP_REF, -1.0, 1.0))))

    def _foot_forces(self):
        fz = {'L': 0.0, 'R': 0.0}
        buf = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            n1 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, contact.geom1) or ''
            n2 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, contact.geom2) or ''
            if 'floor' not in (n1, n2):
                continue
            other = n2 if n1 == 'floor' else n1
            for side in ('L', 'R'):
                if other.startswith(f'{side}_foot_'):
                    mj.mj_contactForce(self.model, self.data, i, buf)
                    fz[side] += buf[0] * abs(contact.frame[2])
        return fz['L'], fz['R']

    def _com_target_ratio(self):
        com_y = float(self.data.subtree_com[0, 1])
        y_l = float(self.data.site_xpos[self.foot_site_l, 1])
        y_r = float(self.data.site_xpos[self.foot_site_r, 1])
        span = y_l - y_r
        if abs(span) < 1e-6:
            return 0.5
        cop_y = float(np.clip(com_y, y_r, y_l)) if y_l > y_r else float(np.clip(com_y, y_l, y_r))
        return float(np.clip((cop_y - y_r) / span, 0.05, 0.95))

    def _pose_target_ratio(self):
        if self.stage == 'W1':
            return self._com_target_ratio()
        if self.stage in ('W2', 'W3'):
            if not self.recontacted:
                return 0.0 if self.swing_side > 0 else 1.0
            return self._com_target_ratio()
        return 0.5

    def _leg_vector(self, side):
        hip = self.data.xpos[self.hip_body_l if side > 0 else self.hip_body_r]
        foot = self.data.site_xpos[self.foot_site_l if side > 0 else self.foot_site_r]
        return hip - foot

    def _leg_length(self, side):
        return float(np.linalg.norm(self._leg_vector(side)))

    def _leg_features(self, side):
        v = self._leg_vector(side)
        length_mm = float(np.linalg.norm(v) * 1000.0)
        lat_deg = float(np.degrees(np.arctan2(v[1], v[2])))
        sag_deg = float(np.degrees(np.arctan2(v[0], v[2])))
        return length_mm, lat_deg, sag_deg

    def _reference_value(self, key, phase):
        side = 'L' if self.swing_side > 0 else 'R'
        values = GAIT_REFERENCE['sides'][side][key]
        return float(np.interp(phase, np.linspace(0.0, 1.0, len(values)), values))

    def _foot_clearance(self, side):
        min_z = 1e9
        for suffix in ('flat', 'fwd1', 'fwd2', 'aft1', 'aft2'):
            gid = self.model.geom(f'{side}_foot_{suffix}').id
            if self.model.geom_type[gid] == mj.mjtGeom.mjGEOM_BOX:
                z_low = self.data.geom_xpos[gid, 2] - abs(self.data.geom_xmat[gid, 6:]) @ self.model.geom_size[gid]
            else:
                half_len = self.model.geom_size[gid, 1]
                radius = self.model.geom_size[gid, 0]
                z_low = (self.data.geom_xpos[gid, 2]
                         - abs(self.data.geom_xmat[gid, 8]) * half_len - radius)
            min_z = min(min_z, z_low)
        return max(0.0, float(min_z))

    def _observe(self):
        up = self._up_vector()
        joints = self.data.qpos[7:13]
        velocities = self.data.qvel[6:12]
        features = [
            up,
            self.gyro / GYRO_SCALE,
            (joints - Q_REF) / OBS_JOINT_SCALE,
            velocities / OBS_JOINT_VEL_SCALE,
            (self.last_target - Q_REF) / OBS_JOINT_SCALE,
        ]
        if self.stage in ('W2', 'W3'):
            features.append(np.array([float(self.swing_side), float(self.clock_phase)]))
        if self.stage == 'W3':
            angle = 2 * np.pi * (self.elapsed - self.gait.start_ms) / self.gait.step_ms
            features.append(np.array([sin(angle), cos(angle)]))
        return np.concatenate(features).astype(np.float32)

    def _reset_pose(self, group, rng):
        spec = STAGES[self.stage]
        roll = pitch = spin = 0.0
        joint_delta = np.zeros(6)
        if group in ('center', 'nominal', 'swing_left', 'swing_right'):
            pass
        elif group in ('lean_left', 'lean_right'):
            angle = radians(spec.reset_roll_deg)
            roll = -angle if group == 'lean_left' else angle
        elif group in ('train', 'combined'):
            roll = radians(rng.uniform(-spec.reset_roll_deg, spec.reset_roll_deg))
            pitch = radians(rng.uniform(-spec.reset_pitch_deg, spec.reset_pitch_deg))
            joint_delta = np.radians(rng.uniform(-spec.reset_joint_deg, spec.reset_joint_deg, 6))
            spin = spec.reset_spin_rad_s
        elif group == 'pitch':
            sign = -1.0 if rng.random() < 0.5 else 1.0
            pitch = radians(sign * rng.uniform(0.5 * spec.reset_pitch_deg, spec.reset_pitch_deg))
        elif group == 'roll':
            sign = -1.0 if rng.random() < 0.5 else 1.0
            roll = radians(sign * rng.uniform(0.5 * spec.reset_roll_deg, spec.reset_roll_deg))
        elif group == 'joint':
            signs = np.where(rng.random(6) < 0.5, -1.0, 1.0)
            joint_delta = np.radians(signs * rng.uniform(0.5 * spec.reset_joint_deg,
                                                          spec.reset_joint_deg, 6))
        elif group not in ('nominal', *PUSH_DIRECTIONS):
            raise ValueError(f'Unknown reset group: {group}')
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[3:7] = _quat_from_rpy(roll, PITCH_REF + pitch, 0.0)
        self.data.qpos[7:13] = Q_REF + joint_delta
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mj.mj_forward(self.model, self.data)
        self.data.qpos[2] -= lowest_foot_z(self.model, self.data)
        self.data.qvel[:] = 0.0
        if spin:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            self.data.qvel[3:6] = axis * spin
        mj.mj_forward(self.model, self.data)

    def _reset_w2_stance(self):
        # Settle under the same servo and torque limits, outside the episode clock.
        self.last_target = Q_REF.copy()
        window_ms = self.cfg.foot_force_window_ms
        duration = max(W2_SETTLE_MS, window_ms)
        for _ in range(W2_RESET_ATTEMPTS):
            mj.mj_resetData(self.model, self.data)
            self._reset_pose('train', self.np_random)
            for tick in range(duration):
                self.data.ctrl[:] = self._servo_torque()
                mj.mj_step(self.model, self.data)
                if tick < duration - window_ms:
                    continue
                if (min(self._foot_forces()) < self.cfg.foot_force_min_n
                        or np.linalg.norm(self.data.qvel[3:6]) > self.cfg.max_spin
                        or np.linalg.norm(self.data.qvel[:2]) > self.cfg.max_lin_vel
                        or self._tilt_deg() > self.cfg.tilt_deg):
                    break
            else:
                mj.mj_forward(self.model, self.data)
                if min(self._foot_forces()) >= self.cfg.foot_force_min_n:
                    return
        raise RuntimeError('W2 reset failed to establish stable double support')

    def _reset_push(self, group, rng):
        self.push = None
        if self.stage != 'S3':
            return
        spec = STAGES[self.stage]
        if group in PUSH_DIRECTIONS:
            direction = PUSH_DIRECTIONS[group]
            self.push = {
                'group': group,
                'direction': direction,
                'force_n': spec.push_force_n,
                'start_ms': spec.push_start_ms,
                'duration_ms': spec.push_duration_ms,
            }
        elif group == 'train':
            angle = rng.uniform(0.0, 2.0 * np.pi)
            self.push = {
                'group': group,
                'direction': (float(np.cos(angle)), float(np.sin(angle))),
                'force_n': float(rng.uniform(spec.push_min_n, spec.push_force_n)),
                'start_ms': int(rng.integers(500, 1500)),
                'duration_ms': spec.push_duration_ms,
            }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self.group = str(opts.get('group', 'train'))
        if self.group not in RESET_GROUPS:
            raise ValueError(f'Unknown reset group: {self.group}')
        if self.stage in ('W2', 'W3'):
            self._reset_w2_stance()
            self.swing_side = -1 if self.group == 'swing_right' else 1
            if self.group == 'train' and self.np_random.random() >= 0.5:
                self.swing_side = -1
        else:
            self.swing_side = 1
            self._reset_pose(self.group, self.np_random)
        self._reset_push(self.group, self.np_random)
        self._start_sequence()
        self.swing_leg_length_ref = self._leg_length(self.swing_side)
        self.swing_unloaded = False
        self.lift_reached = False
        self.recontacted = False
        self.success_achieved = False
        self.clock_phase = 0.0
        self.target_left_ratio = self._pose_target_ratio()
        self.elapsed = 0
        self.held_ms = 0
        self.max_clearance = 0.0
        self.milestones = set()
        self.last_target = Q_REF.copy()
        self.last_action = np.zeros(6)
        self.tau_last = np.zeros(6)
        self.force_history = deque(maxlen=self.force_window)
        self.peak_torque = np.zeros(6)
        self.peak_spin = 0.0
        up = self._up_vector()
        info = {
            'group': self.group,
            'stage': self.stage,
            'swing_side': self.swing_side,
            'target_left_ratio': self.target_left_ratio,
            'initial_tilt_deg': self._tilt_deg(up),
            'initial_joint_error_max_deg': float(np.degrees(np.max(np.abs(self.data.qpos[7:13] - Q_REF)))),
        }
        return self._observe(), info

    def restore_start(self, info):
        self.group = info['group']
        self.push = info.get('push')
        self.swing_side = info.get('swing_side', 1)
        self.swing_unloaded = False
        self.lift_reached = False
        self.recontacted = False
        self.target_left_ratio = info.get('target_left_ratio', 0.5)
        mj.mj_setState(self.model, self.data, info['initial'], SNAPSHOT)
        self._start_sequence()
        self.data.xfrc_applied[:] = 0.0
        mj.mj_forward(self.model, self.data)
        self.swing_leg_length_ref = self._leg_length(self.swing_side)
        self.elapsed = 0
        self.held_ms = 0
        self.success_achieved = False
        self.clock_phase = 0.0
        self.max_clearance = 0.0
        self.milestones = set()
        self.last_target = Q_REF.copy()
        self.last_action = np.zeros(6)
        self.tau_last = np.zeros(6)
        self.force_history = deque(maxlen=self.force_window)
        self.peak_torque = np.zeros(6)
        self.peak_spin = 0.0
        return self._observe()

    def _start_sequence(self):
        self.first_side = self.swing_side
        self.completed_steps = 0
        self.start_xy = self.data.qpos[:2].copy()

    def _next_foot(self):
        self.swing_side *= -1
        self.swing_unloaded = self.lift_reached = self.recontacted = False
        self.clock_phase = 0.0
        self.milestones.clear()
        self.force_history.clear()
        self.swing_leg_length_ref = self._leg_length(self.swing_side)

    def _servo_torque(self):
        q = self.data.qpos[7:13]
        qd = self.data.qvel[6:12]
        torque = self.kp * (self.last_target - q) - self.kd * qd
        if self.cfg.gravity_compensation:
            torque += self.data.qfrc_bias[6:12]
        # Extrapolate the rated-to-no-load line at low speed, capped at the selected limit.
        envelope = TORQUE_LIMIT * np.maximum((NO_LOAD_SPEED - np.abs(qd)) / SPEED_SPAN, 0.0)
        limit = np.minimum(self.torque_limit, envelope)
        return np.clip(torque, -limit, limit)

    def _advance(self, target, action):
        previous_target = self.last_target.copy()
        smooth = float(np.mean(np.square((target - previous_target) / self.action_range)))
        self.last_target = target.copy()
        self.last_action = action.copy()
        pushing = (self.push is not None and self.push['start_ms'] <= self.elapsed
                   < self.push['start_ms'] + self.push['duration_ms'])
        if pushing:
            self.data.xfrc_applied[self.torso, :2] = np.asarray(self.push['direction']) * self.push['force_n']
        else:
            self.data.xfrc_applied[self.torso, :2] = 0.0
        for _ in range(self.substeps):
            torque = self._servo_torque()
            self.data.ctrl[:] = torque
            mj.mj_step(self.model, self.data)
            np.maximum(self.peak_torque, np.abs(self.data.actuator_force), out=self.peak_torque)
        self.data.xfrc_applied[self.torso, :2] = 0.0
        self.tau_last = torque.copy()
        self.elapsed += self.cfg.period_ms
        self.peak_spin = max(self.peak_spin, float(np.linalg.norm(self.data.qvel[3:6])))
        return smooth

    def step(self, action):
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (6,) or not np.isfinite(command).all():
            raise ValueError('Expected six finite normalized target angles')
        command = np.clip(command, -1.0, 1.0)
        alternating = self.stage == 'W3'
        walking = self.stage in ('W2', 'W3')
        if self.gait is not None:
            base = self.gait.action(self.elapsed, self.first_side, W3_STEPS if alternating else 1)
            scale = self.cfg.w3_residual_scale if alternating else self.cfg.w2_residual_scale
            command = np.clip(base + scale * command, -1.0, 1.0)
        target = np.clip(Q_REF + command * self.action_range, self.model.jnt_range[1:, 0],
                         self.model.jnt_range[1:, 1])
        start = self.data.qpos.copy() if self.capture else None
        initial = None
        if self.capture and self.elapsed == 0:
            initial = np.empty(mj.mj_stateSize(self.model, SNAPSHOT))
            mj.mj_getState(self.model, self.data, initial, SNAPSHOT)
        smooth = self._advance(target, command)
        up = self._up_vector()
        tilt = self._tilt_deg(up)
        if walking:
            swing_start = CLOCK_START_MS
            if alternating:
                step_index = max(0, (self.elapsed - 1 - self.gait.start_ms) // self.gait.step_ms)
                swing_start = self.gait.start_ms + step_index * self.gait.step_ms + self.gait.prepare_ms
            self.clock_phase = float(np.clip((self.elapsed - swing_start) / CLOCK_SWING_MS, 0.0, 1.0))
        lfz, rfz = self._foot_forces()
        self.force_history.append((lfz, rfz))
        avg_l = float(np.mean([item[0] for item in self.force_history]))
        avg_r = float(np.mean([item[1] for item in self.force_history]))
        both_support = avg_l >= self.cfg.foot_force_min_n and avg_r >= self.cfg.foot_force_min_n
        total_force = avg_l + avg_r
        left_ratio = avg_l / total_force if total_force > 1e-6 else 0.5
        swing_clearance = 0.0
        swing_force = 0.0
        support_force = 0.0
        if walking:
            swing_clearance = self._foot_clearance('L' if self.swing_side > 0 else 'R')
            swing_force = avg_l if self.swing_side > 0 else avg_r
            support_force = avg_r if self.swing_side > 0 else avg_l
            self.max_clearance = max(self.max_clearance, swing_clearance)
            if not self.recontacted and (not alternating or self.elapsed > swing_start):
                if not self.lift_reached:
                    # A settled, loaded foot must transfer its load to the other foot.
                    swing_idx = 0 if self.swing_side > 0 else 1
                    if (not self.swing_unloaded and len(self.force_history) == self.force_window
                            and all(forces[swing_idx] <= W2_UNLOAD_FORCE_N
                                    and forces[1 - swing_idx] >= self.cfg.foot_force_min_n
                                    for forces in self.force_history)):
                        self.swing_unloaded = True
                    if (self.swing_unloaded and swing_clearance >= W2_MIN_CLEARANCE_M
                            and support_force >= self.cfg.foot_force_min_n):
                        self.lift_reached = True
                elif swing_force >= self.cfg.foot_force_min_n:
                    self.recontacted = True
                    if alternating:
                        self.completed_steps += 1
        self.target_left_ratio = self._pose_target_ratio()
        shift_error = abs(left_ratio - self.target_left_ratio)
        unload_score = 0.0
        lift_score = 0.0
        leg_shorten_score = 0.0
        gait_shape_score = 0.0
        leg_shortening = 0.0
        if walking:
            leg_shortening = max(0.0, self.swing_leg_length_ref - self._leg_length(self.swing_side))
        if self.stage == 'W1':
            shift_score = float(np.exp(-np.square(shift_error / self.cfg.shift_sigma)))
        elif walking:
            if not self.recontacted and (not alternating or 0 < self.clock_phase < 1):
                shift_score = max(0.0, 1.0 - shift_error)
                support_adv = max(0.0, (support_force - swing_force) / total_force) if total_force > 1e-6 else 0.0
                unload_score = support_adv
                if 0.0 < self.clock_phase < 1.0:
                    target_clear = self._reference_value('clearance_mm', self.clock_phase) / 1000.0
                    gate = float(np.clip(target_clear / 0.003, 0.0, 1.0))
                    progress = float(np.clip(swing_clearance / W2_PEAK_CLEARANCE_M, 0.0, 1.0))
                    lift_score = gate * progress
                    length_mm, lat_deg, sag_deg = self._leg_features(self.swing_side)
                    knee_deg = float(np.degrees(self.knee_qpos[self.swing_side][0]))
                    errors = [
                        (length_mm - self._reference_value('leg_length_mm', self.clock_phase)) / 10.0,
                        (lat_deg - self._reference_value('leg_lat_deg', self.clock_phase)) / 3.0,
                        (sag_deg - self._reference_value('leg_sag_deg', self.clock_phase)) / 3.0,
                        (knee_deg - self._reference_value('knee_deg', self.clock_phase)) / 5.0,
                    ]
                    if support_force >= self.cfg.foot_force_min_n:
                        gait_shape_score = progress * float(np.exp(-np.mean(np.square(errors))))
                else:
                    lift_score = 0.0
                    gait_shape_score = 0.0
            elif not alternating:
                shift_score = float(np.exp(-np.square(shift_error / self.cfg.shift_sigma)))
                leg_shorten_score = 0.0
            else:
                shift_score = 0.0
        else:
            shift_score = 0.0
        support_contact = (support_force >= self.cfg.foot_force_min_n) if walking else both_support
        spin = float(np.linalg.norm(self.data.qvel[3:6]))
        linvel = float(np.linalg.norm(self.data.qvel[0:2]))
        torso_z = float(self.data.qpos[2])
        joint_error = np.degrees(self.data.qpos[7:13] - Q_REF)
        joint_error_max = float(np.max(np.abs(joint_error)))
        joint_score = float(np.mean(np.exp(-np.square(joint_error / self.cfg.joint_sigma_deg))))
        tilt_error = tilt
        height_error = abs(torso_z - TORSO_Z_REF_M)
        spin_error = spin
        # Use the dynamic bands only for scoring; safety and settling use raw state.
        if walking and support_contact and (alternating or self.elapsed <= CLOCK_START_MS + CLOCK_SWING_MS):
            tilt_error = max(0.0, tilt - self.cfg.w2_tilt_band_deg)
            height_error = max(0.0, height_error - self.cfg.w2_height_band_m)
            spin_error = max(0.0, spin - self.cfg.w2_spin_band_rad_s)
        upright_score = float(np.exp(-np.square(tilt_error / self.cfg.upright_sigma_deg)))
        height_score = float(np.exp(-np.square(height_error / self.cfg.height_sigma_m)))
        dt = self.cfg.period_ms / 1000.0
        ratio_ok = shift_error <= 0.02 if self.stage in ('W1', 'W2') else True
        stable = (both_support and tilt <= self.cfg.tilt_deg and spin <= self.cfg.max_spin
                  and linvel <= self.cfg.max_lin_vel
                  and self.cfg.height_min_m <= torso_z <= self.cfg.height_max_m
                  and joint_error_max <= self.cfg.joint_tol_deg and ratio_ok)
        self.held_ms = self.held_ms + self.cfg.period_ms if stable and not alternating else 0
        hold_ms = STAGES[self.stage].hold_ms
        fallen = (tilt > self.cfg.fall_tilt_deg or torso_z < self.cfg.fall_height_m
                  or not np.isfinite(self.data.qpos).all())
        newly_achieved = False
        if alternating:
            success = not fallen and self.elapsed >= self.cfg.episode_ms and self.completed_steps == W3_STEPS
        elif self.stage in ('W1', 'W2'):
            ready = self.held_ms >= hold_ms and (self.recontacted if self.stage == 'W2' else True)
            newly_achieved = not self.success_achieved and ready
            if newly_achieved:
                self.success_achieved = True
            success = self.success_achieved and not fallen
        else:
            success = self.held_ms >= hold_ms
        qd_score = float(np.mean(np.square(self.data.qvel[6:12] / 5.0)))
        torque_ratio = self.tau_last / self.torque_limit
        terms = {
            'pose': 0.0 if walking or self.stage == 'W1' else self.cfg.w_pose * dt * joint_score,
            'upright': self.cfg.w_upright * dt * upright_score,
            'height': self.cfg.w_height * dt * height_score,
            'contact': self.cfg.w_contact * dt * float(support_contact),
            'shift': self.cfg.w_shift * dt * shift_score,
            'unload': self.cfg.w_unload * dt * unload_score,
            'lift': self.cfg.w_lift * dt * lift_score,
            'gait_shape': self.cfg.w_gait_shape * dt * gait_shape_score,
            'leg_shorten': self.cfg.w_leg_shorten * dt * leg_shorten_score,
            'spin_penalty': -self.cfg.w_spin * dt * spin_error * spin_error,
            'linvel_penalty': 0.0 if alternating else -self.cfg.w_linvel * dt * linvel * linvel,
            'joint_vel_penalty': -self.cfg.w_joint_vel * dt * qd_score,
            'torque_penalty': (0.0 if walking
                               else -self.cfg.w_torque * dt * float(np.mean(np.square(torque_ratio)))),
            'smooth_penalty': -self.cfg.w_smooth * smooth,
        }
        milestone_bonus = 0.0
        if walking:
            if self.swing_unloaded and 'unload' not in self.milestones:
                self.milestones.add('unload')
                milestone_bonus += 0.5
            if self.lift_reached and 'lift' not in self.milestones:
                self.milestones.add('lift')
                milestone_bonus += 1.0
            if self.recontacted and 'recontact' not in self.milestones:
                self.milestones.add('recontact')
                milestone_bonus += 1.0
        reward = float(sum(terms.values())) + milestone_bonus
        if (newly_achieved if self.stage in ('W1', 'W2') else success):
            reward += self.cfg.success_bonus
        if fallen:
            reward -= self.cfg.fall_penalty
        if success:
            phase = 'Pass'
        elif fallen:
            phase = 'Fall'
        elif walking:
            if self.recontacted:
                phase = 'Transfer' if alternating else ('Hold' if stable else 'Settle')
            elif self.lift_reached:
                phase = 'Lift'
            elif self.swing_unloaded:
                phase = 'Unload'
            else:
                phase = 'Shift'
        elif stable:
            phase = 'Hold'
        else:
            phase = 'Balance'
        if success:
            outcome = 'PASS'
        elif fallen:
            outcome = 'Fall'
        elif self.elapsed >= self.cfg.episode_ms:
            if alternating:
                outcome = 'Missed step'
            elif self.stage == 'W2':
                if not self.swing_unloaded:
                    outcome = 'No unload'
                elif not self.lift_reached:
                    outcome = 'Lift short'
                elif not self.recontacted:
                    outcome = 'No recontact'
                elif not ratio_ok:
                    outcome = 'Load error'
                elif not stable:
                    outcome = 'Unstable'
                else:
                    outcome = 'Hold short'
            elif self.stage == 'W1' and not ratio_ok:
                outcome = 'Load error'
            else:
                outcome = 'Hold short' if both_support else 'Timeout'
        else:
            outcome = ''
        info = {
            'stage': self.stage,
            'group': self.group,
            'phase': phase,
            'is_success': success,
            'outcome': outcome,
            'tilt_deg': tilt,
            'torso_z_mm': torso_z * 1000.0,
            'joint_error_max_deg': joint_error_max,
            'spin_rad_s': spin,
            'linvel_m_s': linvel,
            'held_ms': self.held_ms,
            'lfz_n': lfz,
            'rfz_n': rfz,
            'left_load_ratio': left_ratio,
            'target_left_ratio': self.target_left_ratio,
            'shift_error': shift_error,
            'swing_side': self.swing_side if walking else 0,
            'clock_phase': self.clock_phase if walking else 0.0,
            'completed_steps': self.completed_steps,
            'dx_mm': float(self.data.qpos[0] - self.start_xy[0]) * 1000,
            'dy_mm': float(self.data.qpos[1] - self.start_xy[1]) * 1000,
            'swing_clearance_mm': swing_clearance * 1000.0,
            'max_clearance_mm': self.max_clearance * 1000.0,
            'leg_shortening_mm': leg_shortening * 1000.0,
            'swing_force_n': swing_force,
            'support_force_n': support_force,
            'swing_unloaded': self.swing_unloaded if walking else False,
            'lift_reached': self.lift_reached if walking else False,
            'recontacted': self.recontacted if walking else False,
            'milestone_bonus': milestone_bonus,
            'reward_total': reward,
            'peak_torque_ratio': float(np.max(self.peak_torque / self.torque_limit)),
            'peak_spin_rad_s': self.peak_spin,
            'peak_torque': self.peak_torque.copy(),
            'peak_joint_speed': float(self.peak_spin),
            **{f'rew_{key}': value for key, value in terms.items()},
        }
        if self.capture:
            info['frame'] = (start, self.data.qpos.copy(), target.copy(), self.tau_last.copy(),
                             self.elapsed, reward)
            if initial is not None:
                info['initial'] = initial
                info['push'] = self.push
        if self.stage in ('W1', 'W2'):
            terminated = fallen
            truncated = (self.elapsed >= self.cfg.episode_ms) and not fallen
        else:
            terminated = success or fallen
            truncated = (self.elapsed >= self.cfg.episode_ms) and not terminated
        if (alternating and self.gait.start_ms < self.elapsed < self.cfg.episode_ms
                and (self.elapsed - self.gait.start_ms) % self.gait.step_ms == 0):
            self._next_foot()
        return self._observe(), float(reward), terminated, truncated, info
