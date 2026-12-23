"""State-based rewards and reverse curriculum for the BM50 position policy."""
from dataclasses import dataclass

import gymnasium as gym
import mujoco as mj
import numpy as np

from .environment import GYRO_SCALE_RAD_S, POSES, RightingEnv, Settings
from .generalization import PushDomain, SECTORS
from .lift import (BRIDGE_MS, DISTANCE_COST_PER_S, HANDOFF_BONUS, HANDOFF_MS,
                   PROGRESS_WEIGHT, in_handoff, lift_progress, off_axis_cost, rising_rate)


COURSES = ('Joint return', 'Balance', 'Dynamic landing', 'Side recovery', 'Mixed pushes')
THRESHOLDS = (0.95, 0.95, 0.90, 0.90, 0.90)
REQUIRED_STREAK = 3
MIX_COUNTS = (2, 5, 8, 5)
MIX_LEVELS = tuple(range(1, len(MIX_COUNTS) + 1))
Y_FOCUSED_POSES = (*POSES, 'x90', 'x-90')
C3_POSES = tuple(pose for pose in POSES if pose != 'x90')
SNAPSHOT = mj.mjtState.mjSTATE_INTEGRATION
HOME_STABLE_MS = 500
HOME_PROGRESS_WEIGHT = 2.0
HOME_ERROR_COST_PER_S = 6.0
DEFAULTS = Settings(curriculum=True, period_ms=100, tilt_deg=5, max_spin=0.3, hold_ms=2000)


def reset_target(pose, ms):
    """Physical reset trajectory, used only before policy handoff."""
    sign = -1 if '-' in pose else 1
    if pose.startswith('x'):
        return (sign, 0)
    return (int(200 <= ms < 1200), sign * int(ms < 1000))


@dataclass
class Progress:
    level: int = 1
    streak: int = 0
    checks: int = 0
    complete: bool = False
    mixed: bool = False
    c4_only: bool = False
    c5_start: int | None = None

    @property
    def levels(self):
        if self.c5_start is not None:
            return (4, 5)
        return MIX_LEVELS if self.mixed else (self.level,)

    def record_mix(self, scores):
        passed = all(scores[level] >= THRESHOLDS[level-1] for level in self.levels)
        self.checks += 1
        self.streak = self.streak + 1 if passed else 0
        self.complete = self.streak >= REQUIRED_STREAK

    def score(self, rates):
        # A high score on the two simple directions cannot hide a failed direction.
        return min(rates) if self.level >= 4 else float(np.mean(rates))

    def record(self, rates):
        score = self.score(rates)
        self.checks += 1
        self.streak = self.streak + 1 if score >= THRESHOLDS[self.level - 1] else 0
        if self.streak >= REQUIRED_STREAK:
            if self.c4_only or self.level == len(COURSES):
                self.complete = True
            else:
                self.level += 1
                self.streak = 0
        return score


class CourseEnv(RightingEnv):
    def __init__(self, cfg=DEFAULTS, level=5, rank=None, capture=False):
        super().__init__(cfg)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32)
        self.level, self.rank, self.capture = level, rank, capture
        self.velocities = [self.data.sensor(name).data for name in ('A0_jointvel', 'A1_jointvel')]
        self.tip_body = self.model.body('link2').id
        self.episode_count = 0
        self.mixed = False
        self.c4_only = False
        self.domain = PushDomain(self.model) if cfg.c5 else None
        self.strength = 1.
        self.deck = []
        self.side_count = 0
        self.lift_counts = dict.fromkeys(POSES, 0)

    def _mixed_start(self):
        # Shuffle quotas per worker so the course ratio is independent of episode length.
        if not self.deck:
            self.deck = self.np_random.permutation(np.repeat(MIX_LEVELS, MIX_COUNTS)).tolist()
        self.course = self.deck.pop()
        if self.course in (2, 3):
            self.pose = str(self.np_random.choice(Y_FOCUSED_POSES))
        elif self.course == 4:
            self.pose = POSES[(self.rank + self.side_count) % len(POSES)]
            self.side_count += 1

    def _observe(self):
        obs = np.concatenate((super()._observe(), np.concatenate(self.velocities) / GYRO_SCALE_RAD_S,
                              self.data.ctrl / self.limits, self.data.act / self.limits), dtype=np.float32)
        return self.domain.observe(obs) if self.domain else obs

    def _near_upright(self):
        d, rng = self.data, self.np_random
        mj.mj_resetDataKeyframe(self.model, d, self.model.key('x0').id)
        d.qpos[7:] = rng.uniform(-0.8, 0.8, 2) * self.limits
        d.act[:] = d.ctrl[:] = d.qpos[7:]
        if self.course == 2:
            axis = np.array([1., 0., 0.] if self.pose.startswith('x') else [0., 1., 0.])
            angle = np.deg2rad(rng.uniform(0, 20)) * (-1 if '-' in self.pose else 1)
            mj.mju_axisAngle2Quat(d.qpos[3:7], axis, angle)
            d.qvel[3:6] = rng.uniform(-0.3, 0.3, 3)
        # Place the lowest collision primitive at the plane for this particular pose.
        d.qpos[2] = -0.01
        mj.mj_forward(self.model, d)
        d.qpos[2] -= min(c.dist for c in d.contact if self.ground in c.geom)
        mj.mj_forward(self.model, d)

    def _landing(self, jitter):
        # Generate a physical reset snapshot. No reference commands after policy handoff.
        for _ in range(12):
            self._push_to_side(jitter)
            target = self.np_random.uniform(12, 50)
            for t in range(0, 1400, 20):
                self.data.ctrl[:] = self.limits * reset_target(self.pose, t)
                mj.mj_step(self.model, self.data, nstep=20)
                mj.mj_forward(self.model, self.data)
                if self.data.xmat[self.base, 8] >= np.cos(np.deg2rad(target)):
                    return
        raise RuntimeError(f'No dynamic landing for {self.pose}')

    def _at_handoff(self, tilt):
        d = self.data
        rate = rising_rate(d.xmat[self.base, 6:9], d.qvel[3:6])
        return in_handoff(tilt, np.degrees(d.qpos[7:]), rate)

    def _lift_start(self, jitter):
        # Cycle separately per side so the reset difficulty never aliases the side rotation.
        index = self.lift_counts[self.pose] % 4
        self.lift_counts[self.pose] += 1
        if index >= 2:
            return self._push_to_side(jitter)
        return self._lift_reset(jitter, bridge=index == 1)

    def _lift_reset(self, jitter, *, bridge):
        duration = (BRIDGE_MS if bridge else HANDOFF_MS)[self.pose]
        for _ in range(8):
            self._push_to_side(jitter)
            for ms in range(0, duration, 100):
                self.data.ctrl[:] = self.limits * reset_target(self.pose, ms)
                mj.mj_step(self.model, self.data, nstep=100)
            mj.mj_forward(self.model, self.data)
            tilt = float(np.degrees(np.arccos(np.clip(self.data.xmat[self.base, 8], -1., 1.))))
            if bridge or self._at_handoff(tilt):
                self.lift_start = 'bridge' if bridge else 'handoff'
                return {'pose': self.pose, 'tilt_deg': tilt}
        return self._push_to_side(jitter)

    def _initial_state(self, opts, jitter):
        self.course = self.level
        if self.domain and self.level == 5 and 'pose' in opts and 'sector' not in opts:
            # Existing axis-specific replay and evaluation requests retain C4 physics.
            self.course = 4
        if self.domain and self.course == 5:
            index = (self.rank or 0) + self.episode_count
            self.pose = opts.get('sector', SECTORS[index % len(SECTORS)])
        elif self.rank is not None:
            if self.c4_only:
                self.course = 4
                self.pose = POSES[(self.rank + self.episode_count) % len(POSES)]
            elif self.mixed:
                self._mixed_start()
            else:
                if self.level > 1 and self.np_random.random() < 0.2:
                    self.course = int(self.np_random.integers(1, self.level))
                if self.course == 3 and self.pose == 'x90':
                    self.pose = str(self.np_random.choice(C3_POSES))
                if self.course == 4:
                    self.pose = POSES[(self.rank + self.episode_count) % len(POSES)]
        self.episode_count += 1
        self.milestones = set()
        self.still_ms = 0
        self.lift_start = 'full' if self.course >= 4 else '-'
        if self.domain:
            if self.course == 5:
                return self.domain.reset(self, self.pose, self.strength, jitter)
            self.domain.configure(self)
        if self.course <= 2:
            self._near_upright()
        elif self.course == 3:
            self._landing(jitter)
        elif self.course == 4 and self.cfg.c4_guide and self.rank is not None and not (self.c4_only or self.domain):
            return self._lift_start(jitter)
        else:
            return self._push_to_side(jitter)
        up = np.clip(self.data.xmat[self.base, 8], -1, 1)
        return {'pose': self.pose, 'tilt_deg': float(np.rad2deg(np.arccos(up)))}

    def _once(self, key, condition, points):
        if condition and key not in self.milestones:
            self.milestones.add(key)
            return points
        return 0.0

    def restore_start(self, info):
        """Initialize a viewer-only comparison from the worker's handoff state."""
        self.pose, self.course = info['pose'], info['course']
        self.lift_start = info['lift_start']
        if self.domain:
            self.domain.configure(self, info.get('conditions'))
        self.milestones = set()
        self.elapsed = self.held = self.still_ms = 0
        mj.mj_setState(self.model, self.data, info['initial'], SNAPSHOT)
        mj.mj_forward(self.model, self.data)
        self.best_up = float(np.clip(self.data.xmat[self.base, 8], -1, 1))
        return self._observe()

    def _outcome(self, success, balanced, home, tilt):
        if success:
            return 'PASS'
        if self.elapsed < self.cfg.episode_ms:
            return ''
        if 'land' not in self.milestones:
            return 'No landing' if 'handoff' in self.milestones else 'No lift'
        if tilt > 15:
            return 'Fell back'
        if not balanced:
            return 'Unstable'
        return 'Hold short' if home else 'Not home'

    def step(self, action):
        cfg, d = self.cfg, self.data
        previous = d.ctrl / self.limits
        old_up = float(d.xmat[self.base, 8])
        guided = cfg.c4_guide and (self.course == 4 or (self.domain is not None and self.course == 5))
        if guided:
            old_axis = d.xmat[self.base, 6:9].copy()
            old_joints = d.qpos[7:] / self.limits
            old_progress = lift_progress(old_axis, old_joints)
        old_error = np.mean(np.abs(d.qpos[7:] / self.limits))
        old_home_error = np.max(np.abs(d.qpos[7:] / self.limits))
        start = d.qpos.copy() if self.capture else None
        if self.capture and self.elapsed == 0:
            initial = np.empty(mj.mj_stateSize(self.model, SNAPSHOT))
            mj.mj_getState(self.model, d, initial, SNAPSHOT)
        up, tilt, _ = self._advance(action)
        spin = np.linalg.norm(d.qvel[3:6])
        grounded = self._base_contact()
        balanced = grounded and tilt <= cfg.tilt_deg and spin <= cfg.max_spin
        home = np.max(np.abs(d.qpos[7:])) <= np.deg2rad(cfg.home_deg)
        self.still_ms = self.still_ms + cfg.period_ms if balanced else 0
        self.held = self.held + cfg.period_ms if balanced and home else 0
        success = self.held >= cfg.hold_ms

        # Large swings and temporary loss of contact are useful during the lift.
        dt = cfg.period_ms / 1000
        near = max(0., 1 - tilt / 25)
        error = np.mean(np.abs(d.qpos[7:] / self.limits))
        jump = np.mean(np.square(d.ctrl / self.limits - previous))
        reward = 4 * (up - old_up) - dt * 0.1
        supported = tilt > 45 and any(self.ground in c.geom and self.tip_body in self.model.geom_bodyid[c.geom]
                                      for c in d.contact)
        reward += self._once('support', supported, 0.5)
        x, y = d.xmat[self.base, 6:8]
        a0, a1 = d.qpos[7:] / self.limits
        if self.course >= 4 and self._at_handoff(tilt):
            self.milestones.add('handoff')
        if guided:
            progress = lift_progress(d.xmat[self.base, 6:9], (a0, a1))
            reward += PROGRESS_WEIGHT * (progress - old_progress)
            reward -= dt * DISTANCE_COST_PER_S * (1 - progress)
            reward -= dt * off_axis_cost(old_axis, old_joints, d.ctrl / self.limits)
            # Do not reward a reset already inside the region. A fast direct
            # landing can cross the entire region between two control samples.
            if self.lift_start != 'handoff':
                reward += self._once('prepare', 'handoff' in self.milestones or (grounded and tilt <= 15),
                                     HANDOFF_BONUS)
        else:
            prepared = (45 <= tilt <= 70 and abs(x) > 0.7 and abs(y) < 0.25
                        and a0 > 0.75 and -np.sign(x) * a1 > 0.75)
            reward += self._once('prepare', prepared, 1)
        reward += self._once('land', grounded and tilt <= 15, 2)
        reward += self._once('balance', self.still_ms >= 500, 3)
        reward += near * (2 * (old_error - error) - dt * (min(spin, 3)**2 * 0.3 + jump + error))
        if balanced and self.still_ms >= HOME_STABLE_MS:
            home_error = np.max(np.abs(d.qpos[7:] / self.limits))
            reward += HOME_PROGRESS_WEIGHT * (old_home_error - home_error)
            reward -= dt * HOME_ERROR_COST_PER_S * home_error
        reward += self._once('home', self.held >= 500, 2)
        reward += 10 * success
        phase = 'Return' if balanced else 'Settle' if tilt <= 15 else 'Lift' if tilt <= 70 else 'Support'
        info = dict(pose=self.pose, course=self.course, phase=phase, tilt_deg=tilt, is_success=success,
                    lift_start=self.lift_start, handoff='handoff' in self.milestones,
                    outcome=self._outcome(success, balanced, home, tilt),
                    held_ms=self.held, best_tilt_deg=float(np.rad2deg(np.arccos(self.best_up))))
        if self.c4_only or self.domain:
            info.update(worker=self.rank, episode_id=self.episode_count, spin_rad_s=float(spin),
                        a0_deg=float(np.degrees(d.qpos[7])), a1_deg=float(np.degrees(d.qpos[8])))
        if self.domain and self.course == 5:
            info.update(self.domain.params)
        if self.capture:
            if self.elapsed == cfg.period_ms:
                info['initial'] = initial
                if self.domain:
                    info['conditions'] = self.domain.params.copy()
            info['frame'] = (start, d.qpos.copy(), self.elapsed, np.rad2deg(d.ctrl), float(reward))
        return self._observe(), float(reward), success, self.elapsed >= cfg.episode_ms and not success, info


def policy_env(cfg):
    return CourseEnv(cfg) if cfg.curriculum else RightingEnv(cfg)
