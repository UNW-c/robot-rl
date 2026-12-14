"""State-based rewards and reverse curriculum for the BM50 position policy."""
from dataclasses import dataclass

import gymnasium as gym
import mujoco as mj
import numpy as np

from .environment import GYRO_SCALE_RAD_S, POSES, RightingEnv, Settings


COURSES = ('Joint return', 'Balance', 'Dynamic landing', 'Side recovery', 'Mixed pushes')
THRESHOLDS = (0.95, 0.95, 0.90, 0.90, 0.90)
REQUIRED_STREAK = 3
SNAPSHOT = mj.mjtState.mjSTATE_INTEGRATION
DEFAULTS = Settings(curriculum=True, period_ms=100, tilt_deg=5, max_spin=0.3, hold_ms=2000)


@dataclass
class Progress:
    level: int = 1
    streak: int = 0
    checks: int = 0
    complete: bool = False

    def score(self, rates):
        # A high score on the two simple directions cannot hide a failed direction.
        return min(rates) if self.level >= 4 else float(np.mean(rates))

    def record(self, rates):
        score = self.score(rates)
        self.checks += 1
        self.streak = self.streak + 1 if score >= THRESHOLDS[self.level - 1] else 0
        if self.streak >= REQUIRED_STREAK:
            if self.level == len(COURSES):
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

    def _observe(self):
        return np.concatenate((super()._observe(), np.concatenate(self.velocities) / GYRO_SCALE_RAD_S,
                               self.data.ctrl / self.limits, self.data.act / self.limits), dtype=np.float32)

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
        sign = -1 if '-' in self.pose else 1
        for _ in range(12):
            self._push_to_side(jitter)
            target = self.np_random.uniform(12, 50)
            for t in range(0, 1400, 20):
                if self.pose.startswith('x'):
                    command = (sign, 0)
                else:
                    command = (int(200 <= t < 1200), sign * int(t < 1000))
                self.data.ctrl[:] = self.limits * command
                mj.mj_step(self.model, self.data, nstep=20)
                mj.mj_forward(self.model, self.data)
                if self.data.xmat[self.base, 8] >= np.cos(np.deg2rad(target)):
                    return
        raise RuntimeError(f'No dynamic landing for {self.pose}')

    def _initial_state(self, opts, jitter):
        self.course = self.level
        if self.rank is not None and self.level > 1 and self.np_random.random() < 0.2:
            self.course = int(self.np_random.integers(1, self.level))
        if self.course == 4 and self.rank is not None:
            self.pose = POSES[(self.rank + self.episode_count) % len(POSES)]
        self.episode_count += 1
        self.milestones = set()
        self.still_ms = 0
        if self.course <= 2:
            self._near_upright()
        elif self.course == 3:
            self._landing(jitter)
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
        self.milestones = set()
        self.elapsed = self.held = self.still_ms = 0
        mj.mj_setState(self.model, self.data, info['initial'], SNAPSHOT)
        mj.mj_forward(self.model, self.data)
        self.best_up = float(np.clip(self.data.xmat[self.base, 8], -1, 1))
        return self._observe()

    def step(self, action):
        cfg, d = self.cfg, self.data
        previous = d.ctrl / self.limits
        old_up = float(d.xmat[self.base, 8])
        old_error = np.mean(np.abs(d.qpos[7:] / self.limits))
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
        prepared = (45 <= tilt <= 70 and abs(x) > 0.7 and abs(y) < 0.25
                    and a0 > 0.75 and -np.sign(x) * a1 > 0.75)
        reward += self._once('prepare', prepared, 1)
        reward += self._once('land', grounded and tilt <= 15, 2)
        reward += self._once('balance', self.still_ms >= 500, 3)
        reward += near * (2 * (old_error - error) - dt * (min(spin, 3)**2 * 0.3 + jump + error))
        reward += self._once('home', self.held >= 500, 2)
        reward += 10 * success
        phase = 'Return' if balanced else 'Settle' if tilt <= 15 else 'Lift' if tilt <= 70 else 'Support'
        info = dict(pose=self.pose, course=self.course, phase=phase, tilt_deg=tilt, is_success=success,
                    held_ms=self.held, best_tilt_deg=float(np.rad2deg(np.arccos(self.best_up))))
        if self.capture:
            if self.elapsed == cfg.period_ms:
                info['initial'] = initial
            info['frame'] = (start, d.qpos.copy(), self.elapsed, np.rad2deg(d.ctrl), float(reward))
        return self._observe(), float(reward), success, self.elapsed >= cfg.episode_ms and not success, info


def policy_env(cfg):
    return CourseEnv(cfg) if cfg.curriculum else RightingEnv(cfg)
