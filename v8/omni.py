"""Command sampling and simulation-only tracking for W5.1."""
from math import atan2, cos, degrees, exp, pi, sin

import numpy as np


COMMANDS = {'forward': (0.05, 0.0), 'backward': (-0.04, 0.0),
            'turn_left': (0.025, 0.20), 'turn_right': (0.025, -0.20)}
LEGACY_COMMANDS = {**COMMANDS, 'turn_left': (0.0, 0.35), 'turn_right': (0.0, -0.35)}
SLOW_COMMANDS = {'forward': (0.03, 0.0), 'backward': (-0.025, 0.0),
                 'turn_left': (0.015, 0.10), 'turn_right': (0.015, -0.10)}
VX_MAX = 0.08
WZ_MAX = 0.25
LEGACY_WZ_MAX = 0.45
OMNI_ARCH = [128, 128]
LINEAR_SIGMA = 0.035  # m/s


def sample_command(group, rng, deck, legacy=False, slow=False):
    if group != 'train':
        if slow:
            return group, SLOW_COMMANDS[group]
        return group, (LEGACY_COMMANDS if legacy else COMMANDS)[group]
    if not deck:
        deck.extend(rng.permutation(tuple(COMMANDS)))
    group = str(deck.pop())
    if slow:
        if group == 'forward':
            return group, (float(rng.uniform(0.02, 0.045)), 0.0)
        if group == 'backward':
            return group, (float(rng.uniform(-0.035, -0.015)), 0.0)
        sign = 1 if group == 'turn_left' else -1
        return group, (float(rng.uniform(0.005, 0.025)), sign * float(rng.uniform(0.06, 0.14)))
    if group == 'forward':
        return group, (float(rng.uniform(0.035, 0.075)), 0.0)
    if group == 'backward':
        return group, (-float(rng.uniform(0.025, 0.055)), 0.0)
    sign = 1 if group == 'turn_left' else -1
    return group, (float(rng.uniform(0.015, 0.035)), sign * float(rng.uniform(0.14, 0.24)))


class MotionTracker:
    """Project each horizontal increment onto the rotating forward axis, not initial heading."""

    @staticmethod
    def heading(q):
        w, x, y, z = q[3:7]
        return atan2(2 * (x*y + w*z), 1 - 2 * (y*y + z*z))

    def __init__(self, q, command):
        self.vx, self.wz = command
        self.x, self.y = q[:2]
        self.yaw = self.heading(q)
        self.distance = self.turn = self.v = self.omega = 0.0
        self.mark_cycle()

    def advance(self, q, dt):
        heading = self.heading(q)
        delta = (heading - self.yaw + pi) % (2 * pi) - pi
        mid = self.yaw + 0.5 * delta
        ds = (q[0] - self.x) * cos(mid) + (q[1] - self.y) * sin(mid)
        self.distance += ds
        self.turn += delta
        self.v, self.omega = ds / dt, delta / dt
        self.x, self.y = q[:2]
        self.yaw = heading

    def mark_cycle(self):
        self.start_s, self.start_turn = self.distance, self.turn

    def tracking(self, v, omega, sigma_v, sigma_w):
        linear = exp(-((v - self.vx) / sigma_v)**2)
        angular = exp(-((omega - self.wz) / sigma_w)**2)
        return (linear + 2 * angular if self.wz else 2 * linear + angular) / 3

    def progress(self, v, omega):
        ratio = omega / self.wz if self.wz else v / self.vx
        return float(np.clip(ratio, -1, 1))

    def dense_reward(self, dt):
        # A signed term provides a gradient even when moving opposite the command.
        if not self.wz:
            linear = exp(-((self.v - self.vx) / LINEAR_SIGMA)**2)
            angular = exp(-(self.omega / 0.55)**2)
            return dt * (10 * linear + 9 * self.progress(self.v, self.omega) + 2 * angular)
        if not self.vx:  # Archived in-place turning experts.
            return dt * (6 * self.tracking(self.v, self.omega, 0.07, 0.55) + 3 * self.progress(self.v, self.omega))
        return dt * (12 * self.tracking(self.v, self.omega, 0.06, 0.18)
                     + 7 * self.progress(self.v, self.omega) + 2 * np.clip(self.v / self.vx, -1, 1))

    def cycle_reward(self, duration):
        v = (self.distance - self.start_s) / duration
        omega = (self.turn - self.start_turn) / duration
        progress = self.progress(v, omega)
        if not self.wz:
            # v/vx equals signed net travel divided by requested travel over the pair.
            return 12 * progress + 6 * self.tracking(v, omega, LINEAR_SIGMA, 0.22), progress > 0
        if not self.vx:
            return 4 * progress + 3 * self.tracking(v, omega, 0.035, 0.22), progress > 0
        return (9 * progress + 3 * np.clip(v / self.vx, -1, 1) + 6 * self.tracking(v, omega, 0.06, 0.18),
                progress > 0 and v >= 0)

    def reached(self, group):
        if group == 'forward':
            return self.distance >= 0.35 and abs(degrees(self.turn)) <= 30
        if group == 'backward':
            return self.distance <= -0.20 and abs(degrees(self.turn)) <= 30
        return self.distance >= 0 and (self.turn >= pi / 2 if group == 'turn_left' else self.turn <= -pi / 2)


class BalanceTracker(MotionTracker):
    """Keep dense and two-step command credit below the survival reward."""

    def dense_reward(self, dt):
        return dt * (2.0 * self.tracking(self.v, self.omega, 0.045, 0.25)
                     + 1.5 * self.progress(self.v, self.omega))

    def cycle_reward(self, duration):
        v = (self.distance - self.start_s) / duration
        omega = (self.turn - self.start_turn) / duration
        progress = self.progress(v, omega)
        return 1.5 * progress + self.tracking(v, omega, 0.022, 0.10), progress > 0

    def reached(self, group):
        yaw = degrees(self.turn)
        if group == 'forward':
            return self.distance >= 0.15 and abs(yaw) <= 30
        if group == 'backward':
            return self.distance <= -0.08 and abs(yaw) <= 30
        return self.distance >= -0.05 and (yaw >= 25 if group == 'turn_left' else yaw <= -25)
