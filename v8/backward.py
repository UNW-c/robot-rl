"""W5.3a mirrored six-axis prior, signed propulsion and independent backward gate."""
import json
from collections import deque
from functools import lru_cache
from math import exp, radians
from pathlib import Path

import numpy as np

from .micro_turn import TurnTracker


FORWARD_VX = 0.05
BACK_VX = -0.025
COMMANDS = {'straight': (FORWARD_VX, 0.), 'backward': (BACK_VX, 0.)}
START_TICKS, STEP_TICKS = 20, 40
TABLE_SHAPE = (START_TICKS + STEP_TICKS, 6)


@lru_cache(maxsize=1)
def prior_degrees():
    table = np.asarray(json.loads(Path(__file__).with_name('back_prior_deg.json').read_text(encoding='utf-8')))
    if table.shape != TABLE_SHAPE or not np.isfinite(table).all():
        raise ValueError('Invalid M template')
    table.setflags(write=False)
    return table


def sample_back(group, rng, deck):
    if group == 'train':
        if not deck:
            deck.extend(rng.permutation(['straight'] + ['backward'] * 4))
        group = str(deck.pop())
    return group, COMMANDS[group]


def apply_prior(command, vx, tick, ranges_deg, table):
    # Add in canonical swing/support order before the existing clip and physical leg swap.
    if vx >= FORWARD_VX:
        return command
    index = tick if tick < START_TICKS else START_TICKS + (tick - START_TICKS) % STEP_TICKS
    gain = 1.0 if vx <= BACK_VX else np.interp(vx, [BACK_VX, 0., FORWARD_VX], [1., 0.7333, 0.])
    return command + gain * table[index] / ranges_deg


class BackTracker(TurnTracker):
    def __init__(self, q, command):
        super().__init__(q, command)
        self.first_mm = 0.0
        self.scale = -2.0 if self.vx < 0 else 1.0
        self.history = deque([0.0], maxlen=2 * STEP_TICKS + 1)

    def advance(self, q, dt):
        super().advance(q, dt)
        self.history.append(self.distance)

    def aligned_speed(self, dt):
        if self.vx >= 0:
            return 1000 * self.v
        # Average over like phases before clipping so fore/aft body sway is not amplified.
        return self.scale * 1000 * (self.distance - self.history[0]) / ((len(self.history) - 1) * dt)

    def finish_pair(self, duration, valid):
        speed = (self.distance - self.start_s) / duration
        yaw = self.turn - self.start_turn
        self.mark_cycle()
        if not valid or self.vx >= 0:
            return 0.0
        tracking = 0.3 * exp(-((speed - self.vx) / 0.01)**2)
        drift = 0.1 * min(1., (yaw / radians(5))**2)
        self.bonus += tracking - drift
        return tracking - drift

    @property
    def second_mm(self):
        return 1000 * self.distance - self.first_mm

    def consistent(self):
        if self.vx < 0:
            return self.first_mm <= -70 and self.second_mm <= -70
        return self.first_mm > 0 and self.second_mm > 0

    def distance_heading_ok(self):
        mm = 1000 * self.distance
        if self.vx >= 0:
            return mm >= 400 and abs(self.turn) <= radians(30)
        return -350 <= mm <= -180 and self.consistent() and abs(self.turn) <= radians(25)
