"""W5.2a steering in the neighborhood of the original W5.0 gait."""
from math import degrees, exp, pi, radians, sin

from .omni import MotionTracker


TURN_RATE = 0.04
COMMANDS = {'straight': (0.05, 0.0), 'turn_left': (0.05, TURN_RATE), 'turn_right': (0.05, -TURN_RATE)}


def sample_turn(group, rng, deck):
    if group != 'train':
        return group, COMMANDS[group]
    if not deck:
        deck.extend(rng.permutation(['straight', 'turn_left', 'turn_right', 'turn_left', 'turn_right']))
    group = str(deck.pop())
    vx, wz = COMMANDS[group]
    return group, (vx, wz * float(rng.uniform(0.025, TURN_RATE)) / TURN_RATE if wz else 0.0)


def hip_bias(gait, elapsed, side, wz):
    if not wz or elapsed < gait.start_ms:
        return 0.0
    local = (elapsed - gait.start_ms) % gait.step_ms
    if local >= 300:
        return 0.0
    return radians(0.75) * side * max(-1., min(1., wz / TURN_RATE)) * sin(pi * local / 300)**2


class TurnTracker(MotionTracker):
    def __init__(self, q, command):
        super().__init__(q, command)
        self.half = 0.0
        self.block = []
        self.bonus = 0.0

    def rewarded_progress(self, mm, duration=1.0):
        return min(mm, 1000 * self.vx * duration) if self.wz else mm

    def finish_pair(self, duration, valid):
        delta = self.turn - self.start_turn
        self.mark_cycle()
        if not self.wz:
            return 0.0
        ratio = delta / (self.wz * duration)
        self.block.append(ratio if valid else None)
        # Odd in signed progress: reversing a pair reverses its entire score.
        progress = max(-1., min(1., ratio)) if valid else 0.0
        tracking = exp(-((abs(ratio) - 1.) / 0.65)**2)
        score = progress * (1.2 + 0.3 * tracking)
        # Ratio is positive in the commanded direction for both left and right turns.
        if valid and ratio > 1.5:
            score -= min(0.4, 0.4 * (ratio - 1.5))
        if len(self.block) == 3:
            if all(x is not None and x > 0 for x in self.block):
                mean = sum(self.block) / 3
                score += exp(-((mean - 1.) / 0.8)**2)
            self.block.clear()
        score *= min(1.0, abs(self.wz) / TURN_RATE)
        self.bonus += score
        return score

    def consistent(self):
        return self.half * self.wz > 0 and (self.turn - self.half) * self.wz > 0

    def heading_ok(self):
        if not self.wz:
            return abs(degrees(self.turn)) <= 30
        return self.consistent() and 12 <= abs(degrees(self.turn)) <= 35
