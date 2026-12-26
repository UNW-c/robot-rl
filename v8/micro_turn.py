"""W5.2 steering with a shared, capped W5.0 gait prior."""
from math import degrees, exp, pi, radians, sin, tanh

from .omni import MotionTracker


TURN_RATE = 0.04
COMMANDS = {'straight': (0.05, 0.0), 'turn_left': (0.05, TURN_RATE), 'turn_right': (0.05, -TURN_RATE)}
MEDIUM_COMMANDS = {'straight': (0.05, 0.0), 'turn_left': (0.05, 0.075), 'turn_right': (0.05, -0.075)}


def sample_turn(group, rng, deck, medium=False):
    commands = MEDIUM_COMMANDS if medium else COMMANDS
    if group != 'train':
        return group, commands[group]
    if not deck:
        deck.extend(rng.permutation(['straight', 'turn_left', 'turn_right', 'turn_left', 'turn_right']))
    group = str(deck.pop())
    vx, wz = commands[group]
    if medium and wz:
        rate = float(rng.uniform(0.045, 0.085))
        return group, (vx, rate if wz > 0 else -rate)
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


class MediumTurnTracker(TurnTracker):
    # Scale only the pair score (1.184 -> 2.202 at target), not the 2.4 s bonus.
    PAIR_GAIN = 1.86
    FIRST_HALF_WEIGHT = 1.0

    @property
    def minimum_mm(self):
        return 350.0 if self.wz else 400.0

    @staticmethod
    def _progress(ratio):
        # Odd, bounded and nearly flat above target; modest overshoot still earns credit.
        return tanh(1.8 * ratio) * (1.0 + 0.25 * exp(-((abs(ratio) - 1.) / 0.9)**2))

    def finish_pair(self, duration, valid, *, first_half=False):
        delta = self.turn - self.start_turn
        self.mark_cycle()
        if not self.wz:
            return 0.0
        ratio = delta / (self.wz * duration)
        self.block.append(ratio if valid else None)
        weight = self.FIRST_HALF_WEIGHT if first_half else 1.0
        score = weight * self.PAIR_GAIN * self._progress(ratio) if valid else 0.0
        # Also reward net progress over 2.4 s to average out alternating contact impulses.
        if len(self.block) == 3:
            if None not in self.block and ratio * sum(self.block) > 0:
                score += 0.5 * self._progress(sum(self.block) / 3)
            self.block.clear()
        self.bonus += score
        return score

    def heading_ok(self):
        if not self.wz:
            return super().heading_ok()
        return self.consistent() and radians(30) <= abs(self.turn) <= radians(95)
