"""Continuous command sequences. Only the ramped command enters the policy."""
from math import degrees, exp, radians

from .micro_turn import MediumTurnTracker


SWITCH_GROUPS = ('seq_L_R', 'seq_R_L', 'seq_flip')
HORIZON_MS = 20000
RAMP_MS = 400
VX = 0.05


def sequence(group, rng, trial=0):
    """Return immutable (segment end in ms, target rad/s) pairs."""
    if group == 'seq_flip':
        rate = -0.075 if trial % 2 else 0.075
        return ((10000, rate), (HORIZON_MS, -rate))
    if group in ('seq_L_R', 'seq_R_L'):
        rate = 0.075 if group == 'seq_L_R' else -0.075
        return ((4000, 0.), (10000, rate), (14000, 0.), (HORIZON_MS, -rate))
    if group != 'train':
        raise ValueError(f'Unknown switch sequence: {group}')
    # Three segments cannot cover 20 s at 6.4 s each. Reserve feasible slots for the rest.
    remaining = HORIZON_MS // RAMP_MS
    segments = []
    previous = None
    for rest in reversed(range(int(rng.integers(4, 6)))):
        low, high = max(8, remaining - 16 * rest), min(16, remaining - 8 * rest)
        remaining -= int(rng.integers(low, high + 1))
        direction = int(rng.choice([s for s in (-1, 0, 1) if s != previous]))
        rate = direction * float(rng.uniform(0.045, 0.085)) if direction else 0.
        segments.append((HORIZON_MS - remaining * RAMP_MS, rate))
        previous = direction
    return tuple(segments)


class SwitchTracker(MediumTurnTracker):
    @property
    def minimum_mm(self):
        return 900.0

    def __init__(self, q, plan):
        super().__init__(q, (VX, plan[0][1]))
        self.plan = plan
        self.index = 0
        self.segment_start = 0
        self.start_heading = 0.0
        self.yaws = []
        self.active_rate = self.wz

    def rewarded_progress(self, mm, duration=1.0):
        # Keep the forward cap while ramping out of a turn as well.
        return min(mm, 1000 * self.vx * duration) if self.active_rate else mm

    def command_at(self, elapsed):
        age = elapsed - self.segment_start
        if not self.index or age >= RAMP_MS:
            return VX, self.wz
        old = self.plan[self.index - 1][1]
        return VX, old + (self.wz - old) * (age / RAMP_MS)

    def close_segment(self, elapsed):
        if elapsed == self.plan[self.index][0]:
            self.yaws.append(self.turn - self.start_heading)

    def next_command(self, elapsed):
        # Called after settling the old segment's last reward. Preserve global pose and distance.
        if elapsed == self.plan[self.index][0] and self.index + 1 < len(self.plan):
            self.index += 1
            self.segment_start = elapsed
            self.start_heading = self.turn
            self.wz = self.plan[self.index][1]
            self.mark_cycle()
            self.block.clear()
        command = self.command_at(elapsed)
        self.active_rate = command[1]
        return command

    def heading_ok(self):
        if len(self.yaws) != len(self.plan):
            return False
        low, high = (25, 95) if len(self.plan) == 2 else (15, 65)
        for (_, rate), yaw in zip(self.plan, self.yaws):
            if rate:
                if yaw * rate <= 0 or not radians(low) <= abs(yaw) <= radians(high):
                    return False
            elif abs(yaw) > radians(25):
                return False
        return True

    def segment_score(self):
        # Never cancel opposing turns by averaging the entire episode's yaw.
        start = 0
        score = 0.0
        for (end, rate), yaw in zip(self.plan, self.yaws):
            duration = (end - start) / 1000
            score += (end - start) * exp(-((yaw / duration - rate) / 0.025)**2)
            start = end
        return score / HORIZON_MS

    def segment_fields(self):
        fields = {}
        for i in range(4):
            fields[f'seg{i+1}_yaw_deg'] = degrees(self.yaws[i]) if i < len(self.yaws) else None
            fields[f'seg{i+1}_wz'] = self.plan[i][1] if i < len(self.plan) else None
        return fields
