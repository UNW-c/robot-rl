"""Mirrored joint targets in the V8 normalized action space."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BirdGait:
    start_ms: int = 200
    step_ms: int = 400
    prepare_ms: int = 50
    drive_ms: int = 70
    amplitude: float = 0.72
    prepare: tuple = (0.02, -0.15, 0.22, 0.13, -0.1, -0.32)
    drive: tuple = (-0.6, 0.6, -1.0, 0.6, -0.5, 1.0)

    def conditioned_action(self, elapsed_ms, first_side, steps, vx_cmd):
        """W5.1 only. Keep knee shortening and roll; scale sagittal sweep about a marching pose."""
        base = self.action(elapsed_ms, first_side, steps)
        index, local = divmod(elapsed_ms - self.start_ms, self.step_ms)
        if not 0 <= index < steps or local < self.prepare_ms:
            return base
        # Equal 95 mm links: leg angle = hip + knee/2. Shift the landing point
        # without reversing knee drive or changing the mean pitch of the two legs.
        # At ~150 mm leg length, opposed 2 degree offsets change spacing by ~10 mm.
        peak = self.prepare_ms + self.drive_ms
        envelope = max(0.0, min((local - self.prepare_ms) / self.drive_ms,
                                (self.step_ms - local) / (self.step_ms - peak)))
        side = first_side if index % 2 == 0 else -first_side
        shift = side * 0.20 * np.clip(1.0 - vx_cmd / 0.05, -0.6, 1.6) * envelope
        base[1] += shift
        base[4] -= shift
        return base

    def action(self, elapsed_ms, first_side, steps):
        index, local = divmod(elapsed_ms - self.start_ms, self.step_ms)
        if not 0 <= index < steps:
            return np.zeros(6)
        if local < self.prepare_ms:
            command = np.array(self.prepare)
        elif local < self.prepare_ms + self.drive_ms:
            command = self.amplitude * np.array(self.drive)
        else:
            return np.zeros(6)
        # Opposed hip pitch targets couple yaw through ground contact, not a yaw actuator.
        side = first_side if index % 2 == 0 else -first_side
        return command if side > 0 else np.roll(command, 3)
