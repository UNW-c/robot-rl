"""C5 simulation conditions. Sector angles describe applied force, from +X towards +Y."""
from dataclasses import dataclass

import numpy as np


SECTORS = tuple(f'd{a:03d}' for a in range(0, 360, 45))
HALF_SECTOR = 180 / len(SECTORS)
RAMP_STEPS = 32768
PUSH_FIELDS = ('strength', 'azimuth_deg', 'push_n', 'push_ms', 'friction', 'response_ms',
               'torque_nm', 'delay_ms', 'start_a0_deg', 'start_a1_deg', 'attempts', 'noise_seed')


@dataclass(frozen=True)
class Variation:
    # Initial simulation sweep, not hardware tolerances.
    extra_force_n: float = 0.5
    duration_ms: int = 10
    fall_target_deg: float = 12.
    friction_delta: float = 0.15
    response_fraction: float = 0.10
    torque_loss: float = 0.10
    delay_ms: int = 20
    accel_sigma: float = 0.10
    gyro_sigma: float = 0.02
    attitude_sigma_deg: float = 0.5


class PushDomain:
    def __init__(self, model, variation=Variation()):
        self.range = variation
        self.friction = model.geom_friction[:, 0].copy()
        self.response = model.actuator_dynprm[:, 0].copy()
        self.torque = model.actuator_forcerange.copy()
        self.params = {}

    def configure(self, env, params=None):
        cfg, model = env.cfg, env.model
        self.params = params or {}
        if not params:
            model.geom_friction[:, 0] = self.friction
            model.actuator_dynprm[:, 0] = self.response
            model.actuator_forcerange[:] = self.torque
            env.delay_ms = 0
            return
        # Equal-priority contacts use the larger sliding coefficient of the pair.
        model.geom_friction[:, 0] = params['friction']
        model.actuator_dynprm[:, 0] = self.response * (params['response_ms'] / cfg.response_ms)
        model.actuator_forcerange[:] = self.torque * (params['torque_nm'] / cfg.torque_limit_nm)
        env.delay_ms = params['delay_ms']
        self.noise = np.random.default_rng(params['noise_seed'])

    def reset(self, env, sector, strength, jitter):
        cfg, rng, span = env.cfg, env.np_random, self.range
        center = SECTORS.index(sector) * 2 * HALF_SECTOR
        angle = (center + rng.uniform(-HALF_SECTOR, HALF_SECTOR)) % 360
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        extra = strength * span.extra_force_n
        duration = int(round(strength * span.duration_ms))
        # Keep the sampled azimuth and physical parameters on retries. Only a
        # grounded side fall is part of this course, never an inverted reset.
        params = dict(strength=strength, azimuth_deg=angle,
                      friction=self.friction[env.ground] + strength * rng.uniform(-1, 1) * span.friction_delta,
                      response_ms=cfg.response_ms * (1 + strength * rng.uniform(-1, 1) * span.response_fraction),
                      torque_nm=cfg.torque_limit_nm * (1 - strength * rng.random() * span.torque_loss),
                      delay_ms=int(rng.integers(0, round(strength * span.delay_ms) + 1)),
                      noise_seed=int(rng.integers(2**32)))
        self.configure(env, params)
        for attempt in range(1, 33):
            ms = cfg.push_ms + int(rng.integers(-duration, duration + 1))
            target = np.radians(strength * span.fall_target_deg * rng.uniform(-1, 1, 2)) if strength else None
            force = env._push(direction, jitter, ms, (cfg.push_min_n - extra, cfg.push_max_n + extra), target)
            up = env.data.xmat[env.base, 6:9]
            tilt = float(np.degrees(np.arccos(np.clip(up[2], -1., 1.))))
            if 70 <= tilt <= 120 and env._base_contact():
                a0, a1 = np.degrees(env.data.qpos[7:])
                params.update(push_n=force, push_ms=ms, start_a0_deg=a0, start_a1_deg=a1, attempts=attempt)
                return dict(pose=sector, tilt_deg=tilt, **params)
        raise RuntimeError(f'No grounded C5 side fall at {angle:.2f} deg after {attempt} attempts')

    def observe(self, obs):
        strength = self.params.get('strength', 0.)
        if strength:
            span = self.range
            noise = self.noise.standard_normal(9) * strength
            obs[:3] += noise[:3] * (span.accel_sigma / 9.81)
            obs[3:6] += noise[3:6] * (span.gyro_sigma / 10.)
            up = obs[8:11]
            up += noise[6:] * np.radians(span.attitude_sigma_deg)
            up /= np.linalg.norm(up)
        return obs
