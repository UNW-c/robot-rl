"""Paired evaluation of deterministic position controllers on the same reset."""
import csv

import mujoco as mj
import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

from .curriculum import CourseEnv, POSES
from .exploration import RightingPolicy
from .generalization import SECTORS


class MeasuredEnv(CourseEnv):
    """Collect motor work and saturation at the 1 ms physics rate during evaluation."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.trace = np.empty((cfg.period_ms, 9))

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.max_tilt = info['tilt_deg']
        self.max_spin = np.linalg.norm(self.data.qvel[3:6])
        self.work = 0.
        self.peak_ms = np.zeros(2, dtype=int)
        self.falls = 0
        self.upright = self.max_tilt <= 15
        return obs, info

    def _integrate(self, target):
        d = self.data
        # Actuator force and velocity are evaluated together before integration.
        for index, row in enumerate(self.trace):
            if index == self.delay_ms:
                d.ctrl[:] = target
            mj.mj_step(self.model, d)
            row[:2] = d.actuator_force
            row[2:4] = d.actuator_velocity
            row[4:7] = d.qvel[3:6]
            row[7:] = d.qpos[4:6]
        force = self.trace[:, :2]
        self.work += np.abs(force * self.trace[:, 2:4]).sum() * self.model.opt.timestep
        self.peak_ms += (np.abs(force) >= self.model.actuator_forcerange[:, 1] - 1e-10).sum(axis=0)
        self.max_spin = max(self.max_spin, np.linalg.norm(self.trace[:, 4:7], axis=1).max())
        # Rzz of the free joint quaternion equals 1 - 2*(qx^2 + qy^2).
        up = 1 - 2 * np.square(self.trace[:, 7:]).sum(axis=1)
        self.max_tilt = max(self.max_tilt, np.degrees(np.arccos(np.clip(up.min(), -1., 1.))))
        if self.upright and up.min() <= np.cos(np.deg2rad(70)):
            self.falls += 1
            self.upright = False
        if up[-1] >= np.cos(np.deg2rad(15)):
            self.upright = True


class TrainingWorker(CourseEnv):
    """Keep rollout data and RNG intact while this process evaluates a separate model."""

    def prepare_comparison(self, level, weights):
        if not hasattr(self, 'evaluation'):
            self.evaluation = MeasuredEnv(self.cfg)
            self.controllers = {}
        self.evaluation.level = level
        self.methods = ['current', 'zero']
        if 'best' in weights:
            self.methods.append('best')
        for name, state in weights.items():
            if name not in self.controllers:
                self.controllers[name] = RightingPolicy(self.observation_space, self.action_space,
                                                         lambda _: 0.).eval()
            self.controllers[name].load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})

    def compare(self, jobs):
        pose, seed = jobs[self.rank]
        e = self.evaluation
        rows = []
        zero = np.zeros(2)
        for name in self.methods:
            policy = self.controllers.get(name)
            key = 'sector' if pose in SECTORS else 'pose'
            obs, initial = e.reset(seed=seed, options={key: pose})
            while True:
                action = zero if policy is None else policy.predict(obs, deterministic=True)[0]
                obs, _, done, timeout, info = e.step(action)
                if done or timeout:
                    break
            rows.append([e.level, pose, seed, name, int(done), e.elapsed, initial['tilt_deg'],
                         e.max_tilt, e.max_spin, e.work, *e.peak_ms, e.falls, info['tilt_deg']])
            if name == 'current':
                current = (done, e.elapsed, info)
        return current, rows

    def close(self):
        if hasattr(self, 'evaluation'):
            self.evaluation.close()
        super().close()


class ReturnWorker(TrainingWorker):
    """Full C5 episodes with a dense settling cost after the first balance sample."""
    error_scale_deg = 30.

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        if self.still_ms:
            self.milestones.add('return')
        if 'return' in self.milestones:
            error = np.abs(np.degrees(self.data.qpos[7:]))
            target = np.abs(np.degrees(self.data.ctrl))
            # Charge both axes and the slower one. Leaving the band costs time again.
            cost = (error.mean() + error.max() + 0.5 * target.mean()) / self.error_scale_deg
            cost += float(not self.held) + 2. * (not self.still_ms)
            reward = -cost * self.cfg.period_ms / 1000 + float(done)
            if self.capture:
                info['frame'] = (*info['frame'][:-1], reward)
        return obs, reward, done, timeout, info


class LiftWorker(TrainingWorker):
    """Short C4 acquisition task. MeasuredEnv still evaluates the complete recovery."""
    horizon_ms = 1800
    bridge_probability = 0.25

    def _mixed_start(self):
        self.course = 4
        self.pose = POSES[(self.rank + self.side_count) % len(POSES)]
        self.side_count += 1

    def _lift_start(self, jitter):
        if self.np_random.random() < self.bridge_probability:
            return self._lift_reset(jitter, bridge=True)
        return self._push_to_side(jitter)

    def step(self, action):
        obs, reward, _, _, info = super().step(action)
        reached = info['handoff'] or info['tilt_deg'] < 15
        finished = reached or self.elapsed >= self.horizon_ms
        info['lift_end'] = finished
        info['lift_reached'] = reached
        if reached:
            reward += 3.
            info['phase'] = 'Target'
            if self.capture:
                info['frame'] = (*info['frame'][:-1], reward)
        # Terminal state of a finite acquisition task, not a time-limit bootstrap.
        return obs, reward, finished, False, info


class ComparisonLog:
    def __init__(self, pool, stream):
        self.pool = pool
        self.writer = csv.writer(stream)
        self.writer.writerow(['steps', 'course', 'pose', 'seed', 'method', 'success', 'elapsed_ms',
                              'start_tilt_deg', 'max_tilt_deg', 'max_spin_rad_s', 'abs_work_j',
                              'a0_peak_ms', 'a1_peak_ms', 'falls', 'final_tilt_deg'])

    def run(self, model, level, jobs, best_path, tick):
        states = {'current': model.policy.state_dict()}
        if best_path is not None:
            _, params, _ = load_from_zip_file(best_path, device='cpu', load_data=False)
            states['best'] = params['policy']
        # NumPy arrays pass through the worker pipes without per-tensor shared handles.
        weights = {name: {k: v.detach().cpu().numpy() for k, v in state.items()}
                   for name, state in states.items()}
        if not tick(0):
            return None
        self.pool.env_method('prepare_comparison', level, weights)
        results = []
        for i in range(0, len(jobs), self.pool.num_envs):
            batch = jobs[i:i + self.pool.num_envs]
            if not tick(i):
                return None
            pairs = self.pool.env_method('compare', batch, indices=range(len(batch)))
            for current, rows in pairs:
                results.append(current)
                self.writer.writerows([model.num_timesteps, *row] for row in rows)
        return results if tick(len(jobs)) else None
