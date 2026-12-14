"""Reconstruct policy rollouts without changing the training integrator."""
import csv
import json
from functools import lru_cache
from math import gcd
from pathlib import Path
from threading import Lock

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO

from .curriculum import policy_env
from .environment import POSES, RightingEnv, Settings


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
DEFAULT_RUN = 'ppo_imu_attitude500'


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith('#'))
        return [row for row in reader if None not in row.values()]


def catalog():
    result = {}
    for path in sorted(RUNS.iterdir()):
        settings = path / 'settings.json'
        if not settings.is_file() or not (path / 'run.json').is_file():
            continue
        try:
            config = json.loads(settings.read_text(encoding='utf-8'))
            run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            continue  # A new training process may still be writing the file.
        if 'delay_ms' in config or run.get('eval'):
            continue
        result[path.name] = {'ready': (path / 'ppo.zip').is_file(),
                             'historical': 'push_ms' not in config,
                             'inputs': 17 if config.get('curriculum') else 11 if config.get('include_attitude') else 8,
                             'response': config['response_ms']}
    return result


def metrics(run):
    path = RUNS / run
    samples = [r for r in rows(path / 'evaluation.csv') if r['policy'] == 'ppo' and r['pose'] in POSES]
    progress = rows(path / 'progress.csv')
    episodes = rows(path / 'episodes.monitor.csv')
    return {'samples': samples, 'steps': [int(r['time/total_timesteps']) for r in progress],
            'rewards': [float(r['rollout/ep_rew_mean']) for r in progress],
            'success': [100 * float(r['rollout/success_rate'] or 0) for r in progress],
            'episodes': len(episodes), 'fps': int(progress[-1]['time/fps']) if progress else 0}


@lru_cache(maxsize=1)
def geometry():
    model = RightingEnv().model
    parts = []
    for i in range(model.nmesh):
        start, count = model.mesh_vertadr[i], model.mesh_vertnum[i]
        face, nface = model.mesh_faceadr[i], model.mesh_facenum[i]
        parts.extend([np.array([count, nface], dtype='<u4').tobytes(),
                      model.mesh_vert[start:start+count].astype('<f4').tobytes(),
                      model.mesh_face[face:face+nface].astype('<u4').tobytes()])
    return b''.join(parts)


class Recorder:
    def __init__(self, run):
        folder = RUNS / run
        settings = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
        self.env = policy_env(Settings.from_saved(settings))
        self.policy = PPO.load(folder / 'ppo.zip', device='cpu')
        self.model = self.env.model
        self.mesh_ids = [int(np.flatnonzero(self.model.geom_dataid == i)[0])
                         for i in range(self.model.nmesh)]
        self.toe = self.model.geom('toe').id
        self.aux = mj.MjData(self.model)
        self.snapshot = mj.MjData(self.model)
        self.lock = Lock()

    def _frame(self, d, time_ms):
        e = self.env
        hits = []
        force = np.empty(6)
        for index, contact in enumerate(d.contact):
            if e.ground not in contact.geom:
                continue
            mj.mj_contactForce(self.model, d, index, force)
            if force[0] <= 0:
                continue
            geom = next(i for i in contact.geom if i != e.ground)
            part = 'toe' if geom == self.toe else self.model.body(self.model.geom_bodyid[geom]).name
            hits.append([part, *contact.pos.tolist(), float(force[0])])
        rotation = d.site('imu_site').xmat
        roll = np.arctan2(rotation[7], rotation[8])
        pitch = np.arcsin(np.clip(-rotation[6], -1, 1))
        yaw = np.arctan2(rotation[3], rotation[0])
        return {'ms': time_ms, 'tilt': float(np.rad2deg(np.arccos(np.clip(d.xmat[e.base, 8], -1, 1)))),
                'mesh': np.hstack((d.geom_xpos[self.mesh_ids], d.geom_xmat[self.mesh_ids])).tolist(),
                'hits': hits, 'tip': d.site('tip').xpos.tolist(),
                'target': np.rad2deg(d.ctrl).tolist(), 'angle': np.rad2deg(d.qpos[7:]).tolist(),
                'torque': d.actuator_force.tolist(), 'accel': d.sensor('accelerometer').data.tolist(),
                'gyro': d.sensor('gyro').data.tolist(), 'rpy': np.rad2deg([roll, pitch, yaw]).tolist()}

    def record(self, pose, seed, method):
        if pose not in POSES or not 0 <= seed <= 2**32-1 or method not in ('ppo', 'hold'):
            raise ValueError('Invalid pose, seed or method')
        with self.lock, torch.inference_mode():
            e = self.env
            obs, _ = e.reset(seed=seed, options={'pose': pose})
            initial = e.data.ctrl / e.limits
            period = e.cfg.period_ms
            dt = gcd(period, 10)
            frames = []
            while True:
                action = initial if method == 'hold' else self.policy.predict(obs, deterministic=True)[0]
                # Only advance a clone between decisions. Extra forward passes change solver state.
                mj.mj_copyData(self.aux, self.model, e.data)
                self.aux.ctrl[:] = np.asarray(action, dtype=float) * e.limits
                for t in range(0, period, dt):
                    mj.mj_copyData(self.snapshot, self.model, self.aux)
                    mj.mj_forward(self.model, self.snapshot)
                    frames.append(self._frame(self.snapshot, e.elapsed + t))
                    mj.mj_step(self.model, self.aux, nstep=dt)
                obs, _, done, timeout, info = e.step(action)
                if not np.allclose(e.data.qpos, self.aux.qpos, atol=1e-10, rtol=0):
                    raise RuntimeError('Replay does not match the training integrator')
                if done or timeout:
                    frames.append(self._frame(e.data, e.elapsed))
                    return {'frames': frames, 'success': bool(done), 'period': period,
                            'torque_limit_nm': e.cfg.torque_limit_nm,
                            'best': info['best_tilt_deg'], 'hold': e.cfg.hold_ms}


@lru_cache(maxsize=2)
def recorder(run):
    return Recorder(run)
