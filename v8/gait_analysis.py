"""Extract left-to-left cycle means from the mechanical walk.py log."""
import argparse
import json
import logging
from pathlib import Path

import mujoco as mj
import numpy as np

from .environment import JOINTS, V8StandEnv


class CycleAnalysis:
    def __init__(self, q, log):
        self.q = q
        self.log = log
        self.dt = float(np.median(np.diff(log[:, 0])))

    def _starts(self, foot):
        raised = self.log[:, 7 + foot] > 2.0
        edges = np.flatnonzero(np.diff(np.r_[0, raised, 0])).reshape(-1, 2)
        return [i for i, j in edges if (j - i) * self.dt >= 0.04 and i > 0 and j < len(raised)]

    def extract(self):
        left, right = self._starts(0), self._starts(1)
        cycles = [(i, j) for i, j in zip(left, left[1:]) if sum(i < r < j for r in right) == 1]
        if not cycles:
            raise ValueError('No complete alternating cycles')
        env = V8StandEnv(stage='W2')
        features = []
        try:
            for pos in self.q:
                env.data.qpos[:] = pos
                mj.mj_fwdPosition(env.model, env.data)
                features.append([env._leg_length(s) * 1000 for s in (1, -1)])
        finally:
            env.close()
        angles = np.degrees(np.unwrap(np.radians(self.log[:, 4:7]), axis=0))
        # Euler angle rates, not body-frame gyro readings.
        values = np.column_stack((angles, np.gradient(angles, self.dt, axis=0),
                                  self.log[:, 7:11], self.log[:, 13:19], features))
        names = ['roll_deg', 'pitch_deg', 'yaw_delta_deg', 'roll_deg_s', 'pitch_deg_s',
                 'yaw_deg_s', 'L_mm', 'R_mm', 'L_N', 'R_N',
                 *(name + '_deg' for name in JOINTS), 'L_length_mm', 'R_length_mm']
        phase = np.linspace(0, 1, 101)
        samples = []
        for i, j in cycles:
            sample = np.array([np.interp(i + phase * (j-i), np.arange(i, j+1), v[i:j+1])
                               for v in values.T])
            sample[2] -= sample[2, 0]
            samples.append(sample)
        mean = np.mean(samples, axis=0)
        return {'cycles': len(cycles), 'median_ms': round(float(np.median([j-i for i,j in cycles])) * self.dt * 1000, 2),
                'phase': phase.round(2).tolist(), 'mean': dict(zip(names, mean.round(5).tolist()))}


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with np.load(args.source) as data:
        result = CycleAnalysis(data['q'], data['a']).extract()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    logging.info('Cycles: %d, median %.1f ms', result['cycles'], result['median_ms'])
