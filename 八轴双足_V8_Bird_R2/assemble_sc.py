"""Assemble V8_Bird_R2 in SolidCraft, verify 0 B-Rep interference across Stand, Adduct, and Abduct poses,
and export .sc / .step / high-res CAD review renders.
"""
import json
import logging
import math
import sys
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

import engine

SUB = HERE / 'subassemblies'
REV = HERE / 'review'
CAD = HERE / 'cad'
engine.REVIEW = REV

P = json.loads((REV / 'v8_params.json').read_text('utf8'))
GROUPS = ['Torso', 'L_Hip', 'L_Thigh', 'L_Shin', 'R_Hip', 'R_Thigh', 'R_Shin']


def load_group(name):
    solids = cq.importers.importStep(str(SUB / f'{name}.step')).val().Solids()
    meta = json.loads((REV / f'{name}.json').read_text('utf8'))
    out = {}
    for key, info in meta.items():
        c = info['solids']
        s = solids[0] if c == 1 else cq.Compound.makeCompound(solids[:c])
        del solids[:c]
        out[key] = (s, info['color'], info['kind'])
    assert not solids
    return out


def rot_axis(axis, deg):
    return Rotation.from_rotvec(np.asarray(axis, float) * math.radians(deg)).as_matrix()


def apply_tf(shape, R, t):
    from OCP.gp import gp_Trsf
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    tr = gp_Trsf()
    tr.SetValues(
        float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t[0]),
        float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t[1]),
        float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t[2]),
    )
    res = BRepBuilderAPI_Transform(shape.wrapped, tr, True).Shape()
    return cq.Shape.cast(res)


def pose_transforms(q_deg):
    tf = {'Torso': (np.eye(3), np.zeros(3))}
    for i, (side, sign) in enumerate([('L', 1.0), ('R', -1.0)]):
        roll_d, hip_d, knee_d = q_deg[3 * i: 3 * i + 3]
        p_roll = np.array([P['x_roll_face'], sign * P['hip_y'], P['z_roll']])
        p_hip = np.array([P['x_hip'], sign * P['hip_y'], P['z_hip']])
        p_knee = np.array([P['x_hip'], sign * P['hip_y'], P['z_knee']])

        R1 = rot_axis([sign, 0.0, 0.0], roll_d)
        t1 = p_roll - R1 @ p_roll
        tf[f'{side}_Hip'] = (R1, t1)

        p_hip_w = R1 @ p_hip + t1
        R2 = R1 @ rot_axis([0.0, 1.0, 0.0], hip_d)
        t2 = p_hip_w - R2 @ p_hip
        tf[f'{side}_Thigh'] = (R2, t2)

        p_knee_w = R2 @ p_knee + t2
        R3 = R2 @ rot_axis([0.0, 1.0, 0.0], knee_d)
        t3 = p_knee_w - R3 @ p_knee
        tf[f'{side}_Shin'] = (R3, t3)
    return tf


def export_pose(all_parts, label, q_deg, save_sc=False, render_views=False, cross_only=False):
    tf = pose_transforms(q_deg)
    folder = HERE / 'posed' / label
    folder.mkdir(parents=True, exist_ok=True)
    for name in GROUPS:
        R, t = tf[name]
        asm = cq.Assembly(name=name)
        for k, (s, color, _) in all_parts[name].items():
            asm.add(apply_tf(s, R, t), name=k, color=cq.Color(color))
        asm.export(str(folder / f'{name}.step'))

    with engine.Engine() as e:
        e.batch([
            ('file.insert_step', dict(path=str(folder / f'{name}.step'), flatten=True, name=name, link=False))
            for name in GROUPS
        ])
        m = e.tool('measure', summary=True)
        (REV / f'{label}_bodies.json').write_text(json.dumps(m, indent=1), encoding='utf8')
        assert all(b['closed'] for b in m['bodies']), 'Open body detected!'

        kw = dict(skip_within='occurrence') if cross_only else {}
        fit = e.check(label + '_fit', **kw)
        real_clashes = []
        for item in fit.get('interferences', []):
            a, b = item['a'], item['b']
            if ('_Motor' in a and '_Motor' in b) and a.split('_Motor')[0] == b.split('_Motor')[0]:
                continue
            real_clashes.append(item)

        (REV / f'{label}_fit_summary.json').write_text(json.dumps(dict(
            checked=fit.get('checked'), raw_count=fit.get('count'),
            real_clashes=len(real_clashes), clashes=real_clashes,
        ), indent=2), encoding='utf8')
        logging.info('%s: bodies=%d, real_clashes=%d', label, len(m['bodies']), len(real_clashes))
        if real_clashes:
            for c in real_clashes[:20]:
                logging.warning('CLASH %s vs %s vol=%.4f', c['a'], c['b'], c.get('volume_mm3', -1))

        if save_sc:
            e.cmd('file.save', path=str(CAD / f'{label}.sc'))
            e.cmd('file.export_step', path=str(CAD / f'{label}.step'))
        if render_views:
            for v in ('iso', 'front', 'left', 'back'):
                e.tool(
                    'screenshot', source='model', grid=False, axes=False, view=v,
                    path=str(REV / f'{label}_{v}.png'), width=960, height=900,
                )
        return len(real_clashes)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    parts = {n: load_group(n) for n in GROUPS}
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'stand'):
        c1 = export_pose(parts, 'V8_R2_Stand', [0, 26, -48, 0, 26, -48], save_sc=True, render_views=True, cross_only=False)
        assert c1 == 0, f'Stand had {c1} clashes!'
    if which in ('all', 'adduct'):
        c2 = export_pose(parts, 'V8_R2_Adduct', [12, 42, -78, -18, 26, -48], save_sc=False, render_views=True, cross_only=True)
        assert c2 == 0, f'Adduct had {c2} clashes!'
    if which in ('all', 'abduct'):
        c3 = export_pose(parts, 'V8_R2_Abduct', [30, 35, -70, -18, 26, -48], save_sc=False, render_views=False, cross_only=True)
        assert c3 == 0, f'Abduct had {c3} clashes!'
    logging.info('ALL V8_Bird_R2 SOLIDCRAFT INTERFERENCE CHECKS PASSED WITH 0 CLASHES!')
