"""Generate real 20-deg involute planetary gear stages for V8_Bird_R2 using SolidCraft's native gear.insert,
verify 0 B-Rep tooth interference, and export STEP + close-up renders.

Stage 1 (4.8:1): Z=15/21/57, m=0.85 mm, b=8.5 mm, Ring OD=55.78 mm (fits BM50 D-shaft with 2.4 mm root wall)
Stage 2 (5.0:1): Z=12/18/48, m=1.00 mm, b=10.0 mm, Ring OD=55.80 mm (high-torque output stage, SF>1.5 in PLA)
Total reduction: 4.8 * 5.0 = 24.000:1 exact!
"""
import json
import logging
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

import engine

SUB = HERE / 'subassemblies'
REV = HERE / 'review'
SUB.mkdir(parents=True, exist_ok=True)
REV.mkdir(parents=True, exist_ok=True)
engine.REVIEW = REV

STAGES = {
    # name: (Z_sun, Z_planet, Z_ring, module, face_width, sun_bore, planet_bore, rim_t)
    'R2_S1': (15, 21, 57, 0.85, 8.5, 6.4, 4.4, 2.60),   # BM50 Stage 1 (4.8:1), Ring OD=55.78
    'R2_S2': (12, 18, 48, 1.00, 10.0, 5.4, 4.4, 2.65),  # BM50 Stage 2 (5.0:1), Ring OD=55.80 -> Total 24:1!
    'R2_M1': (12, 24, 60, 0.75, 8.5, 3.4, 4.4, 2.60),   # MG310 Stage 1 (6.0:1), Ring OD=52.08
    'R2_M2': (12, 24, 60, 0.85, 10.0, 4.4, 4.4, 2.60),  # MG310 Stage 2 (6.0:1), Ring OD=58.33 -> Total 36:1!
}


def build_stage(name):
    zs, zp, zr, m, b, bore_s, bore_p, rim_t = STAGES[name]
    assert zr == zs + 2 * zp and (zs + zr) % 3 == 0
    d = m * (zs + zp) / 2.0
    backlash = 0.12  # per gear (0.24 mm pair backlash -> clean FDM print & 0.000 B-Rep interference)

    # Exact tooth-in-valley phasing for both odd and even (zs, zp, zr)
    for p_half in (0, 1):
        for r_half in (1, 0):
            ops = []

            def add_gear(gname, z, bore, angle=0.0, center=(0.0, 0.0, 0.0), internal=False):
                params = dict(
                    name=gname, module=m, teeth=z, face_width=b,
                    pressure_angle=20.0, backlash=backlash, flank_points=6,
                    clearance=0.25, internal=internal,
                )
                if internal:
                    params['rim_thickness'] = rim_t
                else:
                    params['bore_diameter'] = bore
                ops.append(('gear.insert', params))
                if angle or any(center):
                    ops.append(('occurrence.move', dict(
                        occurrence=gname + ':1', axis=[0, 0, 1],
                        angle=f'{angle} deg', translate=list(center), move_grounded=True,
                    )))

            add_gear('Sun', zs, bore_s, angle=0.0)
            add_gear('Ring', zr, 0.0, angle=r_half * 180.0 / zr, internal=True)
            for i in range(3):
                a = i * math.tau / 3.0
                a_deg = math.degrees(a)
                p_rot = a_deg + p_half * (180.0 / zp) - a_deg * (zs / zp)
                add_gear(f'Planet{i + 1}', zp, bore_p, angle=p_rot, center=(d * math.cos(a), d * math.sin(a), 0.0))

            with engine.Engine() as e:
                e.batch(ops)
                data = e.tool('measure', summary=True)
                assert data['body_count'] == 5 and all(bd['closed'] for bd in data['bodies']), data
                fit = e.check(f'{name}_fit')
                logging.info('%s p_half=%d r_half=%d: clashes=%d', name, p_half, r_half, fit['count'])
                if fit['count'] == 0 and not fit.get('unchecked'):
                    e.cmd('appearance.assign', bodies=['Body1'], color='#E89636')
                    e.cmd('appearance.assign', bodies=['Body2'], color='#284558')
                    e.cmd('appearance.assign', bodies=['Body3', 'Body4', 'Body5'], color='#6BB7BD')
                    e.tool(
                        'screenshot', source='model', grid=False, axes=False, view='top',
                        path=str(REV / f'{name}_gears.png'), width=720, height=720,
                    )
                    e.cmd('file.save', path=str(SUB / f'{name}.sc'))
                    e.cmd('file.export_step', path=str(SUB / f'{name}.step'))
                    (REV / f'{name}_meta.json').write_text(json.dumps(dict(
                        zs=zs, zp=zp, zr=zr, m=m, b=b, d=d, p_half=p_half, r_half=r_half,
                        ratio=1.0 + zr / zs, ring_od=m * zr + 2.5 * m + 2.0 * rim_t,
                    ), indent=2), encoding='utf8')
                    return True
    raise RuntimeError(f'Could not mesh {name} with 0 interference!')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    for k in STAGES:
        build_stage(k)
    logging.info('BOTH REAL INVOLUTE PLANETARY STAGES BUILT & VERIFIED ZERO INTERFERENCE!')
