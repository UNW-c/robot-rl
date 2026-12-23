"""Verify 0 B-Rep interference inside standalone V8_R2_Actuator_BM50_24to1 & MG310_36to1 gearboxes
and render section cutaway + exploded-lid views showing all real involute teeth, carriers, and dual 6805 bearings.
"""
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

import engine

CAD = HERE / 'cad'
REV = HERE / 'review'
engine.REVIEW = REV


def check_and_render(stem):
    step_path = CAD / f'{stem}.step'
    with engine.Engine() as e:
        e.cmd('file.insert_step', path=str(step_path), flatten=True, name=stem, link=False)
        m = e.tool('measure', summary=True)
        assert all(b['closed'] for b in m['bodies']), f'Open body in {stem}!'
        fit = e.check(stem + '_fit_raw')
        oem_ex = []
        real = []
        for it in fit.get('interferences', []):
            a, b = it['a'], it['b']
            if 'Motor' in a and 'Motor' in b:
                oem_ex.append([a, b, 'OEM motor STEP internal'])
            else:
                real.append(it)
        if oem_ex:
            fit = e.check(stem + '_fit', exclude_pairs=oem_ex)
        logging.info('%s: bodies=%d, real_clashes=%d', stem, len(m['bodies']), len(real))
        for c in real:
            logging.warning('CLASH %s vs %s vol=%.4f', c['a'], c['b'], c.get('volume_mm3', -1))

        # Save .sc file for direct SolidCraft inspection
        e.cmd('file.save', path=str(CAD / f'{stem}.sc'))
        # Render ISO exterior
        e.tool('screenshot', source='model', grid=False, axes=False, view='iso',
               path=str(REV / f'{stem}_iso.png'), width=900, height=750)
        # Active section plane along XZ (Y=0) to show BOTH real involute planetary stages + dual 6805 bearings!
        e.cmd('inspect.section', plane='XZ', at=0.0, hatch=True)
        e.tool('screenshot', source='model', grid=False, axes=False, view='front',
               path=str(REV / f'{stem}_section_front.png'), width=960, height=720)
        e.tool('screenshot', source='model', grid=False, axes=False, view='iso',
               path=str(REV / f'{stem}_section_iso.png'), width=960, height=720)
        # Also hide Housing & Lid via section at Z=23.5 (XY) to show Stage-2 involute gear meshing directly!
        e.cmd('inspect.section', plane='XY', at=23.5, hatch=False)
        e.tool('screenshot', source='model', grid=False, axes=False, view='top',
               path=str(REV / f'{stem}_section_s2_top.png'), width=760, height=760)
        e.cmd('inspect.section', clear=True)
        return len(real)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    c1 = check_and_render('V8_R2_Actuator_BM50_24to1')
    c2 = check_and_render('V8_R2_Actuator_MG310_36to1')
    assert c1 == 0 and c2 == 0, f'Actuator clashes: BM50={c1}, MG310={c2}'
    logging.info('BOTH REAL-GEAR ACTUATORS PASSED WITH 0 INTERFERENCE!')
