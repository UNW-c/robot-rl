"""Export V8_Bird_R2 real CAD solids (including all 6 real 2-stage involute planetary gear trains,
dual 6805 bearings, monolithic unibody pelvis, and decoupled electronics pod) -> exact inertia tensors,
visual STLs, motor_data.json, and v8_bird_r2.xml.
"""
import hashlib
import json
import logging
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cadquery as cq
import mujoco as mj
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

SUB = HERE / 'subassemblies'
REV = HERE / 'review'
SIM = HERE / 'simulation'
MESH = SIM / 'meshes'
MESH.mkdir(parents=True, exist_ok=True)

P = json.loads((REV / 'v8_params.json').read_text('utf8'))
GROUPS = ['Torso', 'L_Hip', 'L_Thigh', 'L_Shin', 'R_Hip', 'R_Thigh', 'R_Shin']


class LinkInertia:
    def __init__(self, origin_mm):
        self.origin = np.asarray(origin_mm, float) * 0.001
        self.parts = []
        self.graphics = defaultdict(list)

    def add(self, shape, mass_kg, label):
        vol = shape.Volume()
        assert vol > 0 and mass_kg > 0
        com = np.array(shape.Center().toTuple(), float) * 0.001
        # CadQuery matrixOfInertia is in mm^5 (unit density) -> scale by mass / vol * 1e-6 -> kg*m^2
        J = np.array(cq.Shape.matrixOfInertia(shape), float) * (mass_kg / vol) * 1e-6
        self.parts.append((mass_kg, com, J, label))

    def props(self):
        m = sum(a[0] for a in self.parts)
        c = sum(a[0] * a[1] for a in self.parts) / m
        J = np.zeros((3, 3))
        by_type = defaultdict(float)
        for mass, center, tensor, label in self.parts:
            d = center - c
            J += tensor + mass * ((d @ d) * np.eye(3) - np.outer(d, d))
            by_type[label] += mass
        eig = np.linalg.eigvalsh(J)
        assert eig[0] > 0 and eig[2] < eig[:2].sum() + 1e-12, eig
        return dict(
            mass=float(m),
            center=c.tolist(),
            local_com=(c - self.origin).tolist(),
            origin=self.origin.tolist(),
            tensor=J.tolist(),
            by_type=dict(by_type),
            meshes=list(self.graphics.keys()),
        )

    def export_visuals(self, name):
        for color, shapes in self.graphics.items():
            vs, fs = [], []
            offset = 0
            for s in shapes:
                for solid in s.Solids():
                    v, f = solid.tessellate(0.12, 0.30)
                    if not f:
                        continue
                    vs.extend(pt.toTuple() for pt in v)
                    fs.append(np.asarray(f, dtype=np.int32) + offset)
                    offset += len(v)
            if not fs:
                continue
            pts = np.asarray(vs, float) * 0.001 - self.origin
            mesh = trimesh.Trimesh(pts, np.vstack(fs), process=False)
            mesh.export(MESH / f'{name}_{color}.stl')


def load_step_parts(name):
    solids = cq.importers.importStep(str(SUB / f'{name}.step')).val().Solids()
    meta = json.loads((REV / f'{name}.json').read_text('utf8'))
    for k, info in meta.items():
        c = info['solids']
        s = solids[0] if c == 1 else cq.Compound.makeCompound(solids[:c])
        del solids[:c]
        yield k, s, info
    assert not solids


def fmt(arr):
    return ' '.join(f'{float(x):.10g}' for x in arr)


def is_internal_gear(key):
    return any(tok in key for tok in ('_S1_', '_S2_', '_Carrier1', '_Carrier2'))


def build_mjcf():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    hip_y = P['hip_y']
    y_shin = P['y_out_face'] - 6.0  # 60.0 mm (exact center of Shin & Foot!)
    x_roll = P['x_roll_face']
    x_hip = P['x_hip']
    z_roll = P['z_roll']
    z_hip = P['z_hip']
    z_knee = P['z_knee']

    # Link frame origins in CAD Zero (mm)
    # Note: HipPitch & KneePitch rotate around Y, so placing their Y-origin at y_shin (60.0 mm)
    # aligns FootFrame strictly with the CAD foot centerline (X_HIP, ±y_shin, Z_FOOT)!
    origins = {
        'Torso': [0.0, 0.0, z_roll],
        'L_Hip': [x_roll, hip_y, z_roll],
        'L_Thigh': [x_hip, y_shin, z_hip],
        'L_Shin': [x_hip, y_shin, z_knee],
        'R_Hip': [x_roll, -hip_y, z_roll],
        'R_Thigh': [x_hip, -y_shin, z_hip],
        'R_Shin': [x_hip, -y_shin, z_knee],
    }

    links = {n: LinkInertia(origins[n]) for n in GROUPS}
    for name in GROUPS:
        link = links[name]
        for key, shape, info in load_step_parts(name):
            kind = info['kind']
            vol = info['volume']
            col = info['color'][1:]
            # Omit enclosed internal planetary gear teeth from visual STL for crisp fast rendering,
            # while 100% including their exact CAD mass & inertia tensor!
            if not is_internal_gear(key):
                link.graphics[col].append(shape)
            if kind == 'Envelope':
                if key == 'DriverPCB':
                    link.add(shape, 0.055, 'PCB')
                elif key == 'HostPCB':
                    link.add(shape, 0.037, 'PCB')
                continue
            if kind == 'OEM':
                mass = 0.174 if ('HipPitch' in key or 'KneePitch' in key) else 0.070
            elif kind == 'Battery':
                mass = 0.1877
            elif kind == 'Bearing':
                # Real 6805-2RS (25x37x7 mm) bearing mass = 22 g each (44 g per dual-bearing joint!)
                mass = 0.022
            elif kind == 'PLA':
                # Structural FDM PLA (~55% gyroid infill + 4 walls -> 0.68 g/cm^3)
                mass = vol * 6.8e-7
            elif kind == 'Gear':
                # 100% solid printed PLA involute gears, carriers & DriveBoss (1.24 g/cm^3)
                mass = vol * 1.24e-6
            elif kind == 'Steel':
                mass = vol * 7.85e-6
            elif kind == 'Rubber':
                mass = vol * 1.20e-6
            else:
                raise ValueError(f'Unknown kind {kind} for {key}')
            link.add(shape, mass, kind)
        link.export_visuals(name)

    # Distribute 40 g harness/cable allowance realistically across Torso, Hips, Thighs
    links['Torso'].add(cq.Solid.makeBox(60, 70, 10, (-40, -35, z_roll + 50)), 0.020, 'wire')
    for side, sign in (('L', 1), ('R', -1)):
        links[f'{side}_Hip'].add(cq.Solid.makeCylinder(2.5, 45, (10, sign * y_shin, z_hip), (1, 0, 0)), 0.005, 'wire')
        links[f'{side}_Thigh'].add(cq.Solid.makeCylinder(2.5, 70, (x_hip, sign * y_shin, z_knee + 15)), 0.005, 'wire')

    inertia_data = {n: links[n].props() for n in GROUPS}
    total_mass = sum(v['mass'] for v in inertia_data.values())
    com_zero = sum(np.array(v['center']) * v['mass'] for v in inertia_data.values()) / total_mass
    logging.info('Total V8_Bird_R2 CAD mass: %.4f kg | Zero-pose CoM (mm): %s', total_mass, np.round(com_zero * 1000, 2))
    for n in GROUPS:
        logging.info('  %-8s %.3f kg | %s', n, inertia_data[n]['mass'], {k: round(v * 1000, 1) for k, v in inertia_data[n]['by_type'].items()})

    # === Motor & Gearbox Specs (6 active joints: L_roll, L_hip, L_knee, R_roll, R_hip, R_knee) ===
    joints = ['L_hip_roll', 'L_hip_pitch', 'L_knee_pitch', 'R_hip_roll', 'R_hip_pitch', 'R_knee_pitch']
    g_roll = P['gears']['MG310_36']
    g_bm = P['gears']['BM50_25']
    ratio = [g_roll['ratio'], g_bm['ratio'], g_bm['ratio']] * 2
    eff = [g_roll['eta'], g_bm['eta'], g_bm['eta']] * 2
    t_in = [g_roll['t_in'], g_bm['t_in'], g_bm['t_in']] * 2
    rpm_r = [g_roll['rpm_rated'], g_bm['rpm_rated'], g_bm['rpm_rated']] * 2
    rpm_nl = [g_roll['rpm_noload'], g_bm['rpm_noload'], g_bm['rpm_noload']] * 2
    j_rot = [g_roll['j_rotor'], g_bm['j_rotor'], g_bm['j_rotor']] * 2

    continuous_Nm = [r * e * t for r, e, t in zip(ratio, eff, t_in)]
    rated_rad_s = [rpm * math.pi / 30.0 / r for rpm, r in zip(rpm_r, ratio)]
    no_load_rad_s = [rpm * math.pi / 30.0 / r for rpm, r in zip(rpm_nl, ratio)]
    armature = [j * (r ** 2) for j, r in zip(j_rot, ratio)]
    damping = [0.025, 0.008, 0.008] * 2
    loss = [0.020, 0.015, 0.015] * 2

    motor_data = dict(
        joints=joints,
        ratio=ratio,
        efficiency=eff,
        continuous_Nm=continuous_Nm,
        rated_rad_s=rated_rad_s,
        no_load_rad_s=no_load_rad_s,
        armature=armature,
        damping=damping,
        loss=loss,
    )
    (SIM / 'motor_data.json').write_text(json.dumps(motor_data, indent=2), encoding='utf8')
    (SIM / 'inertia.json').write_text(json.dumps(inertia_data, indent=2), encoding='utf8')

    # === Build MJCF XML ===
    root = ET.Element('mujoco', model='V8_Bird_R2 | 6-DOF Reinforced Reverse-Knee | Decoupled Pod')
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', inertiafromgeom='false')
    ET.SubElement(root, 'option', timestep='0.001', integrator='implicitfast', cone='elliptic', impratio='5', tolerance='1e-10', iterations='60')
    vis = ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'global', azimuth='130', elevation='-14', offwidth='1280', offheight='800')
    ET.SubElement(vis, 'map', znear='0.003')

    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'texture', name='checker', type='2d', builtin='checker', width='256', height='256', rgb1='.24 .31 .37', rgb2='.32 .40 .46')
    ET.SubElement(asset, 'material', name='tiles', texture='checker', texrepeat='6 6', texuniform='true')

    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 0.05', material='tiles', friction='0.6 0.005 0.0005', condim='3', solref='0.004 1', solimp='0.95 0.99 0.001')
    ET.SubElement(world, 'light', pos='0.4 -1.0 2.0', dir='-0.2 0.5 -1', directional='true')

    act = ET.SubElement(root, 'actuator')
    sens = ET.SubElement(root, 'sensor')

    def populate_body(node, name):
        info = inertia_data[name]
        J = np.array(info['tensor'])
        ET.SubElement(
            node, 'inertial',
            mass=f"{info['mass']:.10g}",
            pos=fmt(info['local_com']),
            fullinertia=fmt(J[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
        )
        for col in info['meshes']:
            mid = f'{name}_{col}'
            ET.SubElement(asset, 'mesh', name=mid, file=f'{mid}.stl', inertia='shell')
            rgba = [int(col[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] + [1.0]
            ET.SubElement(node, 'geom', type='mesh', mesh=mid, rgba=fmt(rgba), contype='0', conaffinity='0', group='2')

    torso_b = ET.SubElement(world, 'body', name='Torso', pos=fmt(np.array(origins['Torso']) * 0.001))
    ET.SubElement(torso_b, 'freejoint', name='base')
    ET.SubElement(torso_b, 'site', name='imu_site', pos='-0.008 0.0 0.075', size='0.003', rgba='1 0.5 0 0')
    ET.SubElement(sens, 'accelerometer', name='accelerometer', site='imu_site')
    ET.SubElement(sens, 'gyro', name='gyro', site='imu_site')
    ET.SubElement(sens, 'framequat', name='orientation', objtype='site', objname='imu_site')
    populate_body(torso_b, 'Torso')
    # Pelvis + decoupled pod collision box
    ET.SubElement(torso_b, 'geom', name='torso_col', type='box', pos='-0.010 0 0.032', size='0.056 0.056 0.060', group='3', rgba='.5 .3 .1 0', friction='0.5 0.005 0.0005', solref='0.004 1', solimp='0.95 0.99 0.001')

    lim = P['limits_deg']
    foot_rot_rad = math.radians(P['foot_mount_deg'])
    foot_quat = [math.cos(foot_rot_rad / 2), 0.0, math.sin(foot_rot_rad / 2), 0.0]

    for side_idx, (side, sign) in enumerate([('L', 1.0), ('R', -1.0)]):
        base_j = side_idx * 3
        hip_name = f'{side}_Hip'
        hip_pos = (np.array(origins[hip_name]) - np.array(origins['Torso'])) * 0.001
        hip_b = ET.SubElement(torso_b, 'body', name=hip_name, pos=fmt(hip_pos))
        j_roll = f'{side}_hip_roll'
        ET.SubElement(
            hip_b, 'joint', name=j_roll, axis=f'{sign:g} 0 0',
            range=fmt(np.radians(lim['hip_roll'])),
            armature=f'{armature[base_j]:.10g}', damping=f'{damping[base_j]:.6g}', frictionloss=f'{loss[base_j]:.6g}',
        )
        populate_body(hip_b, hip_name)
        ET.SubElement(hip_b, 'geom', name=f'{side}_hip_col', type='cylinder', pos=fmt([0.0475, sign * 0.045, -0.016]), euler='1.5707963268 0 0', size='0.036 0.035', group='3', rgba='.5 .3 .1 0')

        thigh_name = f'{side}_Thigh'
        thigh_pos = (np.array(origins[thigh_name]) - np.array(origins[hip_name])) * 0.001
        thigh_b = ET.SubElement(hip_b, 'body', name=thigh_name, pos=fmt(thigh_pos))
        j_hp = f'{side}_hip_pitch'
        ET.SubElement(
            thigh_b, 'joint', name=j_hp, axis='0 1 0',
            range=fmt(np.radians(lim['hip_pitch'])),
            armature=f'{armature[base_j + 1]:.10g}', damping=f'{damping[base_j + 1]:.6g}', frictionloss=f'{loss[base_j + 1]:.6g}',
        )
        populate_body(thigh_b, thigh_name)
        ET.SubElement(thigh_b, 'geom', name=f'{side}_knee_col', type='cylinder', pos=fmt([0.0, sign * 0.041, -0.095]), euler='1.5707963268 0 0', size='0.036 0.035', group='3', rgba='.5 .3 .1 0')

        shin_name = f'{side}_Shin'
        shin_pos = (np.array(origins[shin_name]) - np.array(origins[thigh_name])) * 0.001
        shin_b = ET.SubElement(thigh_b, 'body', name=shin_name, pos=fmt(shin_pos))
        j_kp = f'{side}_knee_pitch'
        ET.SubElement(
            shin_b, 'joint', name=j_kp, axis='0 1 0',
            range=fmt(np.radians(lim['knee_pitch'])),
            armature=f'{armature[base_j + 2]:.10g}', damping=f'{damping[base_j + 2]:.6g}', frictionloss=f'{loss[base_j + 2]:.6g}',
        )
        populate_body(shin_b, shin_name)
        ET.SubElement(shin_b, 'geom', name=f'{side}_shin_col', type='capsule', fromto='0 0 -0.015 0 0 -0.082', size='0.008', group='3', rgba='.5 .3 .1 0')

        # Option-1 Olive Flat-Rocker Foot Frame (angled +22 deg on Shin so sole is horizontal in standing pose!)
        foot_frame = ET.SubElement(shin_b, 'body', name=f'{side}_FootFrame', pos='0 0 -0.095', quat=fmt(foot_quat))
        ET.SubElement(foot_frame, 'inertial', mass='1e-6', pos='0 0 0', diaginertia='1e-9 1e-9 1e-9')
        foot_fric = '0.6 0.005 0.0005'
        # Central flat rubber contact patch: 40 x 26 mm, bottom strictly at z_foot = -0.018
        ET.SubElement(
            foot_frame, 'geom', name=f'{side}_foot_flat', type='box',
            pos='0.001 0 -0.014', size='0.020 0.013 0.004',
            friction=foot_fric, condim='3', solref='0.004 1', solimp='0.95 0.99 0.001',
            rgba='0.1 0.8 0.5 0', group='3',
        )
        for tag, cx, cz, rad, hy in [
            ('fwd1', 0.0245, -0.0117, 0.0055, 0.0090),
            ('fwd2', 0.0320, -0.0098, 0.0048, 0.0050),
            ('aft1', -0.0225, -0.0117, 0.0055, 0.0090),
            ('aft2', -0.0300, -0.0098, 0.0048, 0.0050),
        ]:
            ET.SubElement(
                foot_frame, 'geom', name=f'{side}_foot_{tag}', type='capsule',
                fromto=fmt([cx, -hy, cz, cx, hy, cz]), size=f'{rad}',
                friction=foot_fric, condim='3', solref='0.004 1', solimp='0.95 0.99 0.001',
                rgba='0.1 0.8 0.5 0', group='3',
            )
        ET.SubElement(foot_frame, 'site', name=f'{side}_foot', type='box', pos='0.001 0 -0.014', size='0.038 0.017 0.006', rgba='0 0 0 0')
        ET.SubElement(sens, 'touch', name=f'{side}_foot', site=f'{side}_foot')

        for local_i, jn in enumerate((j_roll, j_hp, j_kp)):
            k = base_j + local_i
            mn = f'motor_{jn}'
            ET.SubElement(act, 'motor', name=mn, joint=jn, ctrlrange=fmt([-continuous_Nm[k], continuous_Nm[k]]), gear='1')
            ET.SubElement(sens, 'jointpos', name=f'jointpos_{jn}', joint=jn)
            ET.SubElement(sens, 'jointvel', name=f'jointvel_{jn}', joint=jn)
            ET.SubElement(sens, 'actuatorfrc', name=f'torque_{jn}', actuator=mn)

    xml_path = SIM / 'v8_bird_r2.xml'
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding='utf8')

    # Verify load + standing pose CoM alignment + foot geometry match
    m = mj.MjModel.from_xml_path(str(xml_path))
    d = mj.MjData(m)
    assert (m.nq, m.nv, m.nu, m.neq) == (13, 12, 6, 0), (m.nq, m.nv, m.nu, m.neq)

    q_stand = np.radians([0.0, P['stand_hip_deg'], P['stand_knee_deg']] * 2)
    d.qpos[7:] = q_stand
    mj.mj_forward(m, d)
    foot_id = m.geom('L_foot_flat').id
    sole_z = d.geom_xpos[foot_id, 2] - abs(d.geom_xmat[foot_id, 6:]) @ m.geom_size[foot_id]
    d.qpos[2] -= sole_z
    mj.mj_forward(m, d)
    foot_x = d.geom_xpos[foot_id, 0]
    foot_y = d.geom_xpos[foot_id, 1]
    foot_normal = d.geom_xmat[foot_id].reshape(3, 3)[:, 2]
    com = d.subtree_com[0]

    # Verify rubber visual STL bottom matches collider bottom in standing pose
    sole_mesh = trimesh.load(MESH / 'L_Shin_162534.stl')
    shin_bid = m.body('L_Shin').id
    R_shin = d.xmat[shin_bid].reshape(3, 3)
    p_shin = d.xpos[shin_bid]
    verts_w = (sole_mesh.vertices @ R_shin.T) + p_shin
    mesh_min_z = float(verts_w[:, 2].min())

    digest = hashlib.sha256(xml_path.read_bytes() + (SIM / 'motor_data.json').read_bytes()).hexdigest()
    logging.info('MJCF OK! nq=%d nv=%d nu=%d neq=%d mass=%.4f kg', m.nq, m.nv, m.nu, m.neq, m.body_mass.sum())
    logging.info('Foot flat normal in stand: %s | Visual rubber min_z = %+.3f mm (collider = 0.000 mm)', np.round(foot_normal, 6), mesh_min_z * 1000)
    logging.info('Bird Stand: TorsoZ=%.2fmm | Foot=(%.2f, ±%.2f)mm | CoM=(%.2f, %.2f, %.2f)mm | CoM_X - Foot_X = %+.2fmm',
                 d.qpos[2] * 1000, foot_x * 1000, foot_y * 1000, com[0] * 1000, com[1] * 1000, com[2] * 1000, (com[0] - foot_x) * 1000)
    logging.info('Continuous torque limits (Nm): Roll=%.3f | Hip/Knee=%.3f', continuous_Nm[0], continuous_Nm[1])
    logging.info('Rated speeds (rad/s): Roll=%.2f | Hip/Knee=%.2f', rated_rad_s[0], rated_rad_s[1])
    logging.info('SHA256(v8_bird_r2.xml + motor_data.json) = %s', digest)


if __name__ == '__main__':
    build_mjcf()
