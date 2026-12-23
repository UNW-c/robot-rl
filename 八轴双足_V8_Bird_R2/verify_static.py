"""Verify V8_Bird_R2 static CoM alignment, standing balance, perturbation recovery, and torque margins."""
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SIM = HERE / 'simulation'
XML = SIM / 'v8_bird_r2.xml'
MOTOR = json.loads((SIM / 'motor_data.json').read_text('utf8'))
T_MAX = np.array(MOTOR['continuous_Nm'], float)
W_RATED = np.array(MOTOR['rated_rad_s'], float)


def quat_to_rpy(q_wxyz):
    r = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    return r.as_euler('xyz', degrees=True)


def lowest_foot_z(m, d, side=None):
    sides = ('L', 'R') if side is None else (side,)
    min_z = 1e9
    for s in sides:
        for suffix in ('flat', 'fwd1', 'fwd2', 'aft1', 'aft2'):
            gid = m.geom(f'{s}_foot_{suffix}').id
            if m.geom_type[gid] == mj.mjtGeom.mjGEOM_BOX:
                z_low = d.geom_xpos[gid, 2] - abs(d.geom_xmat[gid, 6:]) @ m.geom_size[gid]
            else:
                half_len = m.geom_size[gid, 1]
                rad = m.geom_size[gid, 0]
                axis_z = abs(d.geom_xmat[gid, 8]) * half_len
                z_low = d.geom_xpos[gid, 2] - axis_z - rad
            min_z = min(min_z, z_low)
    return min_z


def place_on_floor(m, d, q_deg, pitch_deg=0.0):
    mj.mj_resetData(m, d)
    r = Rotation.from_euler('y', pitch_deg, degrees=True).as_quat()
    d.qpos[3:7] = [r[3], r[0], r[1], r[2]]
    d.qpos[7:] = np.radians(q_deg)
    mj.mj_forward(m, d)
    d.qpos[2] -= lowest_foot_z(m, d)
    mj.mj_forward(m, d)


def foot_fz(m, d, side):
    f_z = 0.0
    for c_i in range(d.ncon):
        c = d.contact[c_i]
        n1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom1) or ''
        n2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom2) or ''
        if n1.startswith(f'{side}_foot_') or n2.startswith(f'{side}_foot_'):
            buf = np.zeros(6)
            mj.mj_contactForce(m, d, c_i, buf)
            f_z += buf[0] * abs(c.frame[2])
    return f_z


def main():
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)

    # Search exact balanced bird standing pose (sole horizontal -> pitch + hip + knee = -22 deg!)
    best = None
    for pitch_eq in np.linspace(10.0, 22.0, 25):
        for knee_eq in (-76.0, -72.0, -68.0):
            hip_eq = -22.0 - pitch_eq - knee_eq
            if not (25.0 <= hip_eq <= 48.0):
                continue
            place_on_floor(m, d, [0.0, hip_eq, knee_eq, 0.0, hip_eq, knee_eq], pitch_deg=pitch_eq)
            gid = m.geom('L_foot_flat').id
            dx = (d.subtree_com[0, 0] - d.geom_xpos[gid, 0]) * 1000.0
            if best is None or abs(dx) < abs(best[0]):
                best = (dx, pitch_eq, hip_eq, knee_eq)

    dx_best, pitch_eq, hip_eq, knee_eq = best
    q_stand_deg = [0.0, hip_eq, knee_eq, 0.0, hip_eq, knee_eq]
    place_on_floor(m, d, q_stand_deg, pitch_deg=pitch_eq)
    gid = m.geom('L_foot_flat').id
    com = d.subtree_com[0]
    foot_pos = d.geom_xpos[gid]
    print(f'=== 1. Balanced Bird Standing Pose (Pitch={pitch_eq:+.1f} deg, Hip={hip_eq:+.1f} deg, Knee={knee_eq:+.1f} deg) ===')
    print(f'  TorsoZ={d.qpos[2]*1000:.2f} mm | CoM=({com[0]*1000:+.2f}, {com[1]*1000:+.2f}, {com[2]*1000:.2f}) mm')
    print(f'  Foot  =({foot_pos[0]*1000:+.2f}, ±{foot_pos[1]*1000:.2f}) mm | CoM_X - Foot_X = {(com[0]-foot_pos[0])*1000:+.2f} mm')
    print(f'  Foot normal = {np.round(d.geom_xmat[gid].reshape(3,3)[:,2], 5)} | Joint margins: Hip +{65-hip_eq:.0f} deg, Knee {knee_eq-(-105):.0f} deg')

    # Free standing + lateral/sagittal push impulse test
    q_ref = np.radians(q_stand_deg)
    kp = np.array([30.0, 26.0, 26.0, 30.0, 26.0, 26.0])
    kd = np.array([0.90, 0.75, 0.75, 0.90, 0.75, 0.75])
    peak_tau = np.zeros(6)
    peak_w = np.zeros(6)
    steady_tau = []
    max_rpy_err = np.zeros(3)

    for step in range(6000):
        t = step * m.opt.timestep
        d.xfrc_applied[:] = 0.0
        if 2.0 <= t < 2.1:
            d.xfrc_applied[m.body('Torso').id, 0] = 1.5
        elif 4.0 <= t < 4.1:
            d.xfrc_applied[m.body('Torso').id, 1] = 1.5

        q = d.qpos[7:]
        qd = d.qvel[6:]
        rpy = quat_to_rpy(d.qpos[3:7])
        pitch_err = math.radians(rpy[1] - pitch_eq)
        pitch_vel = d.qvel[4]
        roll_err = math.radians(rpy[0])
        roll_vel = d.qvel[3]

        q_cmd = q_ref.copy()
        d_hip = -0.45 * pitch_err - 0.05 * pitch_vel
        q_cmd[[1, 4]] += d_hip
        q_cmd[[2, 5]] -= d_hip
        d_roll = 0.35 * roll_err + 0.04 * roll_vel
        q_cmd[0] -= d_roll
        q_cmd[3] += d_roll

        tau = np.clip(kp * (q_cmd - q) - kd * qd, -T_MAX, T_MAX)
        d.ctrl[:] = tau
        mj.mj_step(m, d)
        peak_tau = np.maximum(peak_tau, np.abs(tau))
        peak_w = np.maximum(peak_w, np.abs(d.qvel[6:]))
        max_rpy_err = np.maximum(max_rpy_err, np.abs([rpy[0], rpy[1] - pitch_eq, rpy[2]]))
        if 1.0 <= t < 1.95:
            steady_tau.append(np.abs(tau))

    steady_tau = np.mean(steady_tau, axis=0)
    rpy = quat_to_rpy(d.qpos[3:7])
    lfz, rfz = foot_fz(m, d, 'L'), foot_fz(m, d, 'R')
    print('\n=== 2. 6.0 s Standing + Push Recovery (1.5 N forward @ 2s, 1.5 N lateral @ 4s) ===')
    print(f'  Final t=6.0s: TorsoZ={d.qpos[2]*1000:.2f} mm | RPY=({rpy[0]:+.2f}, {rpy[1]:+.2f}, {rpy[2]:+.2f}) deg')
    print(f'  Max attitude deviation during pushes: Roll={max_rpy_err[0]:.2f} deg, Pitch={max_rpy_err[1]:.2f} deg, Yaw={max_rpy_err[2]:.2f} deg')
    print(f'  Final Foot Fz: L={lfz:.2f} N | R={rfz:.2f} N | Sum={lfz+rfz:.2f} N (mg={m.body_mass.sum()*9.81:.2f} N)')
    for i, jn in enumerate(MOTOR['joints']):
        print(f'  {jn:<14s}: steady={steady_tau[i]:.3f} Nm ({steady_tau[i]/T_MAX[i]*100:4.1f}%) | peak={peak_tau[i]:.3f} Nm ({peak_tau[i]/T_MAX[i]*100:4.1f}%) | peak_w={peak_w[i]:.2f}/{W_RATED[i]:.2f} rad/s')


if __name__ == '__main__':
    main()
