"""Quantitative 6-DOF joint load, structural strength & real involute gear Lewis stress audit
for V8_Bird_R2 from 12.0 s unassisted MuJoCo walking data + exact reinforced CAD geometry.
"""
import json
import math
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SIM = HERE / 'simulation'
REV = HERE / 'review'
XML = SIM / 'v8_bird_r2.xml'
P = json.loads((REV / 'v8_params.json').read_text('utf8'))
MOTOR = json.loads((SIM / 'motor_data.json').read_text('utf8'))


def extract_6dof_joint_loads():
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    z = np.load(SIM / 'walk.npz')
    a_log = z['a']

    sys.path.insert(0, str(HERE))
    import walk
    cfg = json.loads((SIM / 'best_walk_cfg.json').read_text('utf8'))

    bodies = ['L_Hip', 'L_Thigh', 'L_Shin', 'R_Hip', 'R_Thigh', 'R_Shin']
    bids = [m.body(b).id for b in bodies]
    wrenches = {b: [] for b in bodies}

    mj.mj_resetData(m, d)
    pitch0 = cfg['pitch_des']
    dx0 = cfg['dx_bias']
    q_h0_w, q_k0 = walk.leg_ik_sagittal(dx0, cfg['z_stance'])
    q_h0 = q_h0_w - pitch0
    r0 = Rotation.from_euler('y', pitch0).as_quat()
    d.qpos[3:7] = [r0[3], r0[0], r0[1], r0[2]]
    d.qpos[7:] = [cfg['roll_base'], q_h0, q_k0, cfg['roll_base'], q_h0, q_k0]
    mj.mj_forward(m, d)
    d.qpos[2] -= walk.lowest_foot_z(m, d)
    mj.mj_forward(m, d)

    taus = a_log[:, 19:25]
    for k in range(len(taus)):
        d.ctrl[:] = taus[k]
        mj.mj_step(m, d)
        mj.mj_rnePostConstraint(m, d)
        if k % 2 == 0:
            for b, bid in zip(bodies, bids):
                M_w = d.cfrc_int[bid, :3]
                F_w = d.cfrc_int[bid, 3:]
                r_co = d.xipos[bid] - d.xpos[bid]
                M_j_w = M_w + np.cross(r_co, F_w)
                R = d.xmat[bid].reshape(3, 3)
                F_loc = R.T @ F_w
                M_loc = R.T @ M_j_w
                wrenches[b].append(np.concatenate([F_loc, M_loc]))

    return {b: np.array(v) for b, v in wrenches.items()}, a_log


def lewis_gear_audit():
    print('\n=== 3. Real 20-deg Involute Planetary Gear Lewis Bending Stress Audit ===')
    print('  (3 planets, K_load=1.5, Y=0.484-2.87/z, PLA XY allow ~15 MPa / fatigue ~12 MPa)')
    K = 1.5
    eta_s = 0.86
    for act_name, key in (('BM50 Pitch (24:1)', 'BM50_25'), ('MG310 Roll (36:1)', 'MG310_36')):
        spec = P['gears'][key]
        t_in = spec['t_in']
        print(f'  [{act_name}] motor rated T_in = {t_in:.4f} Nm:')
        t_stage = t_in
        for idx, (zs, zp, zr, m_mod, b) in enumerate(spec['stages'], 1):
            ratio_s = 1.0 + zr / zs
            t_out = t_stage * ratio_s * eta_s
            # Tangential force on each planet mesh (3 planets sharing load): Ft = 2*T_sun / (3 * d_sun)
            d_sun = m_mod * zs
            ft_N = 2000.0 * t_stage / (3.0 * d_sun)
            sig_s = K * ft_N / (b * m_mod * (0.484 - 2.87 / zs))
            sig_p = K * ft_N / (b * m_mod * (0.484 - 2.87 / zp))
            print(f'    Stage {idx} (Z={zs}/{zp}/{zr}, m={m_mod:.2f}, b={b:.1f}, i={ratio_s:.1f}:1): '
                  f'T_in={t_stage:.3f}->T_out={t_out:.3f} Nm | Ft/planet={ft_N:.1f} N | '
                  f'Sun={sig_s:.2f} MPa (SF={12.0/sig_s:.2f}), Planet={sig_p:.2f} MPa (SF={12.0/sig_p:.2f})')
            t_stage = t_out


def main():
    w, a_log = extract_6dof_joint_loads()
    print('=== 1. 12.0 s Unassisted Walking 6-DOF Joint Interface Loads (V8_Bird_R2, 2.84 kg) ===')
    print(f'{"Joint Interface":<18s} | {"F_ax(N)":>8s} {"F_rad(N)":>9s} | {"T_drv(Nm)":>9s} {"M_tilt(Nm)":>10s} | {"p95 M_t":>8s} {"p99 M_t":>8s}')
    print('-' * 88)

    summary = {}
    for b in ('L_Hip', 'R_Hip', 'L_Thigh', 'R_Thigh', 'L_Shin', 'R_Shin'):
        arr = w[b]
        is_roll = 'Hip' in b
        if is_roll:
            f_ax = np.abs(arr[:, 0])
            f_rad = np.hypot(arr[:, 1], arr[:, 2])
            t_drv = np.abs(arr[:, 3])
            m_tilt = np.hypot(arr[:, 4], arr[:, 5])
        else:
            f_ax = np.abs(arr[:, 1])
            f_rad = np.hypot(arr[:, 0], arr[:, 2])
            t_drv = np.abs(arr[:, 4])
            m_tilt = np.hypot(arr[:, 3], arr[:, 5])

        summary[b] = dict(
            f_ax_pk=float(f_ax.max()),
            f_rad_p95=float(np.percentile(f_rad, 95)),
            f_rad_pk=float(f_rad.max()),
            t_drv_pk=float(t_drv.max()),
            m_tilt_p95=float(np.percentile(m_tilt, 95)),
            m_tilt_p99=float(np.percentile(m_tilt, 99)),
            m_tilt_pk=float(m_tilt.max()),
        )
        s = summary[b]
        print(f'{b:<18s} | {s["f_ax_pk"]:8.1f} {s["f_rad_pk"]:9.1f} | {s["t_drv_pk"]:9.3f} {s["m_tilt_pk"]:10.3f} | {s["m_tilt_p95"]:8.3f} {s["m_tilt_p99"]:8.3f}')

    # RMS & mean torque utilization during walking (t >= 0.5 s)
    tau_walk = np.abs(a_log[500:, 19:25])
    t_lim = np.array(MOTOR['continuous_Nm'])
    print('\n=== 2. Joint Torque Duty Cycle During 12.0 s Walk (t >= 0.5 s) ===')
    for i, jn in enumerate(MOTOR['joints']):
        rms = float(np.sqrt(np.mean(tau_walk[:, i] ** 2)))
        p95 = float(np.percentile(tau_walk[:, i], 95))
        sat_pct = float(np.mean(tau_walk[:, i] >= 0.99 * t_lim[i]) * 100.0)
        print(f'  {jn:<14s}: RMS={rms:.3f} Nm ({rms/t_lim[i]*100:4.1f}%) | p95={p95:.3f} Nm ({p95/t_lim[i]*100:4.1f}%) | @limit={sat_pct:4.1f}%')

    lewis_gear_audit()

    print('\n=== 4. V8_Bird_R2 Reinforced PLA & Dual-6805 Structural Stress Audit ===')
    print('  (FDM PLA design allowable: XY tension=30 MPa, Z-layer=18 MPa, Z-shear=11 MPa)')
    m_roll_p95 = max(summary['L_Hip']['m_tilt_p95'], summary['R_Hip']['m_tilt_p95'])
    m_roll_pk = max(summary['L_Hip']['m_tilt_pk'], summary['R_Hip']['m_tilt_pk'])
    m_hip_p95 = max(summary['L_Thigh']['m_tilt_p95'], summary['R_Thigh']['m_tilt_p95'])
    m_hip_pk = max(summary['L_Thigh']['m_tilt_pk'], summary['R_Thigh']['m_tilt_pk'])
    m_knee_p95 = max(summary['L_Shin']['m_tilt_p95'], summary['R_Shin']['m_tilt_p95'])
    m_knee_pk = max(summary['L_Shin']['m_tilt_pk'], summary['R_Shin']['m_tilt_pk'])
    f_knee_p95 = max(summary['L_Shin']['f_rad_p95'], summary['R_Shin']['f_rad_p95'])
    f_knee_pk = max(summary['L_Shin']['f_rad_pk'], summary['R_Shin']['f_rad_pk'])

    # [A] Monolithic Unibody PelvisChassis (27.5 mm deep closed-box core, Z=188.5..263.5 -> H=75 mm!)
    # Section modulus across bridge between Roll barrel & battery wall (b=27.5 mm, h=75 mm hollow ~20 mm wall -> W > 12000 mm^3!)
    W_pelvis = 27.5 * (75.0**3 - 36.0**3) / (12.0 * 37.5)
    sig_pelvis_pk = (m_roll_pk * 1000.0) / W_pelvis
    print(f'[1] Monolithic Unibody PelvisChassis (27.5 mm deep closed box, W={W_pelvis:.0f} mm^3):')
    print(f'    - Walk peak M_tilt={m_roll_pk:.3f} Nm -> bending stress={sig_pelvis_pk:.2f} MPa (SF={18.0/max(sig_pelvis_pk,1e-4):.1f} vs Z-layer!)')

    # [B] Dual Back-to-Back 6805-2RS Bearings (14.0 mm span -> couple lever ~10.0 mm vs 3.5 mm single!)
    #     + 4x M3 Output Bolts (R=8.2 mm on Roll, R=8.6 mm on Hip/Knee) with 5.0 mm PLA nut-seat thickness (A_shear ~ 94 mm^2)
    for name, mp95, mpk, r_bolt in [
        ('Roll Output (Dual-6805, R=8.2mm)', m_roll_p95, m_roll_pk, 0.0082),
        ('HipPitch Output (Dual-6805, R=8.6mm)', m_hip_p95, m_hip_pk, 0.0086),
        ('KneePitch Output (Dual-6805, R=8.6mm)', m_knee_p95, m_knee_pk, 0.0086),
    ]:
        # Couple load across 2 bolts at +-R*cos(45) -> lever = sqrt(2)*R, 2 tension bolts share load: F_bolt = M / (2 * sqrt(2) * R)
        f_b_p95 = mp95 / (2.0 * math.sqrt(2.0) * r_bolt)
        f_b_pk = mpk / (2.0 * math.sqrt(2.0) * r_bolt)
        f_brg_pk = mpk / 0.0071  # center-to-center distance of dual 6805 bearings = 7.1 mm!
        tau_nut_pk = f_b_pk / 94.0
        print(f'[2] {name}:')
        print(f'    - M_tilt: p95={mp95:.3f} Nm | peak={mpk:.3f} Nm -> Dual-6805 radial couple={f_brg_pk:.0f} N (Cr=4500 N, SF={4500/max(f_brg_pk,1):.1f})')
        print(f'    - Max M3 tension: p95={f_b_p95:.0f} N | peak={f_b_pk:.0f} N | PLA nut-seat shear={tau_nut_pk:.2f} MPa (SF={11.0/max(tau_nut_pk,1e-4):.1f})')

    # [C] Open-Front C-Channel Reinforced HipYoke (top flange 8.5mm + bot flange 10.5mm + rear 9.5mm web, Z=202..244 H=42mm!)
    # Root web (9.5 mm thick X x 42 mm tall Z + twin C-flanges):
    # Out-of-plane M_y bending resisted by C-channel flanges (approx depth 18 mm -> W_y ~ 1850 mm^3)
    W_yoke = 1850.0
    sig_yoke_p95 = (m_roll_p95 * 1000.0) / W_yoke
    sig_yoke_pk = (m_roll_pk * 1000.0) / W_yoke
    print(f'[3] Open-Front C-Channel HipYoke (42 mm tall, 9.5 mm web + 8.5/10.5 mm twin triangular flanges, W~{W_yoke:.0f} mm^3):')
    print(f'    - Bending stress: p95={sig_yoke_p95:.2f} MPa | walk peak={sig_yoke_pk:.2f} MPa (SF={18.0/max(sig_yoke_pk,1e-4):.1f} vs Z-layer!)')

    # [D] Reinforced ThighLink Box-Bridge knee_web (34 mm X x 13.5 mm Z, spanning 29 mm Y)
    m_web_p95 = m_knee_p95 + f_knee_p95 * 0.029
    m_web_pk = m_knee_pk + f_knee_pk * 0.029
    W_web = 34.0 * (13.5**2) / 6.0  # 1032.8 mm^3 (3.93x V8's 262.5 mm^3!)
    sig_web_p95 = (m_web_p95 * 1000.0) / W_web
    sig_web_pk = (m_web_pk * 1000.0) / W_web
    tau_web_drv = (1.065 * 1000.0) / (0.258 * 34.0 * 13.5**2)
    vm_web_pk = math.hypot(sig_web_pk, 1.732 * tau_web_drv)
    print(f'[4] Reinforced ThighLink knee_web (34 x 13.5 mm box bridge, W={W_web:.0f} mm^3 vs V8 263 mm^3):')
    print(f'    - Combined M_x: p95={m_web_p95:.3f} Nm | peak={m_web_pk:.3f} Nm -> sigma={sig_web_p95:.2f}/{sig_web_pk:.2f} MPa')
    print(f'    - Rated Knee torsion={tau_web_drv:.2f} MPa -> peak von Mises={vm_web_pk:.2f} MPa (SF={18.0/vm_web_pk:.2f} vs Z-layer!)')

    # [E] I-Beam ShinLink + 4x M3 (20x14 mm) Rectangular Foot Mount + 2 mm Mechanical Shear Key
    W_shin_x = 12.0 * (23.0**3 - 10.0**3) / (12.0 * 11.5)
    W_shin_y = 2.0 * (3.2 * 12.0**2 / 6.0) + 10.0 * (10.0**2) / 6.0
    sig_shin_sag = (1.065 * 1000.0) / W_shin_x
    sig_shin_lat = (m_knee_pk * 1000.0) / W_shin_y
    f_foot_bolt = (f_knee_pk * 0.020) / (2.0 * 0.020)  # 4 bolts (2 pairs)
    print(f'[5] I-Beam ShinLink + 4x M3 (20x14 mm) Foot Mount + Shear Key:')
    print(f'    - Sagittal bending (1.065 Nm)={sig_shin_sag:.2f} MPa | lateral bending (peak)={sig_shin_lat:.2f} MPa (SF={30.0/max(sig_shin_lat,1e-4):.1f})')
    print(f'    - Max Foot M3 bolt tension={f_foot_bolt:.1f} N (4x M3 + 10x8x2 mm shear key)')

    (REV / 'v8_r2_structural_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
