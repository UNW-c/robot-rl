"""V8_Bird_R2 6-DOF Reverse-Knee Dynamic Walking Controller & MuJoCo Verification.
Hybrid high-bandwidth BM50 + armature-aware MG310 Capture-Point controller:
  - Fast BM50 stance-knee roll & roll-rate stabilization
  - Bounded-floor Roll Capture-Point placement (prevents MG310 armature trap)
  - Sagittal Raibert speed + pitch catch + stance hip pitch regulation + yaw steering
Zero external forces; strictly enforces hardware continuous torque & speed-torque envelope.
"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SIM = HERE / 'simulation'
XML = SIM / 'v8_bird_r2.xml'
MOTOR = json.loads((SIM / 'motor_data.json').read_text('utf8'))
P = json.loads((HERE / 'review' / 'v8_params.json').read_text('utf8'))

T_MAX = np.array(MOTOR['continuous_Nm'], float)
W_RATED = np.array(MOTOR['rated_rad_s'], float)
W_NOLOAD = np.array(MOTOR['no_load_rad_s'], float)
W_SPAN = W_NOLOAD - W_RATED
L_SEG = P['l_thigh'] * 0.001  # 0.095 m
Q_MIN = np.radians([P['limits_deg']['hip_roll'][0], P['limits_deg']['hip_pitch'][0], P['limits_deg']['knee_pitch'][0]] * 2)
Q_MAX = np.radians([P['limits_deg']['hip_roll'][1], P['limits_deg']['hip_pitch'][1], P['limits_deg']['knee_pitch'][1]] * 2)

DEFAULT_CFG = dict(
    v_des=0.16,
    t_step=0.245,
    pitch_des=0.390,       # Matches V8_Bird_R2 balanced pitch (~22.3 deg)!
    z_stance=-0.166,       # Taller bird knee (-54 deg) -> 1-leg static Hip=0.90 Nm, Knee=0.73 Nm (< 1.065 Nm!)
    h_clear=0.022,
    dx_bias=-0.034,
    roll_base=0.015,
    roll_band=0.045,
    stride_half=0.015,
    k_vx=0.30,
    k_pitch_dx=0.12,
    k_wy_dx=0.018,
    k_pitch_st=0.85,
    k_wy_st=0.09,
    k_vy_roll=2.70,
    k_roll_sw=0.60,
    k_y_roll=0.35,
    k_roll_st=0.45,
    k_wx_st=0.04,
    st_roll_relax=0.50,
    k_z_st_roll=0.095,
    k_z_st_wx=0.028,
    k_z_st_vy=0.080,
    dz_lat_cap=0.018,
    roll_lead=0.55,
    k_yaw=0.055,
    k_yaw_st=0.015,
    k_wz=0.015,
    push_z=0.002,
    kp_roll=185.0,
    kd_roll=16.5,
    kp_hp=48.0,
    kd_hp=1.45,
    kp_kp=54.0,
    kd_kp=1.65,
)


def quat_to_rpy(q_wxyz):
    r = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    return r.as_euler('xyz', degrees=False)


def leg_ik_sagittal(dx, dz):
    r = math.hypot(dx, dz)
    r = max(0.055, min(2.0 * L_SEG - 0.004, r))
    cos_k = np.clip((r * r) / (2.0 * L_SEG * L_SEG) - 1.0, -1.0, 1.0)
    q_knee = -math.acos(cos_k)
    q_hip = math.atan2(-dx, -dz) - 0.5 * q_knee
    return q_hip, q_knee


def lowest_foot_z(m, d, side=None, fast=False):
    sides = ('L', 'R') if side is None else (side,)
    min_z = 1e9
    suffixes = ('flat',) if fast else ('flat', 'fwd1', 'fwd2', 'aft1', 'aft2')
    for s in sides:
        for suffix in suffixes:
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


def foot_fz_and_self_col(m, d):
    fz = {'L': 0.0, 'R': 0.0}
    self_col = 0
    for c_i in range(d.ncon):
        c = d.contact[c_i]
        n1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom1) or ''
        n2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom2) or ''
        if 'floor' not in (n1, n2):
            self_col += 1
            continue
        other = n2 if n1 == 'floor' else n1
        for side in ('L', 'R'):
            if other.startswith(f'{side}_foot_'):
                buf = np.zeros(6)
                mj.mj_contactForce(m, d, c_i, buf)
                fz[side] += buf[0] * abs(c.frame[2])
    return fz['L'], fz['R'], self_col


_MODEL_CACHE = None


def get_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = mj.MjModel.from_xml_path(str(XML))
    return _MODEL_CACHE


def run_walk(params=None, duration=10.0, record=False):
    cfg = dict(DEFAULT_CFG)
    if params:
        cfg.update(params)

    m = get_model()
    d = mj.MjData(m)
    dt = m.opt.timestep

    mj.mj_resetData(m, d)
    pitch0 = cfg['pitch_des']
    dx0 = cfg['dx_bias']
    q_h0_w, q_k0 = leg_ik_sagittal(dx0, cfg['z_stance'])
    q_h0 = q_h0_w - pitch0
    r0 = Rotation.from_euler('y', pitch0).as_quat()
    d.qpos[3:7] = [r0[3], r0[0], r0[1], r0[2]]
    d.qpos[7:] = [cfg['roll_base'], q_h0, q_k0, cfg['roll_base'], q_h0, q_k0]
    mj.mj_forward(m, d)
    d.qpos[2] -= lowest_foot_z(m, d)
    mj.mj_forward(m, d)

    n_steps = int(round(duration / dt))
    q_log = np.zeros((n_steps, m.nq)) if record else None
    a_log = np.zeros((n_steps, 33)) if record else None

    vx_f = 0.0
    vy_f = 0.0
    t_prep = 0.25
    stance_side = 1
    phase_t = 0.0
    sw_start_dx = dx0
    st_start_dx = dx0
    sw_start_roll = cfg['roll_base']
    st_start_roll = cfg['roll_base']

    peak_tau = np.zeros(6)
    peak_w = np.zeros(6)
    limit_ms = 0
    self_col_ms = 0
    max_clear = {'L': 0.0, 'R': 0.0}
    step_clear_l = []
    step_clear_r = []
    cur_sw_clear = 0.0
    step_count = 0
    fell_at = None

    kp = np.array([cfg['kp_roll'], cfg['kp_hp'], cfg['kp_kp']] * 2)
    kd = np.array([cfg['kd_roll'], cfg['kd_hp'], cfg['kd_kp']] * 2)
    r_lo = max(Q_MIN[0] + 0.03, cfg['roll_base'] - cfg['roll_band'])
    r_hi = min(Q_MAX[0] - 0.03, cfg['roll_base'] + cfg['roll_band'])

    for k in range(n_steps):
        t = k * dt
        d.xfrc_applied[:] = 0.0  # Strictly zero external forces!

        rpy = quat_to_rpy(d.qpos[3:7])
        roll, pitch, yaw = rpy
        c_y, s_y = math.cos(yaw), math.sin(yaw)

        mj.mj_subtreeVel(m, d)
        vx_w, vy_w = d.subtree_linvel[0, 0], d.subtree_linvel[0, 1]
        vx_h = c_y * vx_w + s_y * vy_w
        vy_h = -s_y * vx_w + c_y * vy_w
        vx_f = 0.90 * vx_f + 0.10 * vx_h
        vy_f = 0.88 * vy_f + 0.12 * vy_h

        wx, wy, wz = d.qvel[3], d.qvel[4], d.qvel[5]
        q = d.qpos[7:].copy()
        qd = d.qvel[6:].copy()
        bias = d.qfrc_bias[6:].copy()
        lz = lowest_foot_z(m, d, 'L', fast=not record)
        rz = lowest_foot_z(m, d, 'R', fast=not record)
        lfz, rfz, scol = foot_fz_and_self_col(m, d)

        if d.qpos[2] < 0.105 or abs(roll) > 0.60 or abs(pitch) > 0.85:
            fell_at = t
            if record:
                q_log = q_log[:k]
                a_log = a_log[:k]
            break

        q_des = np.zeros(6)

        if t < t_prep:
            s = float(np.clip(t / t_prep, 0.0, 1.0))
            s_sm = 0.5 - 0.5 * math.cos(math.pi * s)
            lean_init = 0.022 * s_sm
            qh_w, qk = leg_ik_sagittal(dx0, cfg['z_stance'])
            qh = qh_w - cfg['pitch_des']
            d_hp = -0.45 * (pitch - cfg['pitch_des']) - 0.05 * wy
            for idx, sign in ((0, 1.0), (3, -1.0)):
                q_des[idx] = cfg['roll_base'] - sign * lean_init
                q_des[idx + 1] = qh + d_hp
                q_des[idx + 2] = qk - d_hp
            if k == int(round(t_prep / dt)) - 1:
                phase_t = 0.0
                stance_side = 1
                sw_start_dx = dx0
                st_start_dx = dx0
                sw_start_roll = q[3]
                st_start_roll = q[0]
                cur_sw_clear = 0.0
        else:
            v_ramp = min(1.0, (t - t_prep) / 1.0)
            v_cmd = cfg['v_des'] * v_ramp
            stride_h = cfg['stride_half'] * v_ramp

            phase_t += dt
            s = phase_t / cfg['t_step']

            sw_fz = rfz if stance_side == 1 else lfz
            cur_sw_clear = max(cur_sw_clear, (rz if stance_side == 1 else lz) * 1000.0)

            if s >= 1.0 or (s >= 0.52 and sw_fz > 5.0):
                if stance_side == 1:
                    step_clear_r.append(cur_sw_clear)
                else:
                    step_clear_l.append(cur_sw_clear)
                cur_sw_clear = 0.0
                stance_side = -stance_side
                phase_t = 0.0
                s = 0.0
                step_count += 1
                sw_idx = 3 if stance_side == 1 else 0
                st_idx = 0 if stance_side == 1 else 3
                qh_sw_cur = q[sw_idx + 1] + pitch
                sw_start_dx = -L_SEG * (math.sin(qh_sw_cur) + math.sin(qh_sw_cur + q[sw_idx + 2]))
                qh_st_cur = q[st_idx + 1] + pitch
                st_start_dx = -L_SEG * (math.sin(qh_st_cur) + math.sin(qh_st_cur + q[st_idx + 2]))
                sw_start_roll = q[sw_idx]
                st_start_roll = q[st_idx]

            st_idx = 0 if stance_side == 1 else 3
            sw_idx = 3 if stance_side == 1 else 0
            st_sign = float(stance_side)
            sw_sign = -st_sign

            s_c = float(np.clip(s, 0.0, 1.0))
            s_sm = 0.5 - 0.5 * math.cos(math.pi * s_c)
            s_roll = min(1.0, s_c / max(0.2, cfg['roll_lead']))
            s_roll_sm = 0.5 - 0.5 * math.cos(math.pi * s_roll)

            # === STANCE LEG ===
            yaw_des = float(np.clip(-cfg['k_y_roll'] * d.qpos[1], -0.22, 0.22))
            yaw_err = yaw - yaw_des
            dx_st_end = cfg['dx_bias'] - stride_h - st_sign * cfg.get('k_yaw_st', 0.0) * yaw_err
            dx_st = st_start_dx + (dx_st_end - st_start_dx) * s_c
            dz_st_lat = (
                cfg['k_z_st_roll'] * (st_sign * roll)
                + cfg['k_z_st_wx'] * (st_sign * wx)
                - cfg['k_z_st_vy'] * (st_sign * vy_f)
            )
            dz_st_lat = float(np.clip(dz_st_lat, -cfg['dz_lat_cap'], cfg['dz_lat_cap'] * 0.78))
            z_st = cfg['z_stance'] - cfg['push_z'] * math.sin(math.pi * s_c) + dz_st_lat
            qh_st_w, qk_st = leg_ik_sagittal(dx_st, z_st)

            pitch_des = cfg['pitch_des']
            p_fb = cfg['k_pitch_st'] * (pitch - pitch_des) + cfg['k_wy_st'] * wy
            q_des[st_idx + 1] = qh_st_w - pitch_des + p_fb
            q_des[st_idx + 2] = qk_st

            q_st_hold = st_start_roll + cfg['st_roll_relax'] * (cfg['roll_base'] - st_start_roll) * s_c
            r_fb = st_sign * (cfg['k_roll_st'] * roll + cfg['k_wx_st'] * wx)
            q_des[st_idx] = float(np.clip(q_st_hold + r_fb, r_lo, r_hi))

            # === SWING LEG ===
            z_sw = cfg['z_stance'] + cfg['h_clear'] * (math.sin(math.pi * s_c) ** 0.90)
            yaw_trim = -sw_sign * (cfg['k_yaw'] * yaw_err + cfg.get('k_wz', 0.015) * wz)
            dx_sw_target = (
                cfg['dx_bias']
                + stride_h
                + cfg['k_vx'] * (vx_f - v_cmd)
                + cfg['k_pitch_dx'] * (pitch - pitch_des)
                + cfg.get('k_wy_dx', 0.02) * wy
                + yaw_trim
            )
            dx_sw_target = float(np.clip(dx_sw_target, -0.085, 0.045))
            dx_sw = sw_start_dx + (dx_sw_target - sw_start_dx) * s_sm

            qh_sw_w, qk_sw = leg_ik_sagittal(dx_sw, z_sw)
            q_des[sw_idx + 1] = qh_sw_w - pitch
            q_des[sw_idx + 2] = qk_sw

            q_sw_roll_target = (
                cfg['roll_base']
                + sw_sign * (cfg['k_vy_roll'] * vy_f - cfg['k_roll_sw'] * roll)
            )
            q_sw_roll_min = max(r_lo, -0.22 - q[st_idx])
            q_sw_roll_target = float(np.clip(q_sw_roll_target, q_sw_roll_min, r_hi))
            q_des[sw_idx] = sw_start_roll + (q_sw_roll_target - sw_start_roll) * s_roll_sm

        q_des = np.clip(q_des, Q_MIN + 0.03, Q_MAX - 0.03)
        tau = kp * (q_des - q) - kd * qd + bias

        # Strict continuous speed-torque envelope
        limit = T_MAX * np.clip((W_NOLOAD - np.abs(qd)) / W_SPAN, 0.0, 1.0)
        tau = np.clip(tau, -limit, limit)

        d.ctrl[:] = tau
        mj.mj_step(m, d)

        peak_tau = np.maximum(peak_tau, np.abs(tau))
        peak_w = np.maximum(peak_w, np.abs(d.qvel[6:]))
        lim_hit = int(np.any((d.qpos[7:] <= Q_MIN + 0.005) | (d.qpos[7:] >= Q_MAX - 0.005)))
        limit_ms += lim_hit
        if scol > 0:
            self_col_ms += 1
        max_clear['L'] = max(max_clear['L'], lz * 1000.0)
        max_clear['R'] = max(max_clear['R'], rz * 1000.0)

        if record:
            q_log[k] = d.qpos
            a_log[k, 0] = t
            a_log[k, 1:4] = d.qpos[0:3] * 1000.0
            a_log[k, 4:7] = np.degrees(rpy)
            a_log[k, 7] = lz * 1000.0
            a_log[k, 8] = rz * 1000.0
            a_log[k, 9] = lfz
            a_log[k, 10] = rfz
            a_log[k, 11] = vx_h
            a_log[k, 12] = vy_h
            a_log[k, 13:19] = np.degrees(d.qpos[7:])
            a_log[k, 19:25] = tau
            a_log[k, 25:31] = d.qvel[6:]
            a_log[k, 31] = lim_hit
            a_log[k, 32] = scol

    metrics = dict(
        survived_s=duration if fell_at is None else fell_at,
        fell=fell_at is not None,
        steps=step_count,
        x_mm=float(d.qpos[0] * 1000.0),
        y_mm=float(d.qpos[1] * 1000.0),
        z_mm=float(d.qpos[2] * 1000.0),
        yaw_deg=float(math.degrees(quat_to_rpy(d.qpos[3:7])[2])),
        max_clear_L_mm=max_clear['L'],
        max_clear_R_mm=max_clear['R'],
        med_clear_L_mm=float(np.median(step_clear_l)) if step_clear_l else 0.0,
        med_clear_R_mm=float(np.median(step_clear_r)) if step_clear_r else 0.0,
        limit_ms=limit_ms,
        self_col_ms=self_col_ms,
        peak_tau_pct=(peak_tau / T_MAX * 100.0).tolist(),
        peak_w_pct=(peak_w / W_RATED * 100.0).tolist(),
        peak_tau=peak_tau.tolist(),
        peak_w=peak_w.tolist(),
    )
    if record:
        np.savez_compressed(SIM / 'walk.npz', q=q_log, a=a_log)
        (SIM / 'walk_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
    return metrics


def score_run(r):
    min_med_cl = min(r['med_clear_L_mm'], r['med_clear_R_mm'])
    return (
        (2000.0 if not r['fell'] else 0.0)
        + r['survived_s'] * 600.0
        + r['x_mm'] * 0.7
        + min(min_med_cl, 18.0) * 35.0
        - r['self_col_ms'] * 25.0
        - r['limit_ms'] * 5.0
        - abs(r['y_mm']) * 0.6
        - abs(r['yaw_deg']) * 5.0
        - max(0.0, max(r['peak_w_pct'][0], r['peak_w_pct'][3]) - 90.0) * 15.0
    )


def _eval_cand(args):
    cand, dur = args
    r = run_walk(cand, duration=dur, record=False)
    return score_run(r), cand, r


def parallel_optimize():
    keys = [
        ('z_stance', -0.174, -0.156),
        ('pitch_des', 0.30, 0.46),
        ('t_step', 0.21, 0.29),
        ('roll_base', -0.04, 0.06),
        ('roll_band', 0.015, 0.08),
        ('dx_bias', -0.045, -0.022),
        ('stride_half', 0.010, 0.024),
        ('k_vx', 0.16, 0.45),
        ('k_pitch_dx', 0.05, 0.24),
        ('k_wy_dx', 0.00, 0.04),
        ('k_pitch_st', 0.55, 1.50),
        ('k_wy_st', 0.05, 0.20),
        ('k_vy_roll', 1.40, 4.20),
        ('k_roll_sw', 0.25, 1.10),
        ('k_y_roll', 0.10, 0.80),
        ('k_roll_st', 0.10, 0.75),
        ('st_roll_relax', 0.15, 0.85),
        ('k_z_st_roll', 0.05, 0.20),
        ('k_z_st_wx', 0.01, 0.06),
        ('k_z_st_vy', 0.02, 0.14),
        ('h_clear', 0.018, 0.032),
        ('k_yaw', 0.01, 0.08),
        ('k_yaw_st', -0.02, 0.05),
        ('k_wz', 0.00, 0.04),
        ('push_z', 0.000, 0.008),
    ]
    cfg_file = SIM / 'best_walk_cfg.json'
    best_p = dict(DEFAULT_CFG)
    if '--resume' in sys.argv and cfg_file.exists():
        best_p.update(json.loads(cfg_file.read_text('utf8')))

    dur_opt = 20.0 if '--resume' in sys.argv else 12.0
    best_s, _, best_r = _eval_cand((best_p, dur_opt))
    print(f"START({dur_opt:.0f}s) sc={best_s:8.1f} | surv={best_r['survived_s']:.2f}s fell={best_r['fell']} steps={best_r['steps']} x={best_r['x_mm']:+.0f}mm y={best_r['y_mm']:+.0f}mm yaw={best_r['yaw_deg']:+.1f}deg cl=({best_r['med_clear_L_mm']:.1f},{best_r['med_clear_R_mm']:.1f}) scol={best_r['self_col_ms']} lim={best_r['limit_ms']}", flush=True)

    rng = np.random.default_rng(20261222)
    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        if best_r['fell'] and '--resume' not in sys.argv:
            grid = []
            for z_st in (-0.160, -0.166, -0.171):
                for p_d in (0.35, 0.40, 0.44):
                    for dx in (-0.038, -0.033, -0.028):
                        for ts in (0.23, 0.26):
                            c = dict(best_p, z_stance=z_st, pitch_des=p_d, dx_bias=dx, t_step=ts)
                            grid.append((c, dur_opt))
            for s, cand, r in pool.map(_eval_cand, grid):
                if s > best_s:
                    best_s, best_p, best_r = s, cand, r
                    cfg_file.write_text(json.dumps(best_p, indent=2), encoding='utf8')
                    print(f"[GRID] sc={best_s:8.1f} | surv={r['survived_s']:.2f}s fell={r['fell']} steps={r['steps']} x={r['x_mm']:+.0f}mm y={r['y_mm']:+.0f}mm yaw={r['yaw_deg']:+.1f}deg cl=({r['med_clear_L_mm']:.1f},{r['med_clear_R_mm']:.1f}) scol={r['self_col_ms']} lim={r['limit_ms']}", flush=True)

        n_gen = 5 if '--resume' in sys.argv else 8
        for gen in range(n_gen):
            frac = (0.045 if '--resume' in sys.argv else 0.09) * (0.76 ** gen)
            batch = []
            for _ in range(32):
                cand = dict(best_p)
                n_pick = 2 if gen < 3 else 1
                for idx in rng.choice(len(keys), size=n_pick, replace=False):
                    k, lo, hi = keys[idx]
                    cand[k] = float(np.clip(best_p[k] + rng.normal(0.0, frac * (hi - lo)), lo, hi))
                batch.append((cand, dur_opt))
            for s, cand, r in pool.map(_eval_cand, batch):
                if s > best_s:
                    best_s, best_p, best_r = s, cand, r
                    cfg_file.write_text(json.dumps(best_p, indent=2), encoding='utf8')
                    print(f"[G{gen}] sc={best_s:8.1f} | surv={r['survived_s']:.2f}s fell={r['fell']} steps={r['steps']} x={r['x_mm']:+.0f}mm y={r['y_mm']:+.0f}mm yaw={r['yaw_deg']:+.1f}deg cl=({r['med_clear_L_mm']:.1f},{r['med_clear_R_mm']:.1f}) scol={r['self_col_ms']} lim={r['limit_ms']} wR={max(r['peak_w_pct'][0],r['peak_w_pct'][3]):.0f}%", flush=True)

    cfg_file.write_text(json.dumps(best_p, indent=2), encoding='utf8')
    print('\nRecording best 12.0 s walk + checking 20.0 s endurance...', flush=True)
    res12 = run_walk(best_p, duration=12.0, record=True)
    res20 = run_walk(best_p, duration=20.0, record=False)
    print('12s:', json.dumps(res12, indent=2), flush=True)
    print(f"20s endurance: surv={res20['survived_s']:.2f}s fell={res20['fell']} steps={res20['steps']} x={res20['x_mm']:+.0f}mm y={res20['y_mm']:+.0f}mm yaw={res20['yaw_deg']:+.1f}deg scol={res20['self_col_ms']} lim={res20['limit_ms']}", flush=True)


if __name__ == '__main__':
    if '--par' in sys.argv:
        parallel_optimize()
    else:
        cfg_file = SIM / 'best_walk_cfg.json'
        p = json.loads(cfg_file.read_text('utf8')) if cfg_file.exists() else None
        res = run_walk(p, duration=12.0, record=True)
        print(json.dumps(res, indent=2))
