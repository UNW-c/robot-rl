"""Render split-view 1280x720 30fps MP4 walking video, mid-stride snapshots, and 6-panel diagnostics for V8_Bird_R2."""
import json
import logging
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SIM = HERE / 'simulation'
XML = SIM / 'v8_bird_r2.xml'
MOTOR = json.loads((SIM / 'motor_data.json').read_text('utf8'))
T_MAX = np.array(MOTOR['continuous_Nm'], float)
W_RATED = np.array(MOTOR['rated_rad_s'], float)


def render_video():
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    m.vis.headlight.ambient[:] = 0.45
    data = np.load(SIM / 'walk.npz')
    q_log, a_log = data['q'], data['a']

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)

    title_font = ImageFont.truetype('msyhbd.ttc', 22)
    text_font = ImageFont.truetype('msyh.ttc', 19)

    def make_frame(ren, i):
        a = a_log[i]
        d.qpos[:] = q_log[i]
        mj.mj_forward(m, d)
        im = Image.new('RGB', (1280, 720), '#122637')
        dr = ImageDraw.Draw(im)
        mint = '#65e7cb'
        amber = '#f6b352'

        views = [(-132, -13, 0.74), (-90, -5, 0.70) if a[0] < 6.0 else (180, -8, 0.70)]
        for j, (az, el, dist) in enumerate(views):
            cam.azimuth = az
            cam.elevation = el
            cam.distance = dist
            cam.lookat[:] = [a[1] * 0.001 + 0.01, a[2] * 0.001, 0.17]
            ren.update_scene(d, camera=cam)
            im.paste(Image.fromarray(ren.render()), (j * 640, 54))

        dr.line((640, 54, 640, 604), '#122637', 3)
        dr.line((0, 54, 1280, 54), '#27455e', 2)
        dr.line((0, 604, 1280, 604), '#27455e', 2)

        def label(x, y, s, color='white', bold=False):
            dr.text((x, y), s, fill=color, font=title_font if bold else text_font, anchor='lm')

        label(20, 27, 'V8_Bird_R2  /  一体化骨盆 · 快拆电子仓 · 双级真齿行星减速箱', mint, True)
        label(670, 27, 'MuJoCo  |  2.84 kg  |  无外力 1.0×', '#d7e6f2')
        label(1145, 27, f'{a[0]:5.2f} s', 'white', True)

        label(22, 638, f'前进  {a[1]:6.0f} mm     侧移  {a[2]:+5.1f} mm     航向  {a[6]:+5.1f}°     质心高  {a[3]:.0f} mm')
        label(22, 682, f'姿态  Roll {a[4]:+5.1f}°   Pitch {a[5]:+5.1f}°     触限 {int(a_log[:i+1, 31].sum())} ms     自碰 {int(a_log[:i+1, 32].sum())} ms')

        for j, (side, idx_cl, idx_fz) in enumerate([('左脚', 7, 9), ('右脚', 8, 10)]):
            cl = max(0.0, a[idx_cl])
            fz = a[idx_fz]
            col = mint if cl > 5.0 else (amber if fz > 18.0 else 'white')
            label(720, 638 + 44 * j, f'{side}   净空 {cl:5.1f} mm     承重 {fz:5.1f} N     Roll {a[13 + 3*j]:+5.1f}°', col, True)

        return im

    mp4_path = SIM / 'V8_Bird_R2_walk.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(str(mp4_path), fourcc, 30.0, (1280, 720))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 30.0, (1280, 720))
    assert writer.isOpened(), 'Failed to open VideoWriter'
    n_frames = 0
    try:
        with mj.Renderer(m, 550, 640) as ren:
            indices = np.arange(0, len(a_log), 1000.0 / 30.0).astype(int)
            for idx in indices:
                rgb = np.asarray(make_frame(ren, idx))
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                n_frames += 1
            win = slice(3000, min(5500, len(a_log)))
            best_i = 3000 + int(np.argmax(np.maximum(a_log[win, 7], a_log[win, 8])))
            make_frame(ren, best_i).save(SIM / 'V8_Bird_R2_snapshot.png')
            win2 = slice(7000, min(10000, len(a_log)))
            best_i2 = 7000 + int(np.argmax(np.maximum(a_log[win2, 7], a_log[win2, 8])))
            make_frame(ren, best_i2).save(SIM / 'V8_Bird_R2_snapshot_front.png')
    finally:
        writer.release()

    cap = cv2.VideoCapture(str(mp4_path))
    ok = sum(int(cap.read()[0]) for _ in range(n_frames))
    cap.release()
    assert ok == n_frames, f'Video decode check failed: {ok}/{n_frames}'
    logging.info('Verified %d frames in %s', n_frames, mp4_path)


def render_diagnostics():
    a = np.load(SIM / 'walk.npz')['a']
    t = a[:, 0]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), dpi=150)
    fig.suptitle('V8_Bird_R2 (2.84 kg, Reinforced + Real Gears + Decoupled Pod) — 12.0 s Unassisted Walk', fontsize=12.5, fontweight='bold')

    ax = axes[0, 0]
    ax.plot(t, a[:, 1] / 1000.0, label='Forward X (m)', color='#147D9D', lw=2)
    ax.plot(t, a[:, 2] / 1000.0, label='Lateral Y (m)', color='#E99030', lw=1.8)
    ax.set_ylabel('Position (m)')
    ax.set_title('CoM Trajectory (X Forward / Y Lateral)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)

    ax = axes[0, 1]
    ax.plot(t, a[:, 4], label='Roll (deg)', color='#E99030', lw=1.6)
    ax.plot(t, a[:, 5], label='Pitch (deg)', color='#147D9D', lw=1.6)
    ax.plot(t, a[:, 6], label='Yaw (deg)', color='#14856B', lw=1.4)
    ax.set_ylabel('Angle (deg)')
    ax.set_title('Torso Attitude (Roll / Pitch / Yaw)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8)

    ax = axes[1, 0]
    ax.plot(t, np.maximum(0.0, a[:, 7]), label='Left Foot (mm)', color='#147D9D', lw=1.4)
    ax.plot(t, np.maximum(0.0, a[:, 8]), label='Right Foot (mm)', color='#E99030', lw=1.4)
    ax.set_ylabel('Clearance (mm)')
    ax.set_title('Foot Ground Clearance')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

    ax = axes[1, 1]
    ax.plot(t, a[:, 9], label='Left Fz (N)', color='#147D9D', lw=1.3)
    ax.plot(t, a[:, 10], label='Right Fz (N)', color='#E99030', lw=1.3)
    ax.set_ylabel('Normal Force (N)')
    ax.set_title('Ground Reaction Force (Left / Right)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

    ax = axes[2, 0]
    for i, (lbl, col) in enumerate([('L_Roll', '#E99030'), ('L_Hip', '#147D9D'), ('L_Knee', '#14856B')]):
        ax.plot(t, np.abs(a[:, 19 + i]) / T_MAX[i] * 100.0, label=lbl, color=col, lw=1.1, alpha=0.85)
    ax.axhline(100.0, color='r', ls='--', lw=1, label='100% Continuous Limit')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('|Torque| (% cont)')
    ax.set_title('Left Leg Joint Torque Utilization')
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8, ncol=2)

    ax = axes[2, 1]
    for i, (lbl, col) in enumerate([('L_Roll', '#E99030'), ('L_Hip', '#147D9D'), ('L_Knee', '#14856B')]):
        ax.plot(t, np.abs(a[:, 25 + i]) / W_RATED[i] * 100.0, label=lbl, color=col, lw=1.1, alpha=0.85)
    ax.axhline(100.0, color='r', ls='--', lw=1, label='100% Rated Speed')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('|Speed| (% rated)')
    ax.set_title('Left Leg Joint Speed Utilization')
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = SIM / 'V8_Bird_R2_diagnostics.png'
    fig.savefig(out)
    plt.close(fig)
    logging.info('Saved %s', out)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    render_video()
    render_diagnostics()
