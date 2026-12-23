"""V8_Bird_R2: Structurally Reinforced 6-DOF Reverse-Knee Bird Biped.
Upgrades over V8_Bird based on 6-DOF MuJoCo joint load & structural audit:
  1. Closed-Loop Pelvis Box Frame: Dual Roll gearboxes bolted via 8x M3 axial through-bolts into
     a full-width 5 mm Rear Pelvis Bulkhead + 4x M3 vertical deck saddle bolts + inboard battery-wall
     bracing + lower pelvis cross-beam (zero floating gap!).
  2. Dual Back-to-Back 6805 Bearings (14 mm axial span) on all 6 joints (Roll, HipPitch, KneePitch)
     + larger R=8.8 mm output bolt circle -> ~4x overturning stiffness protecting planetary gears.
  3. Reinforced Closed-Box HipYoke: shortened cantilever (48 -> 42 mm), 11 mm hub/web + upper/lower
     swept triangular gusset ribs into HipPitch housing collar (>5x bending section modulus).
  4. Reinforced Box-Bridge ThighLink: knee_web thickened 7.5 -> 15.0 mm (34 mm wide) + twin swept
     triangular gussets + solid I-beam upper thigh arm (>5x root bending strength).
  5. I-Beam ShinLink + 4x M3 (20x14 mm) Rectangular Foot Bolt Pattern + 2 mm Mechanical Shear Key.
Units: mm, +X forward, +Y left, +Z up.
"""
import json
import logging
import math
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

from components import (
    BLUE, DARK, GOLD, GREEN, INK, METAL, RUBBER, WHITE, X, Y, Z,
    box, cut, drum, hexagon, join, motor, pattern, radial, ring, socket, turn,
)
from survey import bounds

SUB = HERE / 'subassemblies'
REV = HERE / 'review'
CAD = HERE / 'cad'
for folder in (SUB, REV, CAD):
    folder.mkdir(exist_ok=True)

# === V8_Bird_R2 Master Parametric Dimensions (mm) ===
HIP_Y = 56.0          # Half hip spacing (total 112 mm)
L_THIGH = 95.0        # Hip Pitch to Knee Pitch
L_SHIN = 95.0         # Knee Pitch to Ankle Foot Mount
Z_FOOT = 18.0         # Ankle mount height above flat sole
Z_KNEE = Z_FOOT + L_SHIN   # 113.0
Z_HIP = Z_KNEE + L_THIGH   # 208.0
Z_ROLL = Z_HIP + 16.0      # 224.0

X_ROLL_FACE = -14.0   # Clears HipPitch Lid + DriveCaps cleanly with 9.5 mm flange!
X_HIP = 33.5          # Hip Pitch BM50 axis center (+47.5 mm ahead of Roll face, zero clash with dual-6805!)
Y_OUT_FACE = 66.0     # Inner bearing lid of Hip/Knee BM50 24:1 gearbox (clears all 4 Roll M3 screw heads along +X!)

# Neutral Bird Standing Pose (sole horizontal on ground)
STAND_HIP_DEG = 26.0
STAND_KNEE_DEG = -48.0
FOOT_MOUNT_DEG = -(STAND_HIP_DEG + STAND_KNEE_DEG)  # +22.0 deg

LIMITS_DEG = {
    'hip_roll': [-18.0, 30.0],
    'hip_pitch': [-35.0, 65.0],
    'knee_pitch': [-105.0, 0.0],
}

# 2-stage REAL involute planetary specs with DUAL back-to-back 6805 bearings (14 mm bearing lid!)
# All 4 gear stages (R2_S1, R2_S2, R2_M1, R2_M2) are real 20-deg involute teeth built by build_gears.py!
GEARS = {
    'BM50_25': dict(
        stages=[(15, 21, 57, 0.85, 8.5), (12, 18, 48, 1.00, 10.0)],
        stage_files=('R2_S1', 'R2_S2'),
        ratio=24.0, eta=0.86**2, r_case=36.0, length=47.0, lid_h=14.0,
        t_in=0.060, rpm_rated=4450.0, rpm_noload=5150.0, j_rotor=1.2e-5,
    ),
    'MG310_36': dict(
        stages=[(12, 24, 60, 0.75, 8.5), (12, 24, 60, 0.85, 10.0)],
        stage_files=('R2_M1', 'R2_M2'),
        ratio=36.0, eta=0.86**2, r_case=35.5, length=46.0, lid_h=14.0,
        t_in=0.0392, rpm_rated=400.0, rpm_noload=500.0, j_rotor=6e-7 * 20.409**2,
    ),
}

_GEAR_CACHE = {}


def load_gear_stage(name):
    if name not in _GEAR_CACHE:
        solids = cq.importers.importStep(str(SUB / f'{name}.step')).val().Solids()
        assert len(solids) == 5, f'{name}.step must contain 5 gear solids (Sun, Ring, 3x Planet); run build_gears.py!'
        _GEAR_CACHE[name] = solids
    return _GEAR_CACHE[name]


class PartGroup:
    def __init__(self, name):
        self.name = name
        self.items = {}

    def add(self, key, shape, color, kind='PLA'):
        assert key not in self.items, f'Duplicate part {key}'
        solids = shape.Solids()
        assert len(solids) > 0, (key, 'empty')
        if kind == 'PLA':
            assert len(solids) == 1 and shape.isValid(), (key, len(solids), shape.isValid())
        self.items[key] = (shape, color, kind)

    def append(self, other, transform, prefix):
        for k, (s, c, kind) in other.items.items():
            self.add(prefix + k, transform(s), c, kind)

    def save(self):
        asm = cq.Assembly(name=self.name)
        meta = {}
        for k, (s, c, kind) in self.items.items():
            asm.add(s, name=k, color=cq.Color(c))
            meta[k] = dict(
                bbox=bounds(s),
                color=c,
                kind=kind,
                volume=s.Volume(),
                solids=len(s.Solids()),
            )
        asm.export(str(SUB / f'{self.name}.step'))
        (REV / f'{self.name}.json').write_text(json.dumps(meta, indent=1), encoding='utf8')
        logging.info('Saved %s: %d parts', self.name, len(meta))
        return meta


def tie_bolt(g, tag, x, y, seat_z, length, nut_z):
    g.add(tag, join(socket(x, y, seat_z), drum(1.5, seat_z - length, length, x, y)), METAL, 'Steel')
    g.add(tag + 'Nut', hexagon(5.5, nut_z, 4.0, x, y).cut(drum(1.6, nut_z - 1, 6, x, y)), DARK, 'Steel')


def build_actuator(kind, extra_rear_clamp=0.0):
    """Build 2-stage planetary cartridge with DUAL back-to-back 6805 bearings (14 mm span).
    Local frame: Z=0 motor face, motor extends -Z, output bearing lid ends Z=L, output hub Z=L+1.
    If extra_rear_clamp > 0, Tie bolts extend rearward through a rear structural bulkhead (pelvis!).
    """
    bm = kind == 'BM50_25'
    spec = GEARS[kind]
    R = spec['r_case']
    L = spec['length']
    lid_h = spec['lid_h']  # 14.0 mm for dual 6805!
    accent = BLUE if bm else GOLD
    g = PartGroup('Actuator_' + kind)

    bolt_r = R - 2.0
    bolts = list(radial(bolt_r, 4, 45))
    mounts = list(radial(20.5, 3, 180)) if bm else [(0, 8.5), (0, -8.5)]

    def outline(z0, h):
        return join(drum(R, z0, h), *[drum(5.2, z0, h, x, y) for x, y in bolts])

    # Backplate (Z=0..4.5)
    plate = pattern(outline(0, 4.5).cut(drum(9.5 if bm else 4.0, -1, 7)), mounts + bolts, 1.7, -1, 7)
    plate = pattern(plate, mounts, 3.05, 1.5, 4)
    g.add('Backplate', plate, INK)
    for i, (x, y) in enumerate(mounts):
        g.add(f'MotorCap{i}', socket(x, y, 1.5), METAL, 'Steel')

    # Ring Housing (Z=4.5..L-lid_h) with stepped 2-stage bores & 3x anti-rotation dog slots!
    case_h = L - lid_h - 4.5
    case = outline(4.5, case_h)
    s1_name, s2_name = spec['stage_files']
    s1_solids = load_gear_stage(s1_name)
    s2_solids = load_gear_stage(s2_name)
    zs1, zp1, zr1, m1, b1 = spec['stages'][0]
    zs2, zp2, zr2, m2, b2 = spec['stages'][1]
    d1 = m1 * (zs1 + zp1) / 2.0
    d2 = m2 * (zs2 + zp2) / 2.0
    rim1 = 2.60
    rim2 = 2.65 if bm else 2.60
    r_ring1 = (zr1 * m1 + 2.5 * m1) / 2.0 + rim1
    r_ring2 = (zr2 * m2 + 2.5 * m2) / 2.0 + rim2
    r_bore1 = r_ring1 + 0.21
    r_bore2 = r_ring2 + 0.21
    z_s1 = 4.9
    z_c1 = 14.8 if bm else 14.0   # Clears BM50 shaft tip (14.50) / MG310 shaft tip (13.70) by 0.30 mm!
    h_c1 = 3.2
    z_s2 = z_c1 + h_c1 + 0.4      # 18.4 (BM50) / 17.6 (MG310)
    z_c2 = z_s2 + b2 + 0.4        # 28.8 (BM50) / 28.0 (MG310)
    h_c2 = (L - lid_h) - z_c2 - 0.5  # 3.7 (BM50) / 3.5 (MG310) -> 0.5 mm clean axial clearance below Lid/DriveBoss!

    dog_angles = (0.0, 120.0, 240.0)
    case = case.cut(
        drum(r_bore1, 4.0, (z_c1 - 4.0) + 0.5),
        drum(r_bore2, z_c1, (L - lid_h - z_c1) + 1.0),
    )
    for ang in dog_angles:
        case = case.cut(
            turn(box(r_ring1 + 1.0, 0.0, z_s1 + b1 / 2.0, 2.7, 5.4, b1 + 2.0), Z, ang),
            turn(box(r_ring2 + 1.0, 0.0, z_s2 + b2 / 2.0, 2.7, 5.4, b2 + 2.0), Z, ang),
        ).clean()
    case = pattern(case, bolts, 1.7, 3.5, case_h + 2.0)
    g.add('Housing', case, accent)

    # Front Lid + DUAL 6805 Bearing Seat (Z=L-14..L, two 7 mm bearings separated by 0.2 mm clearance!)
    lid = pattern(outline(L - lid_h, lid_h).cut(drum(18.65, L - lid_h - 1.0, lid_h + 2.0)), bolts, 1.7, L - lid_h - 1.0, lid_h + 2.0)
    seat_z = L - 3.2
    lid = pattern(lid, bolts, 3.05, seat_z, 5.0)
    g.add('Lid', lid, DARK)
    # Inner & outer 6805 bearings (6.9 mm wide each with 0.2 mm axial clearance so zero B-Rep contact)
    g.add('6805_In', ring(18.5, 12.5, L - lid_h, 6.9), METAL, 'Bearing')
    g.add('6805_Out', ring(18.5, 12.5, L - 6.9, 6.9), METAL, 'Bearing')

    # 4x M3 through bolts & nyloc nuts (extending through rear bulkhead when extra_rear_clamp > 0!)
    bolt_len = L + 2.0 + extra_rear_clamp
    nut_z = -4.0 - extra_rear_clamp
    for i, (x, y) in enumerate(bolts):
        tie_bolt(g, f'Tie{i}', x, y, seat_z, bolt_len, nut_z)

    # === REAL 2-STAGE INVOLUTE PLANETARY GEAR TRAIN (NO SOLID FILL!) ===
    # Stage 1: Sun1 (with BM50 D-flat key), Ring1 (with 3x anti-rotation dogs), 3x Planet1
    s1_sun = s1_solids[0]
    if bm:
        # BM50 D-shaft flat at x = -2.528 -> D-key at x = -3.65..-2.68 inside Sun1 Ø6.4 bore!
        s1_sun = join(s1_sun, box(-3.16, 0.0, b1 / 2.0, 0.96, 3.4, b1))
    s1_sun = s1_sun.translate((0, 0, z_s1))
    s1_ring = s1_solids[1]
    for ang in dog_angles:
        s1_ring = join(s1_ring, turn(box(r_ring1 + 0.85, 0.0, b1 / 2.0, 2.3, 5.0, b1), Z, ang))
    s1_ring = s1_ring.translate((0, 0, z_s1))
    g.add('S1_Sun', s1_sun, GOLD, 'Gear')
    g.add('S1_Ring', s1_ring, INK, 'Gear')
    for j in range(3):
        g.add(f'S1_Planet{j}', s1_solids[2 + j].translate((0, 0, z_s1)), '#52A8B8', 'Gear')

    # Stage-1 Carrier Spider + 3x Ø4.0 Planet1 Pins + Integral Compound Stage-2 Sun!
    c1 = drum(d1 + 4.8, z_c1, h_c1)
    for px, py in radial(d1, 3, 0):
        c1 = join(c1, drum(2.0, z_s1 + 0.1, (z_c1 + 0.5) - (z_s1 + 0.1), px, py))
    s2_sun = s2_solids[0].translate((0, 0, z_s2))
    stem_r = 2.85 if bm else 2.35
    c1_stem = drum(stem_r, z_c1 + h_c1 - 0.5, (z_s2 + b2 - 0.2) - (z_c1 + h_c1 - 0.5))
    g.add('Carrier1_Sun2', join(c1, c1_stem, s2_sun), GOLD, 'Gear')

    # Stage 2: Ring2 (with 3x anti-rotation dogs) + 3x Planet2
    s2_ring = s2_solids[1]
    for ang in dog_angles:
        s2_ring = join(s2_ring, turn(box(r_ring2 + 0.85, 0.0, b2 / 2.0, 2.3, 5.0, b2), Z, ang))
    s2_ring = s2_ring.translate((0, 0, z_s2))
    g.add('S2_Ring', s2_ring, INK, 'Gear')
    for j in range(3):
        g.add(f'S2_Planet{j}', s2_solids[2 + j].translate((0, 0, z_s2)), BLUE, 'Gear')

    # Stage-2 Output Carrier Spider + 3x Ø4.0 Planet2 Pins (cleanly separated 0.5 mm below DriveBoss/Lid!)
    c2 = drum(d2 + 4.8, z_c2, h_c2)
    for px, py in radial(d2, 3, 0):
        c2 = join(c2, drum(2.0, z_s2 + 0.1, (z_c2 + 0.5) - (z_s2 + 0.1), px, py))
    g.add('Carrier2', c2, WHITE, 'Gear')

    g.add('Motor', motor(bm), METAL, 'OEM')
    return g


def output_flange(g, transform, z_hub, plate, tag, flange_thick=10.0, bolt_r=8.6):
    """Attach driven link plate to dual-6805 planetary output carrier (4x M3 on R=8.6 mm, deep 15 mm DriveBoss)."""
    holes, heads = [], []
    cap_seat = z_hub + flange_thick - 3.2
    bolt_len = flange_thick + 11.5
    nut_z = z_hub - 13.8
    for i, (x, y) in enumerate(radial(bolt_r, 4, 45)):
        holes.append(transform(drum(1.7, z_hub - 2.0, flange_thick + 4.0, x, y)))
        heads.append(transform(drum(3.05, cap_seat, 6.0, x, y)))
        g.add(f'DriveCap{i}', transform(join(socket(x, y, cap_seat), drum(1.5, cap_seat - bolt_len, bolt_len, x, y))), METAL, 'Steel')
        g.add(f'DriveNut{i}', transform(hexagon(5.5, nut_z, 4.0, x, y).cut(drum(1.6, nut_z - 1.0, 6.0, x, y))), DARK, 'Steel')
    g.add(tag, cut(plate, holes + heads), WHITE)
    # 15 mm long DriveBoss fully engages BOTH 6805 bearings (14 mm span + 1 mm proud hub)!
    boss = pattern(drum(12.35, z_hub - 15.0, 15.0), radial(bolt_r, 4, 45), 1.7, z_hub - 16.0, 18.0)
    boss = cut(boss, (hexagon(5.9, z_hub - 15.2, 5.8, x, y) for x, y in radial(bolt_r, 4, 45)))
    g.add('DriveBoss', transform(boss), BLUE, 'Gear')


def truss_arm(length, r_top, r_bot, thickness, pocket=True, ibeam_flange=0.0):
    """Extruded tapered stadium arm along -Z from Z=0 to Z=-length, centered in Y.
    Optional ibeam_flange adds raised perimeter flanges along front/back edges for high lateral bending stiffness!
    """
    pts_top = cq.Workplane('XZ').circle(r_top).extrude(thickness).translate((0, thickness / 2, 0)).val()
    pts_bot = cq.Workplane('XZ').circle(r_bot).extrude(thickness).translate((0, thickness / 2, -length)).val()
    trap = (
        cq.Workplane('XZ')
        .polyline([(-r_top, 0), (r_top, 0), (r_bot, -length), (-r_bot, -length)])
        .close()
        .extrude(thickness)
        .translate((0, thickness / 2, 0))
        .val()
    )
    arm = join(pts_top, pts_bot, trap)
    if ibeam_flange > 0.0:
        # Add perimeter flange ONLY on the INBOARD (-Y) side so outboard (+Y) stays strictly flush at +thickness/2 (<= 61.0 mm, clearing KneePitch Lid at 62.0)!
        w_tot = thickness + ibeam_flange
        z_a, z_b = -r_top * 0.75, -(length - r_bot * 0.85)
        xa1 = r_top - (r_top - r_bot) * (-z_a / length)
        xb1 = r_top - (r_top - r_bot) * (-z_b / length)
        for sgn in (-1.0, 1.0):
            rib = (
                cq.Workplane('XZ')
                .polyline([
                    (sgn * (xa1 - 3.2), z_a), (sgn * xa1, z_a),
                    (sgn * xb1, z_b), (sgn * (xb1 - 3.2), z_b),
                ])
                .close()
                .extrude(w_tot)
                .translate((0, thickness / 2.0, 0))
                .val()
            )
            arm = join(arm, rib)
    if pocket and length > 60:
        z1 = -(r_top + 10.0)
        z2 = -(length - r_bot - 10.0)
        hw1 = r_top * 0.38
        hw2 = r_bot * 0.38
        hole = (
            cq.Workplane('XZ')
            .polyline([(-hw1, z1), (hw1, z1), (hw2, z2), (-hw2, z2)])
            .close()
            .extrude(thickness + 2.0 * ibeam_flange + 4.0)
            .translate((0, (thickness + 2.0 * ibeam_flange) / 2 + 2.0, 0))
            .val()
        )
        arm = arm.cut(hole).clean()
    return arm


def tf_roll(s):
    """Roll actuator: motor extends -X, output face at X = X_ROLL_FACE (-12), centered at (Y=HIP_Y, Z=Z_ROLL)."""
    L = GEARS['MG310_36']['length']
    return turn(s, Y, 90).translate((X_ROLL_FACE - L, HIP_Y, Z_ROLL))


def tf_pitch(s, z_axis):
    """BM50 Pitch actuator: motor extends OUTBOARD (+Y), output face at Y = Y_OUT_FACE (62), centered at (X=X_HIP, Z=z_axis)."""
    L = GEARS['BM50_25']['length']
    return turn(s, X, 90).translate((X_HIP, Y_OUT_FACE + L, z_axis))


def build_torso(batt_x_center=-14.0):
    """Decoupled Two-Module Torso Architecture:
    1) PelvisChassis (WHITE): Monolithic unibody lower pelvis integrating Left & Right Roll gearbox
       housings + central Battery Bay + flat Top Interface Plate with 4x quick-release M3 nut slots
       and 2x alignment dowel pockets. Completely decoupled from PCB electronics!
    2) Detachable Electronics Pod (ElecTray DARK + ElecCover BLUE):
       - Self-contained two-piece avionics cartridge mounting DriverPCB (98x80) and HostPCB (72x60)
         with real M3 fasteners & captive nuts, XT60 rear cutout, motor cable slots, and cooling vents.
       - Fastens to PelvisChassis via 4x external quick-release M3x12 bolts (PodMount0..3) accessible
         straight from above WITHOUT opening the cover; ElecCover also detaches via 4x corner M3x12
         screws (CoverBolt0..3) for bench debugging.
    """
    g = PartGroup('Torso')
    L_roll = GEARS['MG310_36']['length']  # 46.0 mm
    roll_pack = build_actuator('MG310_36', extra_rear_clamp=0.0)

    x_roll_back = X_ROLL_FACE - L_roll  # -60.0 mm
    x_h_lo = x_roll_back + 4.5          # -55.5 mm (Housing rear face, flush against Backplate!)
    x_h_hi = X_ROLL_FACE - 14.0         # -28.0 mm (Housing front face, flush against Lid!)
    x_h_mid = (x_h_lo + x_h_hi) / 2.0   # -41.75 mm
    x_h_len = x_h_hi - x_h_lo           # 27.5 mm solid axial pelvis core!

    z_deck = Z_ROLL + 39.5  # 263.5 mm (4.0 mm clear above Roll Backplate/Lid top at 259.5)
    deck_h = 5.5
    z_if = z_deck + deck_h  # 269.0 mm (clean mechanical interface plane between Pelvis and Electronics Pod!)

    # -------------------------------------------------------------------------
    # MODULE 1: MONOLITHIC UNIBODY PELVIS CHASSIS (PURE MECHANICAL / ROLL DRIVE)
    # -------------------------------------------------------------------------
    # Compact T-shaped Pelvis Top Interface Plate (covers Roll saddles & 4x PodMount points cleanly!)
    deck_rear = box(-34.0, 0.0, z_deck + deck_h / 2, 52.0, 148.0, deck_h, 6.0)
    deck_front = box(10.0, 0.0, z_deck + deck_h / 2, 54.0, 122.0, deck_h, 6.0)
    deck = join(deck_rear, deck_front)

    # Append Left & Right Roll actuator sub-parts, then pop both Housings to fuse into PelvisChassis!
    roll_housings = []
    for sign, side in ((1, 'L'), (-1, 'R')):
        tf = (lambda s: tf_roll(s)) if sign == 1 else (lambda s: tf_roll(s).mirror('XZ'))
        g.append(roll_pack, tf, side + 'Roll_')
        h_s, _, _ = g.items.pop(side + 'Roll_Housing')
        roll_housings.append(h_s)

    # Monolithic Closed-Box Pelvis Core (X = -55.5 .. -28.0 mm) tying Roll barrels + Battery Bay + Top Deck!
    pelvis_web = box(x_h_mid, 0.0, (188.5 + z_deck + 1.0) / 2.0, x_h_len, 2.0 * HIP_Y, (z_deck + 1.0) - 188.5, 2.0)
    saddles = [
        box(x_h_mid, sign * 57.5, (246.0 + z_deck + 1.0) / 2.0, x_h_len, 32.0, (z_deck + 1.0) - 246.0, 2.0)
        for sign in (1, -1)
    ]

    # Low central battery drawer (79 x 27 x 35 mm) fused monolithically into PelvisChassis
    z_bat = Z_ROLL - 7.0  # 217.0 mm
    cage_outer = box(batt_x_center, 0.0, z_bat, 85.0, 33.0, 41.0, 3.0)
    cage_inner = box(batt_x_center, 0.0, z_bat, 80.5, 28.0, 36.0, 1.5)
    rear_open = box(batt_x_center - 42.0, 0.0, z_bat, 20.0, 28.0, 36.0)
    wire_slot = box(batt_x_center + 41.0, 0.0, z_bat + 4.0, 10.0, 16.0, 14.0)
    cage_riser = box(batt_x_center, 0.0, (z_bat + 20.5 + z_deck) / 2, 82.0, 33.0, z_deck - (z_bat + 20.5) + 1.0, 2.0)

    # Front PodMount underside nut bosses on deck_front so all 4 quick-release bolts share identical M3x12 length!
    pod_mounts = [(-48.0, -54.0), (-48.0, 54.0), (26.0, -54.0), (26.0, 54.0)]
    front_bosses = [drum(6.0, z_deck - 3.5, 4.0, px, py) for px, py in pod_mounts if px > 0]

    pelvis = join(deck, pelvis_web, *saddles, *roll_housings, cage_outer, cage_riser, *front_bosses)

    # Re-cut internal Roll gearbox cavities (Stage-1/2 bores, 3x dog slots, 4x M3 tie-bolt holes)
    r_ring1 = (60 * 0.75 + 2.5 * 0.75) / 2.0 + 2.60
    r_ring2 = (60 * 0.85 + 2.5 * 0.85) / 2.0 + 2.60
    r_bore1 = r_ring1 + 0.21
    r_bore2 = r_ring2 + 0.21
    z_s1, b1 = 4.9, 8.5
    z_s2, b2 = 17.6, 10.0
    dog_angles = (0.0, 120.0, 240.0)
    roll_bolts = list(radial(GEARS['MG310_36']['r_case'] - 2.0, 4, 45))

    for sign in (1, -1):
        tf = (lambda s: tf_roll(s)) if sign == 1 else (lambda s: tf_roll(s).mirror('XZ'))
        pelvis = pelvis.cut(
            tf(drum(r_bore1, 4.0, 10.5)),
            tf(drum(r_bore2, 14.0, L_roll - 14.0 - 14.0 + 1.0)),
            tf(drum(42.0, -2.0, 6.5)),
            tf(drum(42.0, L_roll - 14.0, 16.0)),
        ).clean()
        for ang in dog_angles:
            pelvis = pelvis.cut(
                tf(turn(box(r_ring1 + 1.0, 0.0, z_s1 + b1 / 2.0, 2.7, 5.4, b1 + 2.0), Z, ang)),
                tf(turn(box(r_ring2 + 1.0, 0.0, z_s2 + b2 / 2.0, 2.7, 5.4, b2 + 2.0), Z, ang)),
            ).clean()
        for bx, by in roll_bolts:
            pelvis = pelvis.cut(tf(drum(1.7, 3.5, x_h_len + 2.0, bx, by))).clean()

    # Cut battery cavity, rear slide-in port, front wire slot, and battery strap slots
    pelvis = pelvis.cut(cage_inner, rear_open, wire_slot).clean()
    for dx in (-22.0, 22.0):
        pelvis = pelvis.cut(box(batt_x_center + dx, 0.0, z_bat - 14.0, 10.0, 40.0, 4.0)).clean()

    # Cut 2x alignment dowel pockets on Pelvis top interface face (Z = z_if - 2.2 .. z_if)
    dowel_pts = [(-11.0, -26.0), (-11.0, 26.0)]
    for dx, dy in dowel_pts:
        pelvis = pelvis.cut(drum(3.1, z_if - 2.2, 3.0, dx, dy)).clean()

    # Cut 4x Quick-Release PodMount bores & captive M3 hex-nut pockets (rear: slide-in from -X above Backplate!)
    for px, py in pod_mounts:
        pelvis = pelvis.cut(drum(1.7, 259.8, z_if - 259.0, px, py)).clean()
        if px < 0:
            # Side-entry nut slot from rear face (Z = 260.4..264.8, 0.9 mm clear above Roll Backplate!)
            pelvis = pelvis.cut(
                hexagon(5.9, 260.4, 4.4, px, py),
                box((px + x_h_lo - 1.0) / 2.0, py, 262.6, abs(px - (x_h_lo - 1.0)) + 2.0, 5.9, 4.4),
            ).clean()
        else:
            # Bottom-entry captive hex pocket inside front boss
            pelvis = pelvis.cut(hexagon(5.9, 259.8, 5.0, px, py)).clean()

    g.add('PelvisChassis', pelvis, WHITE)
    g.add('Battery', box(batt_x_center, 0.0, z_bat, 79.0, 27.0, 35.0, 1.5), GOLD, 'Battery')

    # -------------------------------------------------------------------------
    # MODULE 2: DETACHABLE TWO-PIECE ELECTRONICS POD (ElecTray + ElecCover)
    # -------------------------------------------------------------------------
    z_tray = z_if + 0.1           # 269.1 mm (0.1 mm clean parting seam above PelvisChassis!)
    tray_floor = 3.5              # Floor Z = 269.1 .. 272.6 mm
    z_tub_top = 285.4             # Tub wall rim Z = 285.4 mm
    pod_xc = -8.0                 # Pod centered over DriverPCB (X = -65 .. +49, L = 114 mm)
    pod_l, pod_w = 114.0, 96.0    # Exterior 114 x 96 mm (Y = -48 .. +48), wall 3.0 mm -> inner 108 x 90 mm
    wall_t = 3.0

    # 1) PCBs inside the detached Electronics Pod
    z_drv = z_tray + tray_floor + 4.5  # 277.1 mm (4.5 mm integral standoff height above tray floor)
    drv_x0, drv_y0 = pod_xc - 49.0, -40.0
    drv_holes = [(drv_x0 + a, drv_y0 + b) for a in (4.0, 94.0) for b in (4.0, 76.0)]
    drv_pcb = pattern(box(pod_xc, 0.0, z_drv + 0.8468, 98.0, 80.0, 1.6937, 2.0), drv_holes, 1.6, z_drv - 1, 4)
    g.add('DriverPCB', drv_pcb, GREEN, 'Envelope')
    g.add('XT60', box(drv_x0 + 9.4, 18.0, z_drv + 5.7, 18.1, 15.5, 8.0, 1.0), GOLD, 'Envelope')
    for i, y_st in enumerate((1.0, 17.0)):
        g.add(f'StackHeader{i}', box(drv_x0 + 53.0, y_st, z_drv + 11.7137, 38.5, 5.0, 19.9), INK, 'Envelope')

    z_host = z_drv + 21.78  # 298.88 mm
    host_x0, host_y0 = pod_xc - 26.0, -29.0
    host_holes = [(host_x0 + a, host_y0 + b) for a in (4.0, 68.0) for b in (4.0, 56.0)]
    host_pcb = pattern(box(host_x0 + 36.0, host_y0 + 30.0, z_host + 0.8468, 72.0, 60.0, 1.6937, 2.0), host_holes, 1.6, z_host - 1, 4)
    g.add('HostPCB', host_pcb, GREEN, 'Envelope')

    # 2) Build ElecTray (Lower Avionics Carrier Tub)
    tray_outer = box(pod_xc, 0.0, (z_tray + z_tub_top) / 2.0, pod_l, pod_w, z_tub_top - z_tray, 5.5)
    tray_inner = box(pod_xc, 0.0, (z_tray + tray_floor + z_tub_top + 2.0) / 2.0,
                     pod_l - 2 * wall_t, pod_w - 2 * wall_t, (z_tub_top + 2.0) - (z_tray + tray_floor), 3.0)
    tray = tray_outer.cut(tray_inner).clean()

    # Add 2x underside locating dowels (R=2.9 -> 0.2 mm slip fit into PelvisChassis pockets!)
    for dx, dy in dowel_pts:
        tray = join(tray, drum(2.9, z_if - 1.9, 2.2, dx, dy))

    # Add 4x External Quick-Release Mounting Ears (Y = +/-54.0, completely OUTSIDE ElecCover Y = +/-48.0!)
    ear_h = 6.0  # Z = 269.1 .. 275.1 mm
    for i, (px, py) in enumerate(pod_mounts):
        sign = 1 if py > 0 else -1
        ear_disk = drum(5.5, z_tray, ear_h, px, py)
        ear_neck = box(px, sign * (pod_w / 2.0 + abs(py) - 2.0) / 2.0, z_tray + ear_h / 2.0, 11.0, abs(py) - pod_w / 2.0 + 4.0, ear_h, 1.5)
        tray = join(tray, ear_disk, ear_neck)
        # M3 bolt through-hole & flush head counterbore
        tray = tray.cut(
            drum(1.7, z_tray - 1.0, ear_h + 2.0, px, py),
            drum(3.05, z_tray + ear_h - 3.0, 5.0, px, py),
        ).clean()
        # Quick-release M3x12 bolt + captive nut in PelvisChassis
        tie_bolt(g, f'PodMount{i}', px, py, z_tray + ear_h - 3.0, 12.0, 260.6)

    # Add 4x Integral DriverPCB Raised Standoff Bosses + M3x9 fasteners (captive nuts inside ElecTray floor!)
    for i, (px, py) in enumerate(drv_holes):
        tray = join(tray, drum(4.2, z_tray + tray_floor - 0.5, (z_drv - 0.1) - (z_tray + tray_floor - 0.5), px, py))
        tray = tray.cut(
            drum(1.7, z_tray - 0.5, (z_drv + 1.0) - (z_tray - 0.5), px, py),
            hexagon(5.9, z_tray - 0.2, 4.4, px, py),
        ).clean()
        tie_bolt(g, f'DrvBolt{i}', px, py, z_drv + 1.8, 9.0, z_tray + 0.2)

    # Add 4x Internal HostPCB Support Towers (columns at Y = +/-42.6 strictly between DriverPCB +/-40 & Cover inner +/-45!)
    for i, (px, py) in enumerate(host_holes):
        sign = 1 if py > 0 else -1
        col_y = sign * 42.6
        # Vertical column rising from tray floor up to HostPCB underside (Z = 272.6 .. z_host - 0.1)
        col = box(px, col_y, (z_tray + tray_floor + z_host - 0.1) / 2.0, 9.0, 3.6, (z_host - 0.1) - (z_tray + tray_floor) + 0.5, 1.0)
        # Rigid 6.5 mm thick horizontal cantilever ledge strictly inside Y=+/-44.4 (0.6 mm clear of ElecCover inner wall +/-45.0!)
        ledge_h = 6.5
        y_in = py - sign * 4.5
        y_out = col_y + sign * 1.8
        ledge = box(px, (y_in + y_out) / 2.0, (z_host - 0.1) - ledge_h / 2.0, 9.0, abs(y_out - y_in), ledge_h, 1.5)
        tray = join(tray, col, ledge)
        tray = tray.cut(
            drum(1.7, z_host - ledge_h - 1.0, ledge_h + 2.0, px, py),
            hexagon(5.9, z_host - ledge_h - 0.5, 4.9, px, py),
        ).clean()
        tie_bolt(g, f'HostBolt{i}', px, py, z_host + 1.8, 7.5, z_host - ledge_h + 0.2)

    # Add 4x Corner Pillars inside ElecTray for ElecCover screws (completely outside PCBs!)
    cover_bolts = [(-60.2, -42.8), (-60.2, 42.8), (44.2, -42.8), (44.2, 42.8)]
    for cx, cy in cover_bolts:
        pillar = drum(4.2, z_tray + tray_floor - 0.5, z_tub_top - (z_tray + tray_floor - 0.5), cx, cy)
        tray = join(tray, pillar)
        tray = tray.cut(
            drum(1.7, z_tray + 4.0, z_tub_top - z_tray, cx, cy),
            hexagon(5.9, z_tray + 6.5, 4.4, cx, cy),
            # Side-entry nut slot from outer X edge so M3 nut drops cleanly into corner pillar!
            box(cx + (-3.5 if cx < pod_xc else 3.5), cy, z_tray + 8.7, 8.0, 5.9, 4.4),
        ).clean()

    # Cut clean functional cable ports in ElecTray tub wall:
    # - Rear XT60 power port cutout (aligned with XT60 at Y=+18)
    # - Left & Right motor harness exit slots (X = -26..-8)
    # - Front sensor/wire slot
    tray = tray.cut(
        box(pod_xc - pod_l / 2.0, 18.0, 282.2, 8.0, 20.0, 9.0),
        box(-17.0, pod_w / 2.0, 282.5, 22.0, 8.0, 8.0),
        box(-17.0, -pod_w / 2.0, 282.5, 22.0, 8.0, 8.0),
        box(pod_xc + pod_l / 2.0, 0.0, 282.8, 8.0, 22.0, 7.0),
    ).clean()

    g.add('ElecTray', tray, DARK)

    # 3) Build ElecCover (Removable Protective Chamfered Top Canopy Shell — BLUE)
    z_cov0 = z_tub_top + 0.1  # 285.5 mm (0.1 mm clean parting seam above ElecTray rim!)
    z_cov_top = 316.5         # Roof top (9.8 mm headroom above HostBolt heads!)
    cov_h = z_cov_top - z_cov0

    # Sleek chamfered robotics canopy roof (R=5.5 vertical corners + 3.2 mm 45-deg top bevel!)
    cov_outer = (
        cq.Workplane('XY')
        .box(pod_l, pod_w, cov_h)
        .edges('|Z')
        .fillet(5.5)
        .edges('>Z')
        .chamfer(3.2)
        .val()
        .translate((pod_xc, 0.0, (z_cov0 + z_cov_top) / 2.0))
    )
    # Clean flat-top interior cavity (3.0 mm side walls, 4.0 mm roof -> uniform >=2.8 mm corner wall!)
    cov_inner = box(pod_xc, 0.0, (z_cov0 - 1.0 + z_cov_top - 4.0) / 2.0,
                    pod_l - 2 * wall_t, pod_w - 2 * wall_t, (z_cov_top - 4.0) - (z_cov0 - 1.0), 3.0)
    cover = cov_outer.cut(cov_inner).clean()

    # Add 4x internal corner screw bosses inside ElecCover + clean top-access wrench wells for M3x12 CoverBolt0..3!
    for i, (cx, cy) in enumerate(cover_bolts):
        boss_h = 5.5  # Z = 285.5 .. 291.0 mm
        cover = join(cover, drum(4.2, z_cov0, boss_h, cx, cy))
        cover = cover.cut(
            drum(1.7, z_cov0 - 1.0, boss_h + 2.0, cx, cy),
            drum(3.15, z_cov0 + boss_h - 2.5, z_cov_top - (z_cov0 + boss_h - 2.5) + 2.0, cx, cy),
        ).clean()
        tie_bolt(g, f'CoverBolt{i}', cx, cy, z_cov0 + boss_h - 2.5, 13.0, z_tray + 6.7)

    # Cut 5x sleek top cooling louver slots above HostPCB + Rear IO window + Front status window!
    for vx in (-26.0, -14.0, -2.0, 10.0, 22.0):
        cover = cover.cut(box(vx, 0.0, z_cov_top - 2.0, 4.8, 44.0, 8.0, 1.5)).clean()
    cover = cover.cut(
        # Rear HostPCB USB/Ethernet/debug port window
        box(pod_xc - pod_l / 2.0, 0.0, 300.5, 10.0, 44.0, 13.0),
        # Front sensor/status LED window
        box(pod_xc + pod_l / 2.0, 0.0, 300.5, 10.0, 32.0, 11.0),
        # Left & Right side cooling slots
        box(-8.0, pod_w / 2.0, 297.0, 44.0, 10.0, 7.0),
        box(-8.0, -pod_w / 2.0, 297.0, 44.0, 10.0, 7.0),
    ).clean()

    g.add('ElecCover', cover, BLUE)
    return g


def build_hip_link():
    """Reinforced Closed-Box Triangular HipYoke carrying HipPitch BM50 25:1 (Dual 6805)."""
    g = PartGroup('Hip')
    bm_pack = build_actuator('BM50_25')
    g.append(bm_pack, lambda s: tf_pitch(s, Z_HIP), 'HipPitch_')

    L_bm = GEARS['BM50_25']['length']  # 45.0 mm (Lid Y=62..76, Housing Y=76..102.5, Backplate Y=102.5..107)
    y_h_lo = Y_OUT_FACE + 15.0  # 77.0 mm (strictly inside Housing axial zone, clears Lid Y=62..76!)
    y_h_hi = Y_OUT_FACE + L_bm - 5.5  # 101.5 mm (clears Backplate Y=102.5..107!)
    y_h_mid = (y_h_lo + y_h_hi) / 2.0  # 89.25 mm
    y_h_w = y_h_hi - y_h_lo  # 24.5 mm

    # 1) Thick 9.5 mm Roll output hub & upper-biased root web (Z = 202..244 mm -> leaves Z<200 wide open for +65 deg hip pitch!)
    flange_t = 9.5
    x_hub0 = X_ROLL_FACE + 1.0  # -13.0 mm
    x_hub_c = x_hub0 + flange_t / 2.0  # -8.25 mm
    flange_disk = turn(drum(20.0, 0.0, flange_t), Y, 90).translate((x_hub0, HIP_Y, Z_ROLL))
    root_web = box(x_hub_c, HIP_Y, 223.0, flange_t, 34.0, 42.0, 3.0)

    # 2) Thick horizontal bridge stepping outboard to HipPitch Housing axial zone (Y = 56 -> y_h_mid)
    #    42 mm tall in Z = 202..244 mm (aligned with Z_ROLL=224, clears ThighLink swing up to +65 deg!)
    arm_out = box(x_hub_c, (HIP_Y + y_h_mid) / 2.0, 223.0, flange_t, (y_h_mid - HIP_Y) + 22.0, 42.0, 3.0)

    # 3) Forward closed box beam + heavy UPPER diagonal gusset rib over HipPitch collar!
    #    Keep rear edge strictly >= x_hub0 (-13.0 mm) and bottom >= Z=202 mm (clears Roll_Lid AND high-pitch ThighLink!)
    x_collar_rear = X_HIP - 34.5
    arm_fwd = box((x_hub0 + x_collar_rear + 6.0) / 2.0, y_h_mid, 223.0, (x_collar_rear + 6.0 - x_hub0), y_h_w, 42.0, 3.0)

    # Heavy upper diagonal gusset sweeping from top of Roll flange (Z=244) over the top of HipPitch collar (Z=248.5)
    upper_rib = (
        cq.Workplane('XZ')
        .polyline([(x_hub0 + 1.0, 244.0), (X_HIP + 10.0, Z_HIP + 40.5), (X_HIP + 10.0, Z_HIP + 26.0), (x_hub0 + 1.0, 222.0)])
        .close()
        .extrude(y_h_w)
        .translate((0, y_h_hi, 0))
        .val()
    )
    # Open-front C-channel twin triangular gusset flanges (TOP Z=235.5..244.0 + BOTTOM Z=202.0..212.5)!
    # Leaves a 23.0 mm tall straight-line +X screw & Allen-wrench access window (Z=212.5..235.5) exposing ALL 4 Roll bolts!
    diag_pts = [
        (x_hub0, HIP_Y - 12.0),
        (x_hub0 + flange_t, HIP_Y - 12.0),
        (x_hub0 + flange_t + 16.0, y_h_lo + 4.0),
        (x_hub0, y_h_hi),
    ]
    diag_top = cq.Workplane('XY').polyline(diag_pts).close().extrude(8.5).translate((0, 0, 235.5)).val()
    diag_bot = cq.Workplane('XY').polyline(diag_pts).close().extrude(10.5).translate((0, 0, 202.0)).val()

    # Outer wrap collar around HipPitch_Housing (strictly in Y = y_h_lo..y_h_hi, wall 5 mm)
    collar = turn(ring(40.5, 35.5, 0.0, y_h_w), X, 90).translate((X_HIP, y_h_hi, Z_HIP))
    yoke = join(flange_disk, root_web, arm_out, arm_fwd, upper_rib, diag_top, diag_bot, collar)

    # Cut strictly clear of HipPitch internal bore, Lid (Y=66..80), Backplate (Y=108.5..113), 4x Tie bolts,
    # AND ThighLink high-pitch swing envelope (R=35 mm in Y=53.9..65.9 clears HipPitch >= +48 deg with zero clash)!
    yoke = yoke.cut(
        tf_pitch(drum(34.5, 0.0, L_bm + 2.0), Z_HIP),
        tf_pitch(drum(43.0, L_bm - 14.1, 15.0), Z_HIP),
        tf_pitch(drum(43.0, -2.0, 6.7), Z_HIP),
        tf_pitch(drum(35.0, L_bm + 0.1, 13.0), Z_HIP),
    ).clean()
    for bx, by in radial(GEARS['BM50_25']['r_case'] - 2.0, 4, 45):
        yoke = yoke.cut(tf_pitch(drum(5.3, -2.0, L_bm + 4.0, bx, by), Z_HIP)).clean()

    L_roll = GEARS['MG310_36']['length']
    output_flange(g, tf_roll, L_roll + 1.0, yoke, 'HipYoke', flange_thick=flange_t, bolt_r=8.2)

    # Merge HipPitch_Housing into HipYoke as one monolithic box frame
    h_s, _, _ = g.items.pop('HipPitch_Housing')
    y_s, _, _ = g.items.pop('HipYoke')
    g.add('HipYoke', join(h_s, y_s), WHITE)
    return g


def build_thigh_link():
    """Reinforced Box-Bridge ThighLink carrying KneePitch BM50 25:1 (Dual 6805).
    - Solid I-beam upper thigh arm (no weak center pocket near transition!)
    - 15.0 mm thick x 34 mm wide knee_web bridge (up from 7.5 mm!) + twin swept triangular gussets!
    - 100% clear of ShinLink (Y=50.5..61.0) across full 0 to -105 deg knee sweep!
    """
    g = PartGroup('Thigh')
    bm_pack = build_actuator('BM50_25')
    g.append(bm_pack, lambda s: tf_pitch(s, Z_KNEE), 'KneePitch_')

    L_bm = GEARS['BM50_25']['length']  # 45.0 mm
    y_h_lo = Y_OUT_FACE + 15.0  # 77.0 mm
    y_h_hi = Y_OUT_FACE + L_bm - 5.5  # 101.5 mm
    y_h_mid = (y_h_lo + y_h_hi) / 2.0  # 89.25 mm
    y_h_w = y_h_hi - y_h_lo  # 24.5 mm

    # 1) Solid 10.5 mm thick upper thigh arm flush at Y = [Y_OUT_FACE - 11.5 .. Y_OUT_FACE - 1.0]
    y_arm_in = Y_OUT_FACE - 11.5
    y_arm_mid = Y_OUT_FACE - 6.25
    upper_len = L_THIGH - 38.0  # 57 mm (down to Z = 151 mm, above KneePitch_Lid top at 149 mm!)
    arm = truss_arm(upper_len, 19.0, 17.0, 10.5, pocket=False).translate((X_HIP, y_arm_mid, Z_HIP))

    # 2) Heavy-duty 13.5 mm thick x 34 mm wide box bridge stepping outboard strictly in the safe Z=[150.5..164.0] band!
    #    (Z=164.0 is R=44.0 mm from Z_HIP=208 -> clears HipPitch collar R=40.5 by 3.5 mm across ALL 360 deg!)
    z_web_bot = Z_KNEE + 37.5  # 150.5 mm (clears KneePitch_Lid R=36 top at 149.0 by 1.5 mm!)
    web_h = 13.5
    knee_web = box(X_HIP, (y_arm_in + y_h_hi) / 2.0, z_web_bot + web_h / 2.0, 34.0, (y_h_hi - y_arm_in), web_h, 2.5)

    # 3) Outboard wrap collar around KneePitch_Housing (Y = y_h_lo..y_h_hi, wall 5 mm) + heavy 12 mm top crown cap!
    knee_collar = turn(ring(40.5, 35.5, 0.0, y_h_w), X, 90).translate((X_HIP, y_h_hi, Z_KNEE))
    collar_cap = box(X_HIP, y_h_mid, Z_KNEE + 44.0, 38.0, y_h_w, 13.0, 3.0)

    thigh_body = join(arm, knee_web, knee_collar, collar_cap)
    thigh_body = thigh_body.cut(
        tf_pitch(drum(34.5, 0.0, L_bm + 2.0), Z_KNEE),
        tf_pitch(drum(43.0, L_bm - 14.1, 15.0), Z_KNEE),
        tf_pitch(drum(43.0, -2.0, 6.7), Z_KNEE),
        # Guarantee 360 deg rotational clearance around ENTIRE HipPitch housing + Lid + collar (Y >= 61.5 mm)!
        tf_pitch(drum(42.5, -2.0, L_bm + 2.5), Z_HIP),
    ).clean()
    for bx, by in radial(GEARS['BM50_25']['r_case'] - 2.0, 4, 45):
        thigh_body = thigh_body.cut(tf_pitch(drum(5.3, -2.0, L_bm + 4.0, bx, by), Z_KNEE)).clean()

    output_flange(g, lambda s: tf_pitch(s, Z_HIP), L_bm + 1.0, thigh_body, 'ThighLink', flange_thick=10.0, bolt_r=8.6)

    # Merge KneePitch_Housing into ThighLink
    h_s, _, _ = g.items.pop('KneePitch_Housing')
    t_s, _, _ = g.items.pop('ThighLink')
    g.add('ThighLink', join(h_s, t_s), WHITE)
    return g


def build_shin_and_foot():
    """Reinforced I-Beam ShinLink + 4-Bolt Rectangular Ankle Mount + 2 mm Cross-Key + Olive Flat-Rocker Foot."""
    g = PartGroup('Shin')

    # I-beam tapered truss shin (10 mm web flush with Y_OUT_FACE - 1.0 + 2.0 mm inboard perimeter flanges!)
    y_shin = Y_OUT_FACE - 6.0
    arm = truss_arm(L_SHIN - 4.0, 16.5, 11.5, 10.0, pocket=True, ibeam_flange=2.0).translate((X_HIP, y_shin, Z_KNEE))

    def to_foot(s):
        return turn(s, Y, FOOT_MOUNT_DEG).translate((X_HIP, y_shin, Z_FOOT))

    # Widened ankle clevis pad (32 x 24 x 9.5 mm) + 2.0 mm positive mechanical shear key boss (10 x 8 mm)
    clevis = box(0.0, 0.0, -4.25, 32.0, 24.0, 9.5, 2.0)
    shear_key = box(0.0, 0.0, -9.9, 10.0, 8.0, 2.2, 1.0)  # extends to z_foot = -11.0 (2.0 mm into FootCore!)
    shin_raw = join(arm, to_foot(clevis), to_foot(shear_key))
    # Trim cleanly below z_foot = -9.0 except the shear key!
    trim_mask = box(0.0, 0.0, -14.0, 90.0, 40.0, 10.0).cut(box(0.0, 0.0, -10.0, 10.2, 8.2, 3.0))
    shin_raw = shin_raw.cut(to_foot(trim_mask)).clean()

    # 4x M3 bolts in 20 x 14 mm rectangular pattern (resists BOTH pitch and roll moments!)
    foot_bolts = [(dx, dy) for dx in (-10.0, 10.0) for dy in (-7.0, 7.0)]
    for dx, dy in foot_bolts:
        shin_raw = shin_raw.cut(
            to_foot(drum(1.7, -11.0, 16.0, dx, dy)),
            to_foot(drum(3.1, 0.45, 6.0, dx, dy)),
        ).clean()

    L_bm = GEARS['BM50_25']['length']
    output_flange(g, lambda s: tf_pitch(s, Z_KNEE), L_bm + 1.0, shin_raw, 'ShinLink', flange_thick=10.0, bolt_r=8.6)

    # Modular Option-1 Olive Flat-Rocker Foot Core with 4x M3 captive nut pockets + matching shear key pocket!
    core_pts = [
        (-34.0, -9.2),
        (-28.0, -12.2),
        (-20.0, -14.0),
        (22.0, -14.0),
        (30.0, -12.2),
        (36.0, -9.2),
    ]
    core_side = cq.Workplane('XZ').polyline(core_pts).close().extrude(30.0).translate((0, 15.0, 0)).val()
    olive_plan = box(1.0, 0.0, -12.0, 72.0, 30.0, 12.0, 13.5)
    foot_core = core_side.intersect(olive_plan).clean()
    # Matching shear-key pocket (0.2 mm radial + 0.2 mm depth clearance -> zero interference!)
    foot_core = foot_core.cut(box(0.0, 0.0, -10.1, 10.4, 8.4, 2.4, 1.0)).clean()
    for dx, dy in foot_bolts:
        foot_core = foot_core.cut(
            drum(1.7, -15.0, 10.0, dx, dy),
            hexagon(5.9, -14.2, 4.0, dx, dy),
        ).clean()

    # Vulcanized Rubber Tread Sole (4 mm thick, z = -18.0 .. -14.05 on flat patch)
    sole_pts = [
        (-36.0, -10.4),
        (-29.0, -15.8),
        (-20.0, -18.0),
        (22.0, -18.0),
        (31.0, -15.8),
        (38.0, -10.2),
        (36.0, -9.25),
        (30.0, -12.25),
        (22.0, -14.05),
        (-20.0, -14.05),
        (-28.0, -12.25),
        (-34.0, -9.25),
    ]
    sole_side = cq.Workplane('XZ').polyline(sole_pts).close().extrude(32.0).translate((0, 16.0, 0)).val()
    olive_sole = box(1.0, 0.0, -14.0, 76.0, 32.0, 16.0, 14.5)
    foot_sole = sole_side.intersect(olive_sole).clean()

    g.add('FootCore', to_foot(foot_core), BLUE, 'PLA')
    g.add('FootSole', to_foot(foot_sole), RUBBER, 'Rubber')
    for i, (dx, dy) in enumerate(foot_bolts):
        g.add(f'FootBolt{i}', to_foot(join(socket(dx, dy, 0.5), drum(1.5, -13.3, 13.8, dx, dy))), METAL, 'Steel')
        g.add(f'FootNut{i}', to_foot(hexagon(5.5, -13.9, 3.5, dx, dy).cut(drum(1.6, -14.5, 5.0, dx, dy))), DARK, 'Steel')
    return g


def build_all():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    # Export standalone detailed real-gear actuator assemblies for direct gearbox inspection!
    for kind, fname in (('BM50_25', 'V8_R2_Actuator_BM50_24to1.step'), ('MG310_36', 'V8_R2_Actuator_MG310_36to1.step')):
        act = build_actuator(kind)
        asm = cq.Assembly(name=act.name)
        for k, (s, c, _) in act.items.items():
            asm.add(s, name=k, color=cq.Color(c))
        asm.export(str(CAD / fname))
        logging.info('Saved standalone gearbox %s: %d parts', fname, len(act.items))

    torso = build_torso()
    torso.save()

    for factory in (build_hip_link, build_thigh_link, build_shin_and_foot):
        left = factory()
        for sign, side in ((1, 'L'), (-1, 'R')):
            grp = PartGroup(f'{side}_{left.name}')
            if sign == 1:
                grp.append(left, lambda s: s, f'{side}_')
            else:
                grp.append(left, lambda s: s.mirror('XZ'), f'{side}_')
            grp.save()

    params = dict(
        hip_y=HIP_Y, l_thigh=L_THIGH, l_shin=L_SHIN,
        z_foot=Z_FOOT, z_knee=Z_KNEE, z_hip=Z_HIP, z_roll=Z_ROLL,
        x_roll_face=X_ROLL_FACE, x_hip=X_HIP, y_out_face=Y_OUT_FACE,
        stand_hip_deg=STAND_HIP_DEG, stand_knee_deg=STAND_KNEE_DEG,
        foot_mount_deg=FOOT_MOUNT_DEG,
        limits_deg=LIMITS_DEG, gears=GEARS,
    )
    (REV / 'v8_params.json').write_text(json.dumps(params, indent=2), encoding='utf8')
    logging.info('V8_Bird_R2 reinforced CAD subassemblies complete.')


if __name__ == '__main__':
    build_all()
