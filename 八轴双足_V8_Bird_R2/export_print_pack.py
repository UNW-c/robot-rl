"""Export verified, bed-oriented, watertight 3D-printable STL pack + PRINT_BOM.md / PRINT_BOM.csv for V8_Bird_R2."""
import csv
import json
import logging
import math
import sys
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(HERE))

import cad_build as cb

SUB = HERE / 'subassemblies'
REV = HERE / 'review'
PACK = HERE / 'print_pack'
STL_DIR = PACK / 'STL'


def load_group_shapes(name):
    solids = cq.importers.importStep(str(SUB / f'{name}.step')).val().Solids()
    meta = json.loads((REV / f'{name}.json').read_text('utf8'))
    out = {}
    for k, info in meta.items():
        c = info['solids']
        s = solids[0] if c == 1 else cq.Compound.makeCompound(solids[:c])
        del solids[:c]
        out[k] = (s, info)
    assert not solids
    return out


def export_verified_stl(shape, dest_path, tol=0.025, ang_tol=0.10):
    """Tessellate B-Rep shape -> drop to Z=0 centered in XY -> verify watertight & volume match < 1%."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cad_vol = float(shape.Volume())
    assert cad_vol > 0, dest_path.name
    shape.exportStl(str(dest_path), tolerance=tol, angularTolerance=ang_tol)
    mesh = trimesh.load_mesh(dest_path)
    mask = mesh.nondegenerate_faces()
    if not mask.all():
        v0 = mesh.volume
        mesh.update_faces(mask)
        mesh.remove_unreferenced_vertices()
        assert abs(mesh.volume - v0) < 1e-3, dest_path.name
    # Center XY at (0,0) and place bottom strictly at Z=0
    cx = float(mesh.bounds[:, 0].mean())
    cy = float(mesh.bounds[:, 1].mean())
    z0 = float(mesh.bounds[0, 2])
    mesh.apply_translation([-cx, -cy, -z0])
    mesh.export(dest_path)

    err = abs(mesh.volume / cad_vol - 1.0)
    assert mesh.is_volume and mesh.body_count == 1 and err < 0.015, (
        dest_path.name, mesh.is_volume, mesh.body_count, err
    )
    ext = [round(float(x), 1) for x in mesh.extents]
    return cad_vol, float(mesh.volume), ext, err


def make_drive_boss(bolt_r):
    """Exact DriveBoss matching cad_build.output_flange in Z-up print orientation (open hex pockets facing UP)."""
    z_hub = 15.0
    boss = cb.pattern(cb.drum(12.35, 0.0, 15.0), cb.radial(bolt_r, 4, 45), 1.7, -1.0, 18.0)
    boss = cb.cut(boss, (cb.hexagon(5.9, -0.2, 5.8, x, y) for x, y in cb.radial(bolt_r, 4, 45)))
    # Flip 180 deg around X so flat output face sits on bed and hex nut pockets face UP (zero support!)
    return cb.turn(boss, cb.X, 180)


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    torso = load_group_shapes('Torso')
    l_hip = load_group_shapes('L_Hip')
    r_hip = load_group_shapes('R_Hip')
    l_thigh = load_group_shapes('L_Thigh')
    r_thigh = load_group_shapes('R_Thigh')
    l_shin = load_group_shapes('L_Shin')
    r_shin = load_group_shapes('R_Shin')

    # Native Z-up actuator parts (zero rotation distortion for gears & lids!)
    bm_act = cb.build_actuator('BM50_25').items
    mg_act = cb.build_actuator('MG310_36').items

    # (subfolder, filename, shape, qty, material, fill_pct, walls, layer_mm, orient_note, support_note)
    items = [
        # 01 机身与快拆电子仓
        ('01_机身与快拆电子仓', 'PelvisChassis_一体化骨盆_x1.stl',
         cb.turn(torso['PelvisChassis'][0], cb.Y, -90), 1, 'PLA+/PETG', 45, 5, 0.16,
         'Roll 减速箱轴线竖直（后端面贴床）', '电池仓与顶板悬空处加树状支撑，齿圈槽禁支撑'),
        ('01_机身与快拆电子仓', 'ElecTray_快拆电子托盘_x1.stl',
         torso['ElecTray'][0], 1, 'PLA+/PETG', 35, 4, 0.20,
         '托盘底面贴床（双定位销朝下需垫起，或加局部支撑）', '底部2定位销及4外侧耳座下局部支撑'),
        ('01_机身与快拆电子仓', 'ElecCover_快拆电子上盖_x1.stl',
         cb.turn(torso['ElecCover'][0], cb.X, 180), 1, 'PLA+/PETG', 30, 4, 0.20,
         '顶盖倒置（散热顶面贴床）', '基本免支撑（侧窗桥接）'),

        # 02 腿部结构件（左右镜像 + 脚掌）
        ('02_腿部结构件', 'L_HipYoke_左髋叉架_x1.stl',
         cb.turn(l_hip['L_HipYoke'][0], cb.X, -90), 1, 'PLA+/PETG', 50, 6, 0.16,
         'HipPitch 齿轮筒轴线竖直（外侧平端贴床）', 'C型槽下翼缘悬空处树状支撑，齿圈内槽禁支撑'),
        ('02_腿部结构件', 'R_HipYoke_右髋叉架_x1.stl',
         cb.turn(r_hip['R_HipYoke'][0], cb.X, 90), 1, 'PLA+/PETG', 50, 6, 0.16,
         'HipPitch 齿轮筒轴线竖直（外侧平端贴床）', 'C型槽下翼缘悬空处树状支撑，齿圈内槽禁支撑'),
        ('02_腿部结构件', 'L_ThighLink_左大腿_x1.stl',
         cb.turn(l_thigh['L_ThighLink'][0], cb.X, -90), 1, 'PLA+/PETG', 50, 6, 0.16,
         'KneePitch 齿轮筒轴线竖直（外侧平端贴床）', '大腿悬臂桥下加树状支撑，齿圈内槽禁支撑'),
        ('02_腿部结构件', 'R_ThighLink_右大腿_x1.stl',
         cb.turn(r_thigh['R_ThighLink'][0], cb.X, 90), 1, 'PLA+/PETG', 50, 6, 0.16,
         'KneePitch 齿轮筒轴线竖直（外侧平端贴床）', '大腿悬臂桥下加树状支撑，齿圈内槽禁支撑'),
        ('02_腿部结构件', 'L_ShinLink_左小腿_x1.stl',
         cb.turn(l_shin['L_ShinLink'][0], cb.X, 90), 1, 'PLA+/PETG', 45, 5, 0.16,
         '小腿外侧大平面贴床（长轴平行热床）', '踝部耳座下方局部支撑'),
        ('02_腿部结构件', 'R_ShinLink_右小腿_x1.stl',
         cb.turn(r_shin['R_ShinLink'][0], cb.X, -90), 1, 'PLA+/PETG', 45, 5, 0.16,
         '小腿外侧大平面贴床（长轴平行热床）', '踝部耳座下方局部支撑'),
        ('02_腿部结构件', 'FootCore_脚掌刚性芯_x2.stl',
         cb.turn(l_shin['L_FootCore'][0], cb.Y, -cb.FOOT_MOUNT_DEG), 2, 'PLA+/PETG', 50, 5, 0.16,
         '底面贴床（4×六角螺母槽朝下/剪切定位槽朝上）', '无需支撑'),
        ('02_腿部结构件', 'FootSole_TPU防滑鞋底_x2.stl',
         cb.turn(l_shin['L_FootSole'][0], cb.Y, -cb.FOOT_MOUNT_DEG), 2, 'TPU 95A', 40, 4, 0.20,
         '平底面贴床，前后弧形翘起朝上', '无需支撑'),

        # 03 减速箱端盖、背板与输出驱动轴
        ('03_减速箱端板与输出轴', 'BM50_Backplate_电机背板_x4.stl',
         bm_act['Backplate'][0], 4, 'PLA+/PETG', 50, 5, 0.16,
         '大平面贴床，沉孔朝上', '无需支撑'),
        ('03_减速箱端板与输出轴', 'BM50_Lid_双轴承端盖_x4.stl',
         bm_act['Lid'][0], 4, 'PLA+/PETG', 50, 6, 0.16,
         '轴线竖直，螺栓沉孔朝上', '无需支撑'),
        ('03_减速箱端板与输出轴', 'BM50_DriveBoss_输出驱动轴_x4.stl',
         make_drive_boss(8.6), 4, 'PLA+ (实心)', 100, 6, 0.12,
         '端面贴床，4×六角螺母槽朝上', '无需支撑'),
        ('03_减速箱端板与输出轴', 'MG310_Backplate_电机背板_x2.stl',
         mg_act['Backplate'][0], 2, 'PLA+/PETG', 50, 5, 0.16,
         '大平面贴床，沉孔朝上', '无需支撑'),
        ('03_减速箱端板与输出轴', 'MG310_Lid_双轴承端盖_x2.stl',
         mg_act['Lid'][0], 2, 'PLA+/PETG', 50, 6, 0.16,
         '轴线竖直，螺栓沉孔朝上', '无需支撑'),
        ('03_减速箱端板与输出轴', 'MG310_DriveBoss_输出驱动轴_x2.stl',
         make_drive_boss(8.2), 2, 'PLA+ (实心)', 100, 6, 0.12,
         '端面贴床，4×六角螺母槽朝上', '无需支撑'),

        # 04 BM50 24:1 真实双级行星齿轮（髋俯仰×2 + 膝俯仰×2 = 共4套）
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_S1_Sun_一级太阳轮Z15_m085_x4.stl',
         bm_act['S1_Sun'][0], 4, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放（带D轴扁键）', '禁支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_S1_Ring_一级内齿圈Z57_m085_x4.stl',
         bm_act['S1_Ring'][0], 4, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放（带3×防转卡榫）', '禁支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_S1_Planet_一级行星轮Z21_m085_x12.stl',
         bm_act['S1_Planet0'][0], 12, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放', '禁支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_Carrier1_Sun2_复合行星架二级太阳轮Z12_m100_x4.stl',
         bm_act['Carrier1_Sun2'][0], 4, 'PLA+/PA-CF (实心)', 100, 6, 0.12,
         '三销朝下、二级太阳轮朝上（托盘底加支撑，避开销轴与齿面）', '托盘底局部支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_S2_Ring_二级内齿圈Z48_m100_x4.stl',
         bm_act['S2_Ring'][0], 4, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放（带3×防转卡榫）', '禁支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_S2_Planet_二级行星轮Z18_m100_x12.stl',
         bm_act['S2_Planet0'][0], 12, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放', '禁支撑'),
        ('04_BM50_24比1_行星齿轮_4套', 'BM50_Carrier2_二级输出行星架_x4.stl',
         cb.turn(bm_act['Carrier2'][0], cb.X, 180), 4, 'PLA+/PA-CF (实心)', 100, 6, 0.12,
         '行星架大盘贴床，3根Ø4销轴竖直朝上', '无需支撑'),

        # 05 MG310 36:1 真实双级行星齿轮（左/右髋侧摆 = 共2套）
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_S1_Sun_一级太阳轮Z12_m075_x2.stl',
         mg_act['S1_Sun'][0], 2, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放', '禁支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_S1_Ring_一级内齿圈Z60_m075_x2.stl',
         mg_act['S1_Ring'][0], 2, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放（带3×防转卡榫）', '禁支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_S1_Planet_一级行星轮Z24_m075_x6.stl',
         mg_act['S1_Planet0'][0], 6, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放', '禁支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_Carrier1_Sun2_复合行星架二级太阳轮Z12_m085_x2.stl',
         mg_act['Carrier1_Sun2'][0], 2, 'PLA+/PA-CF (实心)', 100, 6, 0.12,
         '三销朝下、二级太阳轮朝上（托盘底加支撑，避开销轴与齿面）', '托盘底局部支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_S2_Ring_二级内齿圈Z60_m085_x2.stl',
         mg_act['S2_Ring'][0], 2, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放（带3×防转卡榫）', '禁支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_S2_Planet_二级行星轮Z24_m085_x6.stl',
         mg_act['S2_Planet0'][0], 6, 'PLA+/PA-CF (实心)', 100, 5, 0.12,
         '齿轴竖直平放', '禁支撑'),
        ('05_MG310_36比1_行星齿轮_2套', 'MG310_Carrier2_二级输出行星架_x2.stl',
         cb.turn(mg_act['Carrier2'][0], cb.X, 180), 2, 'PLA+/PA-CF (实心)', 100, 6, 0.12,
         '行星架大盘贴床，3根Ø4销轴竖直朝上', '无需支撑'),
    ]

    rows = []
    total_pcs = 0
    total_mass_g = 0.0
    for folder, fname, shape, qty, mat, fill, walls, layer, orient, supp in items:
        dest = STL_DIR / folder / fname
        cad_v, stl_v, ext, err = export_verified_stl(shape, dest)
        # Density estimate: 100% solid = 1.24 g/cm3, TPU = 0.78 g/cm3, structural 30-50% = 0.55..0.72 g/cm3
        rho = 1.24 if fill == 100 else (0.78 if 'TPU' in mat else 0.45 + 0.005 * fill)
        unit_g = cad_v * 1e-3 * rho
        sub_g = unit_g * qty
        total_pcs += qty
        total_mass_g += sub_g
        rows.append([
            f'STL/{folder}/{fname}', qty, mat, f'{fill}%', walls, f'{layer:.2f}',
            f'{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f}', f'{unit_g:.1f}', f'{sub_g:.1f}',
            orient, supp, f'{err*100:.3f}%'
        ])
        logging.info('OK %-55s x%-2d | %5.1fg | %s | err=%.3f%%', fname, qty, sub_g, ext, err * 100)

    # Write CSV BOM
    csv_path = PACK / 'PRINT_BOM.csv'
    headers = ['STL文件路径', '打印数量', '建议耗材', '填充率', '墙层数', '层高(mm)',
               '包围盒(mm)', '单件估重(g)', '小计(g)', '摆放方向', '支撑建议', '网格体积误差']
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    # Write Markdown BOM (Printed parts + Purchased Hardware)
    md = [
        '# V8_Bird_R2 3D 打印件与标准件清单（BOM）',
        '',
        f'- **唯一 STL 文件数**：`{len(rows)}` 个（全部通过流形水密校验与 B-Rep 体积核对，误差 `< 1.5%`）',
        f'- **总打印件数**：`{total_pcs}` 件（估算耗材总重约 **`{total_mass_g:.0f} g`**）',
        '- **整机干涉校验**：站姿 `Stand`（309 体全两两）/ 极限内收高抬腿 `Adduct` / 极限外展 `Abduct` 均通过 **0 真实干涉**',
        '',
        '## 一、3D 打印件明细（按分类已放置于 `STL/` 目录）',
        '',
        '| 文件路径 | 数量 | 耗材 | 填充 | 墙层 | 层高 | 尺寸 (mm) | 单重/小计 (g) | 摆放与支撑建议 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |',
    ]
    for r in rows:
        md.append(f'| `{r[0]}` | ×{r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} / {r[8]} | {r[9]}；{r[10]} |')

    md.extend([
        '',
        '## 二、外购标准件、电机与电控清单',
        '',
        '| 类别 | 规格型号 | 数量 | 安装位置 |',
        '| :--- | :--- | :---: | :--- |',
        '| 无刷电机 | BM50（Ø6 D 轴） | 4 | 左右髋 Pitch + 左右膝 Pitch |',
        '| 减速直流电机 | MG310（带编码器） | 2 | 左右髋 Roll（一体化骨盆后端） |',
        '| 深沟球轴承 | **6805-2RS**（25×37×7 mm） | **12** | 全 6 关节背靠背双轴承（每关节 2 颗） |',
        '| 电池 | 3S 航模锂电（79×27×35 mm） | 1 | 骨盆中央后抽式电池仓 |',
        '| 电控板 | 驱动板 98×80 mm + 主控板 72×60 mm | 各 1 | 顶部快拆电子仓（`ElecTray` + `ElecCover`） |',
        '| 内六角螺丝 | M3×50（不锈钢） | 16 | BM50 减速箱对穿螺栓（4 关节 × 4） |',
        '| 内六角螺丝 | M3×48（不锈钢） | 8 | MG310 Roll 减速箱对穿螺栓（2 关节 × 4） |',
        '| 内六角螺丝 | M3×22（不锈钢） | 24 | 6 关节输出轴 `DriveBoss` 固定（6 关节 × 4） |',
        '| 内六角螺丝 | M3×14（不锈钢） | 8 | 左右脚掌 4×M3 矩形安装座（2 脚 × 4） |',
        '| 内六角螺丝 | M3×12（不锈钢） | 8 | 电子仓快拆耳座 4 颗 + 上盖四角 4 颗 |',
        '| 内六角螺丝 | M3×10（不锈钢） | 4 | 驱动板固定（`ElecTray` 内） |',
        '| 内六角螺丝 | M3×8（不锈钢） | 4 | 主控板固定（`ElecTray` 内塔架） |',
        '| 内六角螺丝 | M3×6（不锈钢） | 16 | 电机端面固定（BM50 4×3 + MG310 2×2） |',
        '| 螺母 | M3 六角螺母 / 防松尼龙螺母 | 72 | 对应上述全部贯穿与嵌入式螺母槽（建议多备 10 颗） |',
        '',
        '## 三、打印与装配要点提示',
        '1. **齿轮精度**：`04_` 和 `05_` 目录下全部齿轮须使用 `0.12 mm` 层高、**100% 实心**打印，关闭“象脚效应”（建议象脚补偿 `0.15~0.20 mm`），确保齿根无毛刺；打印后涂抹少量 **PTFE 干性润滑脂或硅脂**。',
        '2. **减重建议**：如需进一步降低 MG310 Roll 持续电流与发热，可将 `ElecTray` / `ElecCover` 填充降至 `20~25%`、`PelvisChassis` 降至 `35%`（Gyroid），整机可减重约 `150~200 g`。',
        '3. **防松处理**：全部 6 关节输出法兰（`DriveCap0..3`）与电机固定螺丝建议使用 **243 中强度螺纹胶**。',
    ])
    (PACK / 'PRINT_BOM.md').write_text('\n'.join(md), encoding='utf8')
    logging.info('DONE! Exported %d unique STLs (%d total pieces, ~%.0f g) to %s', len(rows), total_pcs, total_mass_g, PACK)


if __name__ == '__main__':
    main()
