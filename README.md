# BM50 R4：被推倒后从侧面恢复站立

在本目录打开 PowerShell。当前机器已配好 `.venv`，使用 Python 3.11、MuJoCo 4.1.0 和 Stable-Baselines3。重新建环境时运行 `py -3.11 -m venv .venv`，再运行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。

## 首次运行

仓库包含 MuJoCo 模型和网格，`runs/` 下的 PPO 权重与训练记录由本机生成。首次克隆后可运行以下命令，训练结束后再打开回放。`--out` 需要指定尚未创建的目录，后文中的历史运行目录可替换为 `runs/side_demo`。

```powershell
.\.venv\Scripts\python.exe -m bm50.train --pose all --steps 32768 --out runs/side_demo
.\.venv\Scripts\python.exe -m bm50.watch --run runs/side_demo --pose x90 --seed 10042
```

在训练命令末尾加 `--viewer` 可实时查看单个训练环境。空格暂停或继续，关闭窗口会提前停止并保存权重。

## 三维回放和训练分析

在 `算法` 目录执行以下命令，然后打开 [侧倒工作台](http://127.0.0.1:8899)。重新安装前端依赖用 `npm.cmd ci`。

```powershell
.\.venv\Scripts\python.exe -m bm50.dashboard --port 8899
```

回放只提供四个侧倒方向，默认向 −Y 侧倒，播放速度 0.25×。鼠标拖动旋转，滚轮缩放。点击时间轴、曲线或事件定位。选“位置保持”看相同初始条件下的对照。红点表示地面接触，读数是该帧地面接触法向力之和。

回放使用保存的权重和种子，在新受推环境重新运行，每 10 ms 一帧，起点是侧倒落地后 PPO 接管的时刻。历史侧放评估只用于对照，不等于旧权重在受推环境中的成绩。电机读数顺序是实际角度 / 策略目标角度。

“训练分析”每 5 秒读取 `runs` 中的训练日志。旧训练曲线保留原历史统计，独立评估只列侧倒方向。运行浏览器测试需本机安装 Edge，并先启动工作台，在 PowerShell 设置 `$env:BM50_URL='http://127.0.0.1:8899'`，再执行 `node test/dashboard.cjs $env:TEMP`。

## 运行

```powershell
# 检查 IMU、位置响应、力矩上限和成功条件
.\.venv\Scripts\python.exe -m unittest discover -s test -v

# 仅评估旧权重在四个受推方向的表现，另跑一组位置保持对照
.\.venv\Scripts\python.exe -m bm50.train --eval runs/ppo_imu_attitude500 --trials 5

# 在官方 Viewer 观察单个侧倒工况（不训练）
.\.venv\Scripts\python.exe -m bm50.watch --pose x90 --seed 10042

# 只从 y-90 开始练习，训练完仍评估全部方向
.\.venv\Scripts\python.exe -m bm50.train --pose y-90 --steps 32768 --response-ms 500

# 从头训练四个受推侧倒方向
.\.venv\Scripts\python.exe -m bm50.train --steps 32768
```

每次运行生成一个新的 `runs/时间戳/`。`ppo.zip` 是训练权重，`episodes.monitor.csv` 逐回合记录，`progress.csv` 记录优化过程，`evaluation.csv` 记录独立评估。`--steps` 按策略决策计数，每批采集 1024 步，实际训练步数向上取整到批次边界。`--seed` 可换一组评估初始状态。

## 控制时序

- 环境只加载 `models/bm50_r4/self_rising_bm50.xml`。在内存中切换为 MuJoCo 位置执行器，A0 范围 ±110°、A1 范围 ±120°。每轴电机力矩限制为 ±0.060 N·m，传动比为 1。接触反力和关节限位反力不属于电机力矩。
- PPO 每 50 ms 发一组归一化目标角度，仿真每 1 ms 积分。新目标从第一个物理步开始影响电机。目标保持不变时，位置执行器的内部参考在 500 ms 走完差值的 95%（一阶时间常数约 167 ms）。中途改目标时从当前参考继续跟随，无排队。
- 30° 阶跃、无重力无接触时，500 ms 实际关节角约 28.25°。负载、接触和额定限矩都可能延长到位时间或使目标不可达。`Settings.kp` 和 `kv` 是仿真估计值。
- 默认策略输入 11 维。前 8 维依次为 `accelerometer` 三轴比力除以 9.81、`gyro` 三轴角速度除以 10 rad/s、`A0_jointpos` 和 `A1_jointpos` 各除以该轴的角度上限。最后 3 维是竖直向上在 IMU 坐标系中的单位向量。接触、关节速度和时间不进入网络。
- 每回合从 `x0` 正立开始，初始关节角各扰动 ±2°，保持 100 ms。对下杆质心沿水平方向施力 80 ms，撤力后自然跌落 520 ms。推力在 6 到 8 N 间均匀抽样，是仿真初值。`x90`、`x-90`、`y90`、`y-90` 分别表示向 −Y、+Y、+X、−X 侧倒。
- 只接受底座接地、倾角在 70° 到 120° 之间、方向匹配的侧倒状态。外力归零后策略才开始决策，准备阶段不计分。接管后 8 秒内，底座接地、倾角不超过 15° 且角速度不超过 0.5 rad/s，连续满足 10 个控制采样点算成功。

## 姿态约定

仿真读取 `imu_site` 的 `attitude` 四元数（wxyz），直接取旋转矩阵第三行，避免在俯仰 ±90° 时反求欧拉角。实际 IMU 若按右手系 ZYX 顺序输出欧拉角，且安装轴与模型对齐，可用 `bm50.environment.imu_up_from_euler(roll_deg, pitch_deg)` 得到相同输入。正立为 `[0, 0, 1]`，倒扣为 `[0, 0, -1]`。偏航不影响竖直方向。这里使用理想姿态传感器，未接入实机数据。

## 历史侧放结果

`runs/ppo_imu_response500`（8 维）和 `runs/ppo_imu_attitude500`（11 维）均从头训练 16,384 步，种子 42。评估使用种子 10042 到 10046。下表为每回合最小倾角的平均值，越小越接近竖直。

| 起始姿态 | 保持初始角度 | 8 维 PPO | 11 维 PPO | 11 维成功次数 |
| --- | ---: | ---: | ---: | ---: |
| x90 | 91.57° | 91.57° | 91.57° | 0/5 |
| x-90 | 91.39° | 91.39° | 91.39° | 0/5 |
| y90 | 91.65° | 91.65° | 91.65° | 0/5 |
| y-90 | 91.72° | 91.72° | 91.72° | 0/5 |

旧版直接侧放的结果为 8 维 0/20、11 维 0/20。完全倒扣不属于侧倒任务，不计入成绩。新工况初始化抽查为每个方向 50 个种子，共 200 次，接管倾角约 97° 到 107°，仅验证受推侧倒过程。

加载旧 8 维权重时会自动匹配旧观测。`runs/ppo_rated_500ms` 和 `runs/ppo_rated_500ms_v2` 的 34 维纯延迟版本不兼容。`test/passive_baseline.c` 是原始 XML 的零力矩测试，和位置保持对照不同。
