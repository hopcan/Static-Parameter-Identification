# reBot 机械臂静态参数辨识（DM / RS）

reBot 机械臂（支持 `--model dm` 与 `--model rs`）的静态重力参数辨识流水线：**MuJoCo 仿真生成位形 → 安全过滤/路径规划导出实机计划 → 仿真回放检查 → 实机双向采集 → 静态辨识 → 重力补偿验证**。

## 环境依赖与硬件配置

### 1. 运行环境

- **Python**：`>= 3.10`（推荐使用 Conda / Miniforge 管理；已验证环境为 Windows + Python `3.10`）

### 2. Python 依赖

| 包名 | 导入名 | 参考版本 | 用途 / 对应步骤 | 说明 |
|---|---|---|---|---|
| `numpy` | `numpy` | `2.2.6` | 数值计算与矩阵求解（全流程） | 必需 |
| `mujoco` | `mujoco` | `3.13.0` | MuJoCo 仿真采样、安全检查与回放（步骤 1–3） | 必需 |
| `PyYAML` | `yaml` | `6.0.3` | 读取 `config/*.yaml` 电机与限位配置（步骤 1、2、4、6） | 必需 |
| `pinocchio` | `pinocchio` | `4.1.0` | URDF 动力学回归矩阵与重力模型计算（步骤 5–6，步骤 2 可选） | 必需 |
| `motorbridge` | `motorbridge` | `0.5.5` | DM / RS 电机通信与控制（步骤 4、6） | 实机必需（纯仿真可不装） |
| `matplotlib` | `matplotlib` | `3.10.9` | 绘制辨识拟合与残差曲线（步骤 5） | 可选（未安装时自动跳过绘图） |

### 3. 安装命令

推荐使用 **Conda / Miniforge**（Windows 下 `pinocchio` 需通过 `conda-forge` 安装）：

```powershell
# 1. 创建并激活 Python 3.10 环境
conda create -n rebot_id python=3.10 -y
conda activate rebot_id

# 2. 通过 conda-forge 安装 pinocchio（会自动安装兼容版本的 numpy）
conda install -c conda-forge pinocchio -y

# 3. 安装其余依赖（仅跑仿真/离线辨识时可去掉 motorbridge）
pip install mujoco pyyaml matplotlib motorbridge
```

> 若在 Linux / macOS 下使用纯 `pip` 环境，也可直接运行：
> ```bash
> pip install numpy mujoco pyyaml pin matplotlib motorbridge
> ```

安装完成后可执行以下命令验证依赖是否就绪：

```powershell
python -c "import numpy, mujoco, yaml, pinocchio, matplotlib, motorbridge; print('All dependencies OK')"
```

### 4. 硬件与通信方式

- 通信方式（`--transport`）：
  - **DM**：支持 `serial`（默认，走 `Controller.from_dm_serial`，默认通道 `COM16`、波特率 `921600`）和 `pcan`（走 `Controller`，默认通道 `can0`）
  - **RS**：仅支持 `pcan`（默认，走 `Controller`，默认通道 `can0`）
- 驱动准备：使用 `pcan` 需提前安装 PEAK PCAN 驱动；使用 DM `serial` 需确保对应 USB 串口驱动正常且端口号与 `--channel` 一致。

## 流程步骤

### 1. 生成静态位形与力矩（MuJoCo 仿真）

在仿真里用拉丁超立方采样位形，每个位形停稳后记录 `q / dq / tau`，输出 `static_records.npz`：

```powershell
# DM
python src/robot_arm_joint_generator.py --model dm --poses 120 --qmin "-1.4,-3.08,-3.08,-1.81,-1.51,-2" --qmax "1.4,-0.06,-0.06,1.51,1.51,2" --hw-config config/rebotDM.yaml --headless

# RS
python src/robot_arm_joint_generator.py --model rs --poses 120 --qmin "-1.4, 0 ,0,-1.5,-1.5,-1.5" --qmax "1.4,3,3,1.5,1.5,1.5"  --hw-config config/rebotRS.yaml --headless
```

参数说明：

- `--poses 120`：目标位形数（安全过滤后；实机采集默认从中均匀抽取最多 `MAX_POSES=100` 个，满足 10 个重力基参数满秩辨识）。
- `--qmin / --qmax`：6 个关节（joint1…joint6）的采样范围。
- `--hw-config`：与电机配置 yaml 的 `posmin/posmax` 取交集作为硬限位。
- 内置安全策略（默认全开）：关节限位自动内缩安全余量（`--joint-margin`，默认 `0.06 rad`）、**末端高度范围限制（`--min-z` 默认 `0.085 m`、`--max-z` 默认 `0.65 m`，`<=0` 不限）**、全连杆碰撞网格防撞桌面（`TABLE_SAFE_Z=0.04 m`）、**最大水平伸出半径限制（`--max-reach`，默认 `0.55 m`，`<=0` 不限）**、腕部/末端防侵入底座圆柱禁区（`r<0.14 m, z<0.16 m`）、非相邻连杆自碰撞检测（`--collision-dist`，默认 `0.005 m`）以及双向预偏移位形（`q ± 0.10 rad`）安全复核（`--no-collision` / `--no-bidir-check` 可关闭）。
- `--headless`：不打开 viewer，后台运行。

### 2. 导出实机安全计划

对静态位形做安全检查（关节限位、笛卡尔包络、自碰撞），并规划一条安全路径，输出 `hw_static_plan.csv`、`hw_static_waypoints.csv`、`hw_static_trajectory.csv` 和安全报告：

```powershell
# DM
python src/export_hardware_joints.py --model dm 

# RS
python src/export_hardware_joints.py --model rs 
```

参数说明：

- `--collision-dist 0.01`：自碰撞穿透超过 10 mm 的位形剔除。
- `--min-z / --max-z`：末端高度范围 (m)，默认 `[0.085, 0.65]`（`--max-z <= 0` 不限）；调小时请与第 1 步保持一致。
- `--max-reach`：最大水平伸出半径 (m)，默认与生成阶段一致（`0.55 m`），`<=0` 不限；调小时请与第 1 步保持同一数值。

### 3. 仿真回放检查计划

在 MuJoCo 里按 `hw_static_plan.csv` 逐位形双向展开回放（8 倍速），检查自碰撞与轨迹合理性：

```powershell
# DM
python src/play_hw_static_plan.py --model dm --speed 8

# RS
python src/play_hw_static_plan.py --model rs --speed 8
```

### 4. 实机双向采集数据

连接实机后，按 `<model>_hw_static_plan.csv` 均匀抽取最多 `--max-poses 100` 个位形逐点双向靠近并采样（每侧稳定后采 `N_FRAMES=50` 帧；RS 自动在位形间做五次多项式平滑中间插值，避免 MIT 模式过快/冲击，DM 保持原 `POS_VEL` 点对点方式）：

```powershell
# DM + serial（默认：--model dm --transport serial --channel COM16 --baudrate 921600）
python src/rebot_arm_collect_data.py
python src/rebot_arm_collect_data.py --model dm --transport serial --channel COM16

# DM + pcan（默认通道 can0）
python src/rebot_arm_collect_data.py --model dm --transport pcan

# RS（默认 pcan + can0，自动启用平滑中间插值，输出 results/hardware_rs/rs_joint_angles.csv）
python src/rebot_arm_collect_data.py --model rs
```

常用参数：`--channel`（通道名）、`--baudrate`（serial 波特率）、`--vmax`（RS 中间插值峰值速度，默认 `0.4 rad/s`）、`--plan`（计划 CSV）、`--out`（输出 CSV，默认 `results/hardware_<model>/<model>_joint_angles.csv`）、`--max-poses`（采样位姿上限，`0` 为全量）。

> 采集前确认：通道名与通信方式正确、限位配置 yaml 正确、机械臂处于安全初始位置，并有人值守。

### 5. 静态参数辨识

用实机采集的数据做双向成对平均（抵消静摩擦）与重力基参数辨识（默认 `robust_wls`，逐关节估计 MAD 尺度，打印总体与逐关节 RMSE，自动按型号与实机/仿真分类存入 `results/id_<model>/{real,sim}/`）：

```powershell
# DM（默认读取 results/hardware_dm/dm_joint_angles.csv -> 输出到 results/id_dm/real/）
python src/identify_static.py --model dm

# RS（默认读取 results/hardware_rs/rs_joint_angles.csv -> 输出到 results/id_rs/real/）
python src/identify_static.py --model rs

# 如需用仿真数据验证辨识（输出到 results/id_<model>/sim/）
python src/identify_static.py --model dm --sim
```

如需改用普通最小二乘或 Huber，追加 `--method ols` 或 `--method huber` 即可；如需指定其他数据或输出目录，可加 `--data-path` / `--results-dir`。

### 6. 实机重力补偿验证（可选）

加载辨识结果进行纯重力前馈手拖验证（默认 `--model dm`、`--method robust_wls`）：

- **DM 默认辨识结果**：`results/id_dm/real/dm_static_robust_wls.npz`
- **RS 默认辨识结果**：`results/id_rs/real/rs_static_robust_wls.npz`

```powershell
# DM + serial（默认加载 results/id_dm/real/dm_static_robust_wls.npz）
python src/rebot_arm_id_gravity_compensation.py --model dm --channel COM16

# DM + pcan
python src/rebot_arm_id_gravity_compensation.py --model dm --transport pcan

# RS（默认 pcan + can0，加载 results/id_rs/real/rs_static_robust_wls.npz）
python src/rebot_arm_id_gravity_compensation.py --model rs
```

常用参数：`--model {dm,rs}`、`--transport {serial,pcan}`、`--channel`、`--baudrate`、`--method {robust_wls,ols,huber}`（切换不同方法生成的 npz）、`--sim`（改读 `results/id_<model>/sim/`）、`--config`（重力模式 yaml）、`--npz`（显式指定辨识结果路径）、`--urdf`、`--no-bias`（不叠加偏置）。


## 输出文件

| 文件 | 说明 |
|---|---|
| `results/sim_<model>/<model>_static_records.{csv,npz}` | MuJoCo 仿真静态数据（`dm` / `rs` 分目录存放） |
| `results/sim_<model>/<model>_dynamic_records.{csv,npz}` | MuJoCo 仿真动态数据（`--dynamic` 模式） |
| `results/hardware_<model>/<model>_hw_static_waypoints.csv` | 全部位形 + 安全检查结果 |
| `results/hardware_<model>/<model>_hw_static_plan.csv` | 规划后的实机计划（按 order 顺序的 6 关节角） |
| `results/hardware_<model>/<model>_hw_static_trajectory.csv` | 稠密轨迹 time/q/qd |
| `results/hardware_<model>/<model>_hw_static_report.txt` | 安全检查报告 |
| `results/hardware_<model>/<model>_joint_angles.csv` | 实机采集数据（位形、力矩、靠近方向） |
| `results/id_<model>/real/<model>_static_*.npz` | 实机静态辨识结果（含重力基参数、偏置、静摩擦与逐关节 RMSE） |
| `results/id_<model>/real/<model>_static_*.png` | 实机实测 vs 预测力矩与残差曲线 |
| `results/id_<model>/sim/<model>_static_*.{npz,png}` | 仿真静态辨识结果与曲线（`--sim` 模式） |

## 注意

- 导出的 `q` 使用 URDF/MJCF 的关节顺序与符号（joint1…joint6，rad）。实机零点、方向和电机型号（DM：`4340P`/`4310`；RS：`rs-06`/`rs-00`）需与控制器侧一致。
- 实机采集脚本 `src/rebot_arm_collect_data.py` 默认 `MAX_POSES=100`、`N_FRAMES=50`、`V_TOL=0.02`；如需微调判稳阈值可直接修改脚本顶部常量。
- `hw_static_plan.csv` 里相邻位形跨度可能较大，实机请走自己的安全流程，不要直接按关节空间直线硬冲。