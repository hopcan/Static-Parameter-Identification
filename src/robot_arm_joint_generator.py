import csv
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

# 每个模型一套输入/输出路径和安全过滤参数。DM 的 MJCF 由
# reBot-B601_DM_fixend/urdf/convert_dm_to_mjcf.py 生成。
MODELS = {
    "rs": {
        "xml": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.xml",
        "static_csv": ROOT / "results" / "sim_rs" / "rs_static_records.csv",
        "static_npz": ROOT / "results" / "sim_rs" / "rs_static_records.npz",
        "dyn_csv": ROOT / "results" / "sim_rs" / "rs_dynamic_records.csv",
        "dyn_npz": ROOT / "results" / "sim_rs" / "rs_dynamic_records.npz",
        "dyn_center": [0.0, 0.9, 0.9, 0.0, 0.0, 0.0],
        "tool_bodies": ["end_link"],
        "base_top_z": 0.085,
    },
    "dm": {
        "xml": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.xml",
        "static_csv": ROOT / "results" / "sim_dm" / "dm_static_records.csv",
        "static_npz": ROOT / "results" / "sim_dm" / "dm_static_records.npz",
        "dyn_csv": ROOT / "results" / "sim_dm" / "dm_dynamic_records.csv",
        "dyn_npz": ROOT / "results" / "sim_dm" / "dm_dynamic_records.npz",
        # DM 的 joint2/3 限位是 [-3.14, 0]，中点取 -1.0
        "dyn_center": [0.0, -1.0, -1.0, 0.0, 0.0, 0.0],
        # 工具端只有 fixed 的 end_link（没有左右夹爪 body）
        "tool_bodies": ["end_link"],
        # 安全策略简化：末端只需高于底座立柱顶（joint1 高约 0.085 m）；
        # 自碰撞由 export 的 collision 检查兜底
        "base_top_z": 0.085,
    },
}

MODEL = "rs"        # 当前模型名，__main__ 里可被 --model 覆盖
MODEL_PATH = MODELS[MODEL]["xml"]
CSV_PATH = MODELS[MODEL]["static_csv"]
NPZ_PATH = MODELS[MODEL]["static_npz"]
DYN_CSV_PATH = MODELS[MODEL]["dyn_csv"]
DYN_NPZ_PATH = MODELS[MODEL]["dyn_npz"]

# 生成位形时额外收窄的关节范围（None = 用模型限位）。
# __main__ 里由 --qmin / --qmax / --hw-config 设置。
GEN_QMIN = None
GEN_QMAX = None
HW_QMIN = None
HW_QMAX = None

NAMES = [
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
]

# 关节 PD 参数 (kp, kd)
# kp 写进 ctrl；kd 写进 model.dof_damping，由 implicitfast 隐式积分。
# 显式积分时 kd*dt/I 超过 2 会产生极限环（joint6 的 I 只有 1e-3 量级）。
# 夹爪已改为固定关节，不参与控制与辨识。
JOINTS = {
    "joint1": (150.0, 10.0),
    "joint2": (50.0, 5.0),
    "joint3": (50.0, 5.0),
    "joint4": (50.0, 5.0),
    "joint5": (50.0, 5.0),
    "joint6": (15.0, 1.0),
}

# 静止判据、数据质量检查与渲染节奏
SETTLE_VEL = 1e-4       # |qvel| 最大值低于此值即视为静止
SETTLE_STEPS = 50       # 连续静止 50 步（0.1s）才采样
CONSTRAINT_TOL = 1e-3   # |qfrc_constraint| 超过此值说明顶在限位/接触上，丢弃样本
TAU_MISMATCH = 1e-2     # |tau_bias - tau_act| 超过此值说明样本被外力污染
SYNC_EVERY = 16

# 动态激励参数（--dynamic 模式）
# 每个关节叠加 5 次谐波的随机傅里叶级数，周期 20s，跑 2 个周期。
# 频率足够低（最高 0.25Hz），PD 跟得上；加速度又能把惯量张量激励起来。
DYN_PERIOD = 8.0        # 傅里叶基频周期 (s)
DYN_HARMONICS = 6       # 谐波数
DYN_WARMUP = 2.0        # 起步瞬态，丢弃 (s)
DYN_DURATION = 32.0     # 正式采样时长 (s)
DYN_SAMPLE_DT = 0.02    # 采样间隔 (s)
DYN_CENTER = np.array([0.0, 0.9, 0.9, 0.0, 0.0, 0.0])
DYN_AMP = np.array([0.8, 0.25, 0.25, 0.4, 0.4, 1.0])
DYN_SEED = 0


def select_model(name):
    """切换模型：同步 MJCF 路径、输出路径和动态激励中心。

    输出文件跟在各自模型的 urdf/ 目录下，所以 RS / DM 的数据不会互相覆盖。
    """
    global MODEL, MODEL_PATH, CSV_PATH, NPZ_PATH
    global DYN_CSV_PATH, DYN_NPZ_PATH, DYN_CENTER
    global BASE_TOP_Z
    if name not in MODELS:
        raise SystemExit(
            f"未知模型 {name!r}，可选：{', '.join(sorted(MODELS))}"
        )
    cfg = MODELS[name]
    MODEL = name
    MODEL_PATH = cfg["xml"]
    CSV_PATH = cfg["static_csv"]
    NPZ_PATH = cfg["static_npz"]
    DYN_CSV_PATH = cfg["dyn_csv"]
    DYN_NPZ_PATH = cfg["dyn_npz"]
    DYN_CENTER = np.asarray(cfg["dyn_center"], dtype=np.float64)
    BASE_TOP_Z = cfg["base_top_z"]
    _SAFETY_IDS.clear()
    _COLLISION_CTX.clear()
    return cfg

# 拉丁超立方静态采集参数（默认）
# 每个位形保持 LHS_T_HOLD 秒；等 |qvel| < SETTLE_VEL 连续 SETTLE_STEPS 步
# 后采样一次，再切到下一个位形。这样采样点的 qd 真正 ≈0。
LHS_N_POSE = 61          # 位形数量（安全过滤后）
LHS_T_HOLD = 2.0         # 名义保持时间 (s)，仅用于估算
LHS_T_MAX = 8.0          # 单个位形最长等待 (s)，超时则跳过该位形
LHS_SEED = 0

# 追加配额：强制把 1/3 位形落在「j2 接近 0、j3∈(-3.14,-1.57)、|j4|<1.5」区。
# 物理含义：大臂与小臂夹角 >90°（j3<-π/2）、腕可正翻可后翻（|j4|<1.5，双向）、
# 肩等在近零（j2≈0）。这正是之前整批数据里空缺的“深折叠”侧。阈值可按需调。
SPECIAL_J2_NEAR = -0.30   # q(joint2) > 此值视为“j2 接近 0”（rad）
SPECIAL_J3_LT = -1.57     # q(joint3) < -1.57（π/2），大小臂夹角 > 90°
SPECIAL_J3_GT = -3.14     # q(joint3) > -3.14（下界，与模型限位一致）
SPECIAL_J4_ABS = 1.5      # |q(joint4)| < 1.5（双向，留出限位余量）
SPECIAL_FRACTION = 1.0 / 3.0   # 该类位形占总位形的比例（1/3）

# 慢速余弦扫掠参数（--sweep 可选模式）
# 每个关节在 SWEEP_DURATION 内做整数个余弦周期，互素周期数让各关节
# 去相关（否则同频同相会让回归子列共线、辨识秩亏损）。大周期数配给
# 行程小的关节，使最大关节速度 < 1 rad/s。
SWEEP_DURATION = 120.0      # 扫掠总时长 (s)
SWEEP_WARMUP = 2.0          # 起步瞬态，丢弃 (s)
SWEEP_SAMPLE_DT = 0.05      # 采样间隔 (s)
SWEEP_CYCLES = {            # 每关节周期数（互素）
    "joint1": 1, "joint2": 3, "joint3": 5,
    "joint4": 7, "joint5": 11, "joint6": 2,
}
SWEEP_ENFORCE_SAFETY = True  # 跳过不安全位形的记录（真机安全；sim 里可关）

# ── 安全策略参数 ──────────────────────────────────────────────────────────
# 1) 关节限位余量：自动从有效限位（模型 ∩ 实机 yaml）内缩，避免贴边停稳困难；
#    开启双向预偏移校验时，再留出 BIDIR_MIN_OFF，保证两侧预偏移不被限位夹平。
SAFE_JOINT_MARGIN = 0.06      # 距模型/实机限位的最小余量 (rad)
BIDIR_DELTA = 0.10            # 与实机双向采集一致的预偏移量 (rad)
BIDIR_MIN_OFF = 0.03          # 预偏移有效位移下限 (rad)
# 2) 末端与桌面高度限制：工具端原点 > BASE_TOP_Z、末端最高点 <= MAX_TOOL_Z，
#    且 link3..end_link 碰撞网格最低点 > TABLE_SAFE_Z
BASE_TOP_Z = MODELS[MODEL]["base_top_z"]          # 末端最低安全高度 (m)
MAX_TOOL_Z = 0.65             # 末端最高安全高度 (m)，None 表示不限
TABLE_SAFE_Z = 0.04           # 非底座连杆碰撞网格最低点安全高度 (m)
# 3) 底座防撞圆柱禁区：腕部/末端低于 BASE_GUARD_Z 时水平半径需 > BASE_GUARD_R
BASE_GUARD_Z = 0.16           # 底座圆柱禁区高度 (m)
BASE_GUARD_R = 0.14           # 底座圆柱禁区水平半径 (m)
# 4) 最大水平伸出半径：link3..end_link 碰撞网格任意点水平距离 <= MAX_REACH_R（None 表示不限）
MAX_REACH_R = 0.55            # 最大水平伸出半径 (m)
# 5) 非相邻连杆自碰撞穿透阈值 (m)，None 表示关闭
SELF_COLLISION_TOL = 0.005
# 6) 同步校验双向预偏移位形（q ± BIDIR_DELTA）是否安全
CHECK_BIDIR_SAFETY = True

TABLE_CHECK_BODIES = ("link3", "link4", "link5", "link6", "end_link")
BASE_GUARD_BODIES = ("link4", "link5", "link6", "end_link")


class SendOrder(NamedTuple):
    time: float
    position: np.ndarray
    velocity: np.ndarray


def _order(t, position):
    return SendOrder(
        time=float(t),
        position=np.asarray(position, dtype=np.float64),
        velocity=np.zeros(len(NAMES), dtype=np.float64),
    )


def build_order_data(T, dt, t_hold, posmax, offset=None):
    """沿直线生成 n 个位形，每个保持 t_hold 秒。

    n = T / dt（位形数量），总时长 = n * t_hold。
    第 i 个位形的目标为 offset + i / n * posmax；joint4 取反，沿用原逻辑。
    offset 用来让夹爪停在行程中位，避免顶在 0 下限上。
    回放循环是零阶保持，所以“保持时间”就是相邻两条 order 的时间差。
    """
    n = max(1, int(T / dt))
    posmax = np.asarray(posmax, dtype=np.float64)
    dpos = posmax / n
    offset = (np.zeros(len(NAMES)) if offset is None
              else np.asarray(offset, dtype=np.float64))
    direction = np.ones(len(NAMES))
    direction[3] = -1.0          # joint4 取反，沿用原逻辑

    order_data = []
    for i in range(n):
        q = offset + i * dpos * direction
        order_data.append(_order(i * t_hold, q))

    # 最后回到初始位形，并再保持 t_hold 秒
    order_data.append(_order(n * t_hold, offset))
    return order_data


def latin_hypercube(n, d, rng):
    """n 个点、d 维的拉丁超立方样本，每维取值 [0, 1)。

    每一维均分成 n 个区间，每个区间恰好落一个样本；各维区间顺序
    独立打乱，从而各维边缘分布均匀且互不同步。
    """
    perm = np.argsort(rng.random((d, n)), axis=1)   # d 个独立随机排列
    return ((perm + rng.random((d, n))) / n).T      # (n, d)


def _nearest_first(poses, start, scale):
    """贪心最近邻排序：只改变访问顺序，不改变采样点集合。

    随机位形之间直接跳变时，个别关节一次要走好几弧度，PD 需要更久
    才静止。按归一化关节距离排序后，相邻两段的平均跳变明显变小。
    """
    remaining = list(range(len(poses)))
    ordered = []
    cur = start
    while remaining:
        dist = [np.linalg.norm((poses[i] - cur) / scale) for i in remaining]
        i = remaining.pop(int(np.argmin(dist)))
        ordered.append(i)
        cur = poses[i]
    return ordered


_SAFETY_IDS = {}
_COLLISION_CTX = {}


def _precompute_body_corners(model, body_names):
    """为指定连杆预计算碰撞网格在各自 body 坐标系下的 AABB 8 顶点。"""
    corners = {}
    for name in body_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            continue
        pts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != bid or model.geom_dataid[g] < 0:
                continue
            # 优先使用碰撞几何体（group 3 或 contype > 0）；兼容已清空 contype 的仿真模型
            if model.geom_contype[g] == 0 and model.geom_group[g] != 3:
                continue
            mid = int(model.geom_dataid[g])
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[vadr:vadr + vnum]
            gmat = np.zeros(9)
            mujoco.mju_quat2Mat(gmat, model.geom_quat[g])
            wverts = verts @ gmat.reshape(3, 3).T + model.geom_pos[g]
            lo, hi = wverts.min(axis=0), wverts.max(axis=0)
            for x in (lo[0], hi[0]):
                for y in (lo[1], hi[1]):
                    for z in (lo[2], hi[2]):
                        pts.append((x, y, z))
        if pts:
            corners[bid] = (name, np.asarray(pts, dtype=np.float64))
    return corners


def _collision_ctx():
    """缓存保留碰撞属性的独立 MuJoCo 模型，用于非相邻连杆自碰撞检测。"""
    ctx = _COLLISION_CTX.get(MODEL)
    if ctx is None:
        cm = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        cd = mujoco.MjData(cm)
        qpos_adr = np.asarray([
            cm.jnt_qposadr[mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in NAMES[:6]
        ], dtype=int)
        body_names = [
            mujoco.mj_id2name(cm, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(cm.nbody)
        ]
        adjacent = {
            frozenset((i, int(cm.body_parentid[i])))
            for i in range(cm.nbody)
        }
        ctx = {
            "model": cm,
            "data": cd,
            "arm_qpos": qpos_adr,
            "body_names": body_names,
            "adjacent": adjacent,
        }
        _COLLISION_CTX[MODEL] = ctx
    return ctx


def _safety_ids(model):
    """缓存安全过滤用到的 body / qpos 索引与连杆网格包围盒顶点。"""
    ids = _SAFETY_IDS.get(id(model))
    if ids is None:
        def body(name):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if i < 0:
                raise ValueError(f"Body not found in MJCF: {name}")
            return i

        qpos_adr = []
        for name in NAMES[:6]:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j < 0:
                raise ValueError(f"Joint not found in MJCF: {name}")
            qpos_adr.append(model.jnt_qposadr[j])

        guard_bodies = []
        for name in BASE_GUARD_BODIES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                guard_bodies.append((bid, name))

        ids = {
            "elbow": body("link3"),
            "wrist": body("link6"),
            "tool": np.asarray(
                [body(n) for n in MODELS[MODEL]["tool_bodies"]], dtype=int
            ),
            "arm_qpos": np.asarray(qpos_adr),
            "table_corners": _precompute_body_corners(model, TABLE_CHECK_BODIES),
            "base_guard": guard_bodies,
        }
        _SAFETY_IDS[id(model)] = ids
    return ids


def safety_violation(model, data):
    """返回当前位形触发的笛卡尔安全约束描述；安全时返回 None。

    检查五项：
    1. 末端原点高于 BASE_TOP_Z（--min-z）；
    2. 末端原点与末端网格最高点不超过 MAX_TOOL_Z（--max-z）；
    3. link3..end_link 碰撞网格最低点高于桌面安全高度 TABLE_SAFE_Z；
    4. link4..end_link 不侵入底座圆柱禁区（z < BASE_GUARD_Z 且 r_xy < BASE_GUARD_R）；
    5. link3..end_link 碰撞网格最远点水平距离 <= MAX_REACH_R（--max-reach）。
    调用时 data.xpos / data.xmat 必须是最新的（mj_kinematics 或 mj_step 之后）。
    """
    ids = _SAFETY_IDS.get(id(model)) or _safety_ids(model)
    tool = data.xpos[ids["tool"]].mean(axis=0)
    tool_set = set(int(b) for b in ids["tool"])
    bad = []
    if tool[2] <= BASE_TOP_Z:
        bad.append(f"末端低于下限 {tool[2]:.3f}m")
    if MAX_TOOL_Z is not None and tool[2] > MAX_TOOL_Z:
        bad.append(f"末端高于上限 {tool[2]:.3f}m>{MAX_TOOL_Z:.2f}m")
    table_bad = None
    reach_bad = None
    tool_top_bad = None
    for bid, (bname, pts) in ids["table_corners"].items():
        rot = data.xmat[bid].reshape(3, 3)
        wpts = pts @ rot.T + data.xpos[bid]
        if table_bad is None:
            min_z = float(wpts[:, 2].min())
            if min_z < TABLE_SAFE_Z:
                table_bad = f"{bname}低于桌面安全高 {min_z:.3f}m"
        if tool_top_bad is None and MAX_TOOL_Z is not None and bid in tool_set:
            max_z = float(wpts[:, 2].max())
            if max_z > MAX_TOOL_Z:
                tool_top_bad = f"{bname}超出高度上限 {max_z:.3f}m>{MAX_TOOL_Z:.2f}m"
        if reach_bad is None and MAX_REACH_R is not None:
            max_r = float(np.hypot(wpts[:, 0], wpts[:, 1]).max())
            if max_r > MAX_REACH_R:
                reach_bad = f"{bname}超出伸出半径 {max_r:.3f}m>{MAX_REACH_R:.2f}m"
    if tool_top_bad and not any("末端高于上限" in b for b in bad):
        bad.append(tool_top_bad)
    if table_bad:
        bad.append(table_bad)
    if reach_bad:
        bad.append(reach_bad)
    for bid, bname in ids["base_guard"]:
        p = data.xpos[bid]
        r_xy = float(np.hypot(p[0], p[1]))
        if p[2] < BASE_GUARD_Z and r_xy < BASE_GUARD_R:
            bad.append(f"{bname}侵入底座禁区(r={r_xy:.3f}m,z={p[2]:.3f}m)")
            break
    return "、".join(bad) if bad else None


def pose_safety_violation(model, scratch, q6):
    """在 scratch 上做正运动学，检查 6 个机械臂关节的目标位形（笛卡尔约束）。"""
    ids = _safety_ids(model)
    scratch.qpos[:] = model.qpos0
    scratch.qpos[ids["arm_qpos"]] = q6
    mujoco.mj_kinematics(model, scratch)
    return safety_violation(model, scratch)


def self_collision_violation(q6, tol=None):
    """检查非相邻连杆自碰撞；穿透超过 tol (m) 返回描述，否则返回 None。"""
    if tol is None:
        tol = SELF_COLLISION_TOL
    if tol is None:
        return None
    ctx = _collision_ctx()
    cm, cd = ctx["model"], ctx["data"]
    cd.qpos[:] = cm.qpos0
    cd.qpos[ctx["arm_qpos"]] = q6
    mujoco.mj_kinematics(cm, cd)
    mujoco.mj_collision(cm, cd)
    worst = None
    for c in cd.contact[:cd.ncon]:
        b1 = int(cm.geom_bodyid[c.geom1])
        b2 = int(cm.geom_bodyid[c.geom2])
        if frozenset((b1, b2)) in ctx["adjacent"]:
            continue
        if c.dist < -tol:
            if worst is None or c.dist < worst[0]:
                worst = (float(c.dist), ctx["body_names"][b1], ctx["body_names"][b2])
    if worst is None:
        return None
    return f"自碰撞 {worst[1]}↔{worst[2]} {worst[0] * 1000:.0f}mm"


def pose_full_safety_violation(model, scratch, q6, lo_eff=None, hi_eff=None,
                               check_bidir=None):
    """完整安全检查：笛卡尔包络 + 自碰撞 + 可选双向预偏移安全性。"""
    bad = pose_safety_violation(model, scratch, q6)
    if bad:
        return bad
    bad = self_collision_violation(q6)
    if bad:
        return bad
    if check_bidir is None:
        check_bidir = CHECK_BIDIR_SAFETY
    if check_bidir and lo_eff is not None and hi_eff is not None:
        for s in (+1.0, -1.0):
            pre = np.clip(
                q6 + s * BIDIR_DELTA,
                lo_eff + SAFE_JOINT_MARGIN,
                hi_eff - SAFE_JOINT_MARGIN,
            )
            off = q6 - pre
            if np.any(np.sign(off) != -s) or np.any(np.abs(off) < BIDIR_MIN_OFF):
                return "双向预偏移被限位夹平"
            bad_pre = pose_safety_violation(model, scratch, pre)
            if bad_pre:
                return f"预偏移触发({bad_pre})"
            bad_pre = self_collision_violation(pre)
            if bad_pre:
                return f"预偏移触发({bad_pre})"
    return None


def _special_region(q):
    """大小臂夹角 >90°、腕可正翻可后翻、肩近零：j2≈0、j3∈(-3.14,-1.57)、|j4|<1.5。"""
    return (q[1] > SPECIAL_J2_NEAR
            and SPECIAL_J3_GT < q[2] < SPECIAL_J3_LT
            and abs(q[3]) < SPECIAL_J4_ABS)


def build_lhs_orders(model, n_pose, t_hold, q_min, q_max, seed=0,
                     lo_eff=None, hi_eff=None):
    """用拉丁超立方生成 n_pose 个随机安全位形，每个保持 t_hold 秒。

    j1/j2/j3/j5/j6 正常随机；j4 对每个相同的其它关节组合，在其 [lo,0] 与
    [0,hi] 两段各随机采一次（配对覆盖腕部正/负两侧，便于辨识电缆的单向力）。
    每个候选位形都经过完整安全策略过滤（全连杆防撞桌面、底座禁区、
    非相邻连杆自碰撞、双向预偏移安全），再按关节空间最近邻重排。
    """
    q_min = np.asarray(q_min, dtype=np.float64)
    q_max = np.asarray(q_max, dtype=np.float64)
    rng = np.random.default_rng(seed)
    scratch = mujoco.MjData(model)

    j4_lo, j4_hi = float(q_min[3]), float(q_max[3])
    j_other = [0, 1, 2, 4, 5]              # 正常随机的关节：j1,j2,j3,j5,j6

    regions = []
    if j4_hi > 0.0:
        regions.append((0.0, j4_hi))       # j4 正侧 [0, hi]
    if j4_lo < 0.0:
        regions.append((j4_lo, 0.0))       # j4 负侧 [lo, 0]
    if not regions:
        raise SystemExit(
            f"j4 范围 [{j4_lo:.2f}, {j4_hi:.2f}] 没有正/负区域，无法二段采样")

    accepted = []
    reject_stats = {}
    tried = 0
    while len(accepted) < n_pose:
        need = n_pose - len(accepted)
        batch = max(2 * need, 10)
        u = latin_hypercube(batch, len(j_other), rng)          # (batch, 5)
        qs = q_min[j_other] + u * (q_max[j_other] - q_min[j_other])
        for row in qs:
            q = np.zeros(6)
            q[j_other] = row
            for lo_r, hi_r in regions:
                qq = q.copy()
                qq[3] = rng.uniform(lo_r, hi_r)
                tried += 1
                reason = pose_full_safety_violation(
                    model, scratch, qq, lo_eff=lo_eff, hi_eff=hi_eff
                )
                if reason is None:
                    accepted.append(qq)
                    if len(accepted) == n_pose:
                        break
                else:
                    tag = reason.split(" ")[0].split("(")[0]
                    reject_stats[tag] = reject_stats.get(tag, 0) + 1
            if len(accepted) == n_pose:
                break
        if tried > 20000 * n_pose:
            raise RuntimeError(
                f"凑不够安全位形（{len(accepted)}/{n_pose}）：请检查 "
                f"--qmin/--qmax 与安全策略参数（剔除统计：{reject_stats}）")

    poses = np.asarray(accepted)
    n_pos = int(sum(qv[3] >= 0.0 for qv in poses))
    print(f"安全过滤: 候选 {tried} 个，保留 {len(accepted)} 个，"
          f"剔除 {tried - len(accepted)} 个（{reject_stats}）")
    print(f"位形 j4 二段采样: j4>=0 {n_pos} / j4<0 {len(poses) - n_pos}")

    # 位形集合不变，只按关节空间最近邻重排，减小相邻两段的跳变。
    span = q_max - q_min
    scale = np.where(span > 0.0, span, 1.0)
    home = 0.5 * (q_min + q_max)
    poses = poses[_nearest_first(poses, home, scale)]

    orders = []
    for i, pose in enumerate(poses):
        q = np.zeros(len(NAMES))
        q[:] = pose
        orders.append(_order(i * t_hold, q))

    q_home = np.zeros(len(NAMES))
    q_home[:] = home
    orders.append(_order(n_pose * t_hold, q_home))
    return orders


def object_id(model, object_type, name):
    result = mujoco.mj_name2id(model, object_type, name)
    if result < 0:
        raise ValueError(f"Object not found in MJCF: {name}")
    return result


def apply_joint_position_control(data, controls, pos, vel):
    """PD 位置控制 + 重力前馈。

    -kd*qvel 由 model.dof_damping 隐式积分承担，这里给比例项、速度前馈
    和 qfrc_bias（重力/科氏力）前馈。稳态下 PD 项为零，qpos == pos，
    不会因重力下垂，安全过滤对目标位形的判断才与实际位形一致。
    pos/vel 按 controls 的顺序索引，不再用 actuator_id。
    """
    for i, (_, qpos_id, dof_id, actuator_id, kp, kd) in enumerate(controls):
        data.ctrl[actuator_id] = (
            kp * (pos[i] - data.qpos[qpos_id])
            + kd * vel[i]
            + data.qfrc_bias[dof_id]
        )


def read_joint_efforts(data, controls):
    """Return actuator-applied generalized force by joint name (Nm or N)."""
    return {
        name: float(data.qfrc_actuator[dof_id])
        for name, _, dof_id, _, _, _ in controls
    }


def read_joint_torques(model, data, controls):
    """Actuator torque for hinge joints only, in Nm."""
    return np.array([
        data.qfrc_actuator[dof_id]
        for name, _, dof_id, _, _, _ in controls
        if model.jnt_type[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ] == mujoco.mjtJoint.mjJNT_HINGE
    ])


def constrained_joints(data, controls, tol=CONSTRAINT_TOL):
    """返回被约束力（限位、接触等）顶住的关节名。

    静力学辨识要求关节只受重力与驱动力；一旦顶在限位上，
    约束力会替执行器承担一部分载荷，tau_act 与 tau_bias 不再相等。
    """
    return [
        name for name, _, dof_id, _, _, _ in controls
        if abs(data.qfrc_constraint[dof_id]) > tol
    ]


def make_record(data, controls):
    """记录一次静止样本。tau_bias 是保持姿态所需的重力矩。"""
    qpos_adr = [c[1] for c in controls]
    dof_adr = [c[2] for c in controls]
    return {
        "time": float(data.time),
        "qpos": data.qpos[qpos_adr].copy(),
        "qvel": data.qvel[dof_adr].copy(),
        "tau_bias": data.qfrc_bias[dof_adr].copy(),
        "tau_act": data.qfrc_actuator[dof_adr].copy(),
    }


def setup_controls(model, data):
    """解析关节/执行器索引，并把 kd 写进 dof_damping（隐式阻尼）。"""
    controls = []
    for joint_name, (kp, kd) in JOINTS.items():
        joint_id = object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        actuator_id = object_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{joint_name}"
        )
        qpos_id = model.jnt_qposadr[joint_id]
        dof_id = model.jnt_dofadr[joint_id]
        model.dof_damping[dof_id] = kd          # 隐式阻尼
        controls.append((joint_name, qpos_id, dof_id, actuator_id, kp, kd))
    return controls


def joint_ranges(model):
    """从 MJCF 读 6 个机械臂关节的限位 (lo, hi)，与 URDF 一致。"""
    lo = np.empty(len(NAMES))
    hi = np.empty(len(NAMES))
    for i, name in enumerate(NAMES):
        jid = object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo[i], hi[i] = model.jnt_range[jid]
    return lo, hi


def load_motor_limits(path):
    """读电机配置 yaml 的 posmin/posmax → (lo[6], hi[6])；夹爪(第7个)忽略。"""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lo = np.full(len(NAMES), -np.inf)
    hi = np.full(len(NAMES), np.inf)
    for joint in cfg["joints"]:
        k = int(joint["motor_can_id"]) - 1
        if 0 <= k < len(NAMES):
            lo[k] = float(joint["posmin"])
            hi[k] = float(joint["posmax"])
    return lo, hi


def effective_limits(model):
    """有效硬限位 = 模型限位 ∩ 电机 yaml（不含 --qmin/--qmax 和安全余量）。"""
    lo, hi = joint_ranges(model)
    if HW_QMIN is not None:
        lo = np.maximum(lo, np.asarray(HW_QMIN, dtype=float))
    if HW_QMAX is not None:
        hi = np.minimum(hi, np.asarray(HW_QMAX, dtype=float))
    return lo, hi


def generate_ranges(model):
    """生成位形用的安全关节范围 = (模型限位 ∩ 电机 yaml 内缩安全余量) ∩ --qmin/--qmax。"""
    lo_eff, hi_eff = effective_limits(model)
    margin = SAFE_JOINT_MARGIN + (BIDIR_MIN_OFF if CHECK_BIDIR_SAFETY else 0.0)
    lo = lo_eff + margin
    hi = hi_eff - margin
    if GEN_QMIN is not None:
        lo = np.maximum(lo, np.asarray(GEN_QMIN, dtype=float))
    if GEN_QMAX is not None:
        hi = np.minimum(hi, np.asarray(GEN_QMAX, dtype=float))
    bad = np.where(lo >= hi)[0]
    if bad.size:
        raise SystemExit(
            "指定范围与安全限位没有交集："
            + ", ".join(f"{NAMES[i]} lo={lo[i]:.3f} hi={hi[i]:.3f}"
                        for i in bad)
        )
    return lo, hi


def cosine_sweep(t, center, amp, cycles, T):
    """慢速余弦扫掠的目标位形与速度。

    q_i(t) = center_i + amp_i·sin(2π·n_i·t/T)，t=0 时各关节在行程中点。
    返回 (q_des, qd_des)，shape (6,)。n_i 互素以去相关各关节激励。
    """
    w = 2.0 * np.pi * cycles / T
    phase = w * t
    q_des = center + amp * np.sin(phase)
    qd_des = amp * w * np.cos(phase)
    return q_des, qd_des


def gravity_torque(model, scratch, qpos, dof_adr):
    """当前位形下的纯重力矩（不含科氏力）。

    运动中 data.qfrc_bias = C(q,q̇)q̇ + g(q)，含科氏力；这里用 q̇=0 的
    scratch 跑一次 mj_forward，qfrc_bias 退化为纯重力 g(q)，与 Pinocchio
    computeGeneralizedGravity 一致，可直接喂静态辨识。
    """
    scratch.qpos[:] = qpos
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(model, scratch)
    return scratch.qfrc_bias[dof_adr].copy()


def fourier_coefficients(center, amp, period, n_harm, seed=0, n_check=4000):
    """生成随机傅里叶级数系数，保证 |q(t)-center| <= amp 且 q(0)=center。

    q(t) = center + Σ_k A_k sin(kωt) + B_k cos(kωt) - Σ_k B_k
    最后减去 Σ B_k 是为了让 t=0 时恰好从 center 出发，没有起始跳变。
    系数按 1/k 衰减，避免高次谐波带来过大的加速度。
    """
    rng = np.random.default_rng(seed)
    K = n_harm
    k = np.arange(1, K + 1, dtype=float)
    A = rng.uniform(-1.0, 1.0, (len(center), K)) / k
    B = rng.uniform(-1.0, 1.0, (len(center), K)) / k
    w = k * (2.0 * np.pi / period)

    # 先按峰值归一化，再检查是否超出振幅上限
    t = np.linspace(0.0, period, n_check, endpoint=False)
    S = np.sin(np.outer(t, w))
    C = np.cos(np.outer(t, w))
    shift = B.sum(axis=1)
    q = (center[None, :]
         + np.einsum("nk,jk->nj", S, A)
         + np.einsum("nk,jk->nj", C, B)
         - shift[None, :])
    peak = np.abs(q - center[None, :]).max(axis=0)
    scale = np.where(peak > amp, amp / np.maximum(peak, 1e-12), 1.0)
    A *= scale[:, None]
    B *= scale[:, None]
    shift = B.sum(axis=1)
    return A, B, shift, w


def eval_fourier(t, center, A, B, shift, w):
    """求 t 时刻的 q / qd / qdd（与 fourier_coefficients 一一对应）。"""
    s = np.sin(w * t)
    c = np.cos(w * t)
    q = (center
         + np.einsum("k,jk->j", s, A)
         + np.einsum("k,jk->j", c, B)
         - shift)
    qd = (np.einsum("k,jk->j", w * c, A)
          - np.einsum("k,jk->j", w * s, B))
    qdd = (-np.einsum("k,jk->j", (w * w) * s, A)
           - np.einsum("k,jk->j", (w * w) * c, B))
    return q, qd, qdd


def validate_trajectory(model, center, A, B, shift, w):
    """在整个周期上抽查位形：关节限位与安全过滤都不允许违反。"""
    scratch = mujoco.MjData(model)
    ids = _safety_ids(model)
    for t in np.linspace(0.0, DYN_PERIOD, 400, endpoint=False):
        q, _, _ = eval_fourier(t, center, A, B, shift, w)
        for i, name in enumerate(NAMES):
            jid = object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            lo, hi = model.jnt_range[jid]
            if not (lo <= q[i] <= hi):
                raise RuntimeError(
                    f"激励轨迹在 t={t:.2f}s 超出 {name} 限位 "
                    f"[{lo:.3f}, {hi:.3f}]：q={q[i]:.3f}"
                )
        scratch.qpos[:] = model.qpos0
        scratch.qpos[ids["arm_qpos"]] = q
        mujoco.mj_kinematics(model, scratch)
        bad = safety_violation(model, scratch) or self_collision_violation(q)
        if bad:
            raise RuntimeError(
                f"激励轨迹在 t={t:.2f}s 触发安全约束（{bad}），"
                f"请减小 DYN_AMP 或调整 DYN_CENTER"
            )


def make_dynamic_record(data, controls):
    """记录一个动态样本。

    tau_rb 是刚体力矩：执行器力矩扣掉关节粘性阻尼 kd*qd，正好等于
    Pinocchio 的 RNEA（M q̈ + C q̇ + G），可直接用于动态参数回归。
    """
    qpos_adr = [c[1] for c in controls]
    dof_adr = [c[2] for c in controls]
    kd = np.array([c[5] for c in controls])
    qvel = data.qvel[dof_adr].copy()
    tau_act = data.qfrc_actuator[dof_adr].copy()
    return {
        "time": float(data.time),
        "qpos": data.qpos[qpos_adr].copy(),
        "qvel": qvel,
        "qacc": data.qacc[dof_adr].copy(),
        "tau_act": tau_act,
        "tau_rb": tau_act - kd * qvel,
    }


def main_dynamic(headless=False):
    """动态激励采集：跟踪随机傅里叶轨迹，记录 q / qd / qdd / τ。

    与静态模式的区别：关节始终在动，回归子用完整的
    Y(q, q̇, q̈)，惯量张量和质量都能被激励，可辨识的基参数远多于静态。
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0

    data = mujoco.MjData(model)
    controls = setup_controls(model, data)

    # 激励中心/振幅按生成范围收窄（默认范围=模型限位，等于原行为）
    lo, hi = generate_ranges(model)
    center = np.clip(DYN_CENTER, lo, hi)
    amp_max = np.minimum(DYN_AMP, np.minimum(center - lo, hi - center))

    A, B, shift, w = None, None, None, None
    amp_scale = 1.0
    for _ in range(12):
        A, B, shift, w = fourier_coefficients(
            center, amp_max * amp_scale, DYN_PERIOD, DYN_HARMONICS, DYN_SEED
        )
        try:
            validate_trajectory(model, center, A, B, shift, w)
            break
        except RuntimeError as exc:
            print(f"[warn] 激励轨迹不安全（{exc}），振幅缩小 10% 重试")
            amp_scale *= 0.9
    else:
        raise RuntimeError("多次缩小振幅后仍无法生成安全轨迹，请调整 DYN_CENTER")
    if amp_scale != 1.0:
        print(f"激励振幅最终缩放为 {amp_scale:.2f}×")

    # 从轨迹起点（center）开始，避免第一帧的位形跳变
    for i, (_, qpos_id, _, _, _, _) in enumerate(controls):
        data.qpos[qpos_id] = center[i]
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    sample_every = max(1, int(round(DYN_SAMPLE_DT / dt)))
    t_end = DYN_WARMUP + DYN_DURATION
    print(f"动态激励: 周期 {DYN_PERIOD:.0f}s × {DYN_DURATION / DYN_PERIOD:.0f} 个周期，"
          f"采样 {DYN_SAMPLE_DT:.3f}s，"
          f"预计 {t_end:.0f}s 仿真时间")

    header = (
        ["time"]
        + [f"q_{n}" for n in NAMES]
        + [f"qd_{n}" for n in NAMES]
        + [f"qdd_{n}" for n in NAMES]
        + [f"tau_act_{n}" for n in NAMES]
        + [f"tau_rb_{n}" for n in NAMES]
    )

    records = []
    step_count = 0
    rne = np.zeros(model.nv)
    viewer_ctx = (nullcontext(None) if headless
                  else mujoco.viewer.launch_passive(model, data))

    DYN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DYN_CSV_PATH, "w", newline="", encoding="utf-8") as f, viewer_ctx as viewer:
        writer = csv.writer(f)
        writer.writerow(header)

        while data.time + 1e-9 < t_end:
            if viewer is not None and not viewer.is_running():
                break

            q_des, qd_des, qdd_des = eval_fourier(
                data.time, center, A, B, shift, w
            )

            # 逆动力学前馈：把期望 qdd 临时写进 qacc，用 RNEA 求所需力矩
            qacc_save = data.qacc.copy()
            data.qacc[:] = qdd_des
            mujoco.mj_rne(model, data, 1, rne)
            data.qacc[:] = qacc_save

            for i, (_, qpos_id, dof_id, actuator_id, kp, kd) in enumerate(controls):
                # 与静态模式同形式：kp 比例项 + kd*期望速度（抵消隐式阻尼）
                # + 逆动力学前馈。
                data.ctrl[actuator_id] = (
                    kp * (q_des[i] - data.qpos[qpos_id])
                    + kd * qd_des[i]
                    + rne[dof_id]
                )

            mujoco.mj_step(model, data)
            step_count += 1

            if data.time >= DYN_WARMUP and step_count % sample_every == 0:
                # 让 qacc 与当前 q/q̇/ctrl 严格一致，再采样
                mujoco.mj_forward(model, data)
                if constrained_joints(data, controls):
                    continue
                rec = make_dynamic_record(data, controls)
                records.append(rec)
                writer.writerow([
                    rec["time"],
                    *rec["qpos"], *rec["qvel"], *rec["qacc"],
                    *rec["tau_act"], *rec["tau_rb"],
                ])
                f.flush()
                if len(records) % 100 == 0:
                    print(f"[{len(records):4d}] t={data.time:7.2f} "
                          f"|qd|max={np.abs(rec['qvel']).max():.2f} "
                          f"|qdd|max={np.abs(rec['qacc']).max():.1f} "
                          f"|tau|max={np.abs(rec['tau_act']).max():.2f}")

            if viewer is not None and step_count % SYNC_EVERY == 0:
                viewer.sync()

    if records:
        np.savez(
            DYN_NPZ_PATH,
            time=np.array([r["time"] for r in records]),
            qpos=np.stack([r["qpos"] for r in records]),
            qvel=np.stack([r["qvel"] for r in records]),
            qacc=np.stack([r["qacc"] for r in records]),
            tau_act=np.stack([r["tau_act"] for r in records]),
            tau_rb=np.stack([r["tau_rb"] for r in records]),
            names=np.array(NAMES),
        )
        print(f"saved {len(records)} records -> "
              f"{DYN_CSV_PATH.name} / {DYN_NPZ_PATH.name}")
    else:
        print("没有记录到动态样本")


def main(headless=False):
    """拉丁超立方静态采集（默认）：逐位形保持，等静止后采样。

    与余弦扫掠的区别：每个位形停住再采样，q̇ 真正 ≈0。位形由拉丁超
    立方生成（各关节独立铺开、去相关），并经过安全过滤。tau_bias 仍用
    q̇=0 的 scratch 算纯重力，可直接喂静态辨识。
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0

    data = mujoco.MjData(model)
    controls = setup_controls(model, data)
    lo_eff, hi_eff = effective_limits(model)
    lo, hi = generate_ranges(model)
    center = 0.5 * (lo + hi)

    print(f"安全策略: 限位余量={SAFE_JOINT_MARGIN:.2f}rad, "
          f"末端高度=[{BASE_TOP_Z:.2f}, {f'{MAX_TOOL_Z:.2f}' if MAX_TOOL_Z is not None else '∞'}]m, "
          f"桌面净空={TABLE_SAFE_Z:.2f}m, "
          f"最大伸出={f'{MAX_REACH_R:.2f}m' if MAX_REACH_R is not None else '不限'}, "
          f"底座禁区(r<{BASE_GUARD_R:.2f}m,z<{BASE_GUARD_Z:.2f}m), "
          f"自碰撞阈值={f'{SELF_COLLISION_TOL*1000:.0f}mm' if SELF_COLLISION_TOL is not None else '关'}, "
          f"双向预偏移校验={'开' if CHECK_BIDIR_SAFETY else '关'}")
    print("生成范围 (rad): " + ", ".join(
        f"{n}[{lo[i]:.2f},{hi[i]:.2f}]" for i, n in enumerate(NAMES)
    ))

    orders = build_lhs_orders(
        model, LHS_N_POSE, LHS_T_HOLD, lo, hi, seed=LHS_SEED,
        lo_eff=lo_eff, hi_eff=hi_eff,
    )
    t_end = orders[-1].time + LHS_T_HOLD
    print(f"拉丁超立方: {LHS_N_POSE} 个位形，每个保持 {LHS_T_HOLD:.1f}s，"
          f"静止判据 |q̇|<{SETTLE_VEL:g} 连续 {SETTLE_STEPS} 步，"
          f"预计 {t_end:.0f}s 仿真时间")

    # 从行程中点出发，避免第一帧位形跳变
    for i, (_, qpos_id, _, _, _, _) in enumerate(controls):
        data.qpos[qpos_id] = center[i]
    mujoco.mj_forward(model, data)

    scratch = mujoco.MjData(model)
    qpos_adr = [c[1] for c in controls]
    dof_adr = [c[2] for c in controls]

    header = (
        ["time"]
        + [f"q_{n}" for n in NAMES]
        + [f"qd_{n}" for n in NAMES]
        + [f"tau_bias_{n}" for n in NAMES]
        + [f"tau_act_{n}" for n in NAMES]
    )

    records = []
    step_count = 0
    n_skip_safety = 0
    n_skip_constr = 0
    n_timeout = 0
    order_idx = 0
    pose_t0 = 0.0
    settled = 0
    sampled = False
    viewer_ctx = (nullcontext(None) if headless
                  else mujoco.viewer.launch_passive(model, data))

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f, \
            viewer_ctx as viewer:
        writer = csv.writer(f)
        writer.writerow(header)

        while order_idx < len(orders):
            if viewer is not None and not viewer.is_running():
                break

            # 已采样（或超时）才切到下一个位形
            if sampled or (data.time - pose_t0) > LHS_T_MAX:
                if not sampled:
                    n_timeout += 1
                order_idx += 1
                pose_t0 = data.time
                settled = 0
                sampled = False
                continue

            cur = orders[order_idx]
            apply_joint_position_control(
                data, controls, cur.position, cur.velocity
            )
            mujoco.mj_step(model, data)
            step_count += 1

            # 静止判据：|q̇| 足够小并持续 SETTLE_STEPS 步
            if np.abs(data.qvel[dof_adr]).max() < SETTLE_VEL:
                settled += 1
            else:
                settled = 0

            if settled >= SETTLE_STEPS and not sampled:
                sampled = True           # 每个位形只处理一次
                if constrained_joints(data, controls):
                    n_skip_constr += 1
                elif SWEEP_ENFORCE_SAFETY and (
                    safety_violation(model, data)
                    or self_collision_violation(data.qpos[qpos_adr])
                ):
                    n_skip_safety += 1
                else:
                    rec = {
                        "time": float(data.time),
                        "qpos": data.qpos[qpos_adr].copy(),
                        "qvel": data.qvel[dof_adr].copy(),
                        "tau_bias": gravity_torque(
                            model, scratch, data.qpos, dof_adr
                        ),
                        "tau_act": data.qfrc_actuator[dof_adr].copy(),
                    }
                    records.append(rec)
                    writer.writerow([
                        rec["time"],
                        *rec["qpos"], *rec["qvel"],
                        *rec["tau_bias"], *rec["tau_act"],
                    ])
                    f.flush()
                    if len(records) % 10 == 0:
                        mismatch = float(
                            np.abs(rec["tau_bias"] - rec["tau_act"]).max()
                        )
                        print(f"[{len(records):4d}] t={data.time:7.2f} "
                              f"|qd|max={np.abs(rec['qvel']).max():.2e} "
                              f"|tb-ta|={mismatch:.2e}")

            if viewer is not None and step_count % SYNC_EVERY == 0:
                viewer.sync()
                if not viewer.is_running():
                    break

    print(f"采样 {len(records)} 条；跳过 不安全 {n_skip_safety}、"
          f"约束 {n_skip_constr}、超时 {n_timeout} 条")
    if records:
        np.savez(
            NPZ_PATH,
            time=np.array([r["time"] for r in records]),
            qpos=np.stack([r["qpos"] for r in records]),
            qvel=np.stack([r["qvel"] for r in records]),
            tau_bias=np.stack([r["tau_bias"] for r in records]),
            tau_act=np.stack([r["tau_act"] for r in records]),
            names=np.array(NAMES),
        )
        print(f"saved {len(records)} records -> "
              f"{CSV_PATH.name} / {NPZ_PATH.name}")
    else:
        print("没有记录到样本")


def main_sweep(headless=False):
    """慢速余弦扫掠采集静态数据（--sweep 模式）。

    各关节按互素周期的余弦在 URDF 完整限位内慢速扫掠，连续运动、按间隔
    采样。tau_bias 用 q̇=0 的 scratch 计算纯重力（运动中 qfrc_bias 含科氏力），
    与 Pinocchio 重力矩一致，直接喂 parse_parameter.py 的 QR 辨识。
    不安全位形（真机危险）按 SWEEP_ENFORCE_SAFETY 跳过记录。
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0

    data = mujoco.MjData(model)
    controls = setup_controls(model, data)

    # URDF 完整关节范围（再叠加 --qmin/--qmax/--hw-config 的收窄）
    lo, hi = generate_ranges(model)
    center = 0.5 * (lo + hi)
    amp = 0.5 * (hi - lo)
    cycles = np.array([SWEEP_CYCLES[n] for n in NAMES], dtype=np.float64)
    max_qd = float(np.max(amp * 2.0 * np.pi * cycles / SWEEP_DURATION))

    # 从行程中点出发，避免第一帧位形跳变
    for i, (_, qpos_id, _, _, _, _) in enumerate(controls):
        data.qpos[qpos_id] = center[i]
    mujoco.mj_forward(model, data)   # 初始化 qfrc_bias，供重力前馈使用

    scratch = mujoco.MjData(model)
    qpos_adr = [c[1] for c in controls]
    dof_adr = [c[2] for c in controls]

    dt = float(model.opt.timestep)
    sample_every = max(1, int(round(SWEEP_SAMPLE_DT / dt)))
    t_end = SWEEP_WARMUP + SWEEP_DURATION
    print(f"余弦扫掠: 范围=URDF限位，时长 {SWEEP_DURATION:.0f}s + "
          f"{SWEEP_WARMUP}s 起步，周期数 {dict(SWEEP_CYCLES)}，"
          f"最大关节速度 ≈ {max_qd:.2f} rad/s，"
          f"采样 {SWEEP_SAMPLE_DT:.3f}s，预计 {t_end:.0f}s 仿真时间")
    print(f"  关节范围 (rad): " +
          ", ".join(f"{n}[{lo[i]:.2f},{hi[i]:.2f}]"
                    for i, n in enumerate(NAMES)))

    header = (
        ["time"]
        + [f"q_{n}" for n in NAMES]
        + [f"qd_{n}" for n in NAMES]
        + [f"tau_bias_{n}" for n in NAMES]
        + [f"tau_act_{n}" for n in NAMES]
    )

    records = []
    step_count = 0
    n_skip_safety = 0
    n_skip_constr = 0
    viewer_ctx = (nullcontext(None) if headless
                  else mujoco.viewer.launch_passive(model, data))

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f, \
            viewer_ctx as viewer:
        writer = csv.writer(f)
        writer.writerow(header)

        while data.time + 1e-9 < t_end:
            if viewer is not None and not viewer.is_running():
                break

            q_des, qd_des = cosine_sweep(
                data.time, center, amp, cycles, SWEEP_DURATION
            )
            apply_joint_position_control(data, controls, q_des, qd_des)
            mujoco.mj_step(model, data)
            step_count += 1

            if data.time >= SWEEP_WARMUP and step_count % sample_every == 0:
                # 顶在限位/接触上的样本丢弃
                if constrained_joints(data, controls):
                    n_skip_constr += 1
                    continue
                # 不安全位形丢弃（真机危险）
                if SWEEP_ENFORCE_SAFETY:
                    unsafe = (
                        safety_violation(model, data)
                        or self_collision_violation(data.qpos[qpos_adr])
                    )
                    if unsafe:
                        n_skip_safety += 1
                        continue
                rec = {
                    "time": float(data.time),
                    "qpos": data.qpos[qpos_adr].copy(),
                    "qvel": data.qvel[dof_adr].copy(),
                    "tau_bias": gravity_torque(
                        model, scratch, data.qpos, dof_adr
                    ),
                    "tau_act": data.qfrc_actuator[dof_adr].copy(),
                }
                records.append(rec)
                writer.writerow([
                    rec["time"],
                    *rec["qpos"], *rec["qvel"],
                    *rec["tau_bias"], *rec["tau_act"],
                ])
                f.flush()
                if len(records) % 100 == 0:
                    mismatch = float(
                        np.abs(rec["tau_bias"] - rec["tau_act"]).max()
                    )
                    print(f"[{len(records):4d}] t={data.time:7.2f} "
                          f"|qd|max={np.abs(rec['qvel']).max():.3f} "
                          f"|tb-ta|={mismatch:.2e}")

            if viewer is not None and step_count % SYNC_EVERY == 0:
                viewer.sync()
                if not viewer.is_running():
                    break

    print(f"采样 {len(records)} 条；跳过 不安全 {n_skip_safety}、"
          f"约束 {n_skip_constr} 条")
    if records:
        np.savez(
            NPZ_PATH,
            time=np.array([r["time"] for r in records]),
            qpos=np.stack([r["qpos"] for r in records]),
            qvel=np.stack([r["qvel"] for r in records]),
            tau_bias=np.stack([r["tau_bias"] for r in records]),
            tau_act=np.stack([r["tau_act"] for r in records]),
            names=np.array(NAMES),
        )
        print(f"saved {len(records)} records -> {CSV_PATH.name} / {NPZ_PATH.name}")
    else:
        print("没有记录到样本")


if __name__ == "__main__":
    args = sys.argv[1:]

    def arg_value(flag, default=None):
        """支持 --flag value 和 --flag=value 两种写法。"""
        for i, token in enumerate(args):
            if token == flag and i + 1 < len(args):
                return args[i + 1]
            if token.startswith(flag + "="):
                return token.split("=", 1)[1]
        return default

    model_name = arg_value("--model", "rs")
    select_model(model_name)
    print(f"模型: {model_name} -> {MODEL_PATH}")

    # 生成位形的关节范围（可选）：--qmin/--qmax 直接给 6 个数，
    # --hw-config 读电机 yaml 的 posmin/posmax，二者都只会收窄、不会放宽。
    def _num_list(text):
        if text is None:
            return None
        values = [float(x) for x in text.replace(" ", "").split(",")]
        if len(values) != len(NAMES):
            raise SystemExit(
                f"范围需要 {len(NAMES)} 个数（逗号分隔），收到 {len(values)} 个")
        return values

    GEN_QMIN = _num_list(arg_value("--qmin"))
    GEN_QMAX = _num_list(arg_value("--qmax"))
    hw_config = arg_value("--hw-config")
    if hw_config:
        HW_QMIN, HW_QMAX = load_motor_limits(hw_config)

    # 可选覆盖安全策略阈值
    jmargin = arg_value("--joint-margin")
    if jmargin is not None:
        SAFE_JOINT_MARGIN = float(jmargin)
    minz = arg_value("--min-z")
    if minz is not None:
        BASE_TOP_Z = float(minz)
    maxz = arg_value("--max-z")
    if maxz is not None:
        val = float(maxz)
        MAX_TOOL_Z = None if val <= 0.0 else val
    mreach = arg_value("--max-reach")
    if mreach is not None:
        val = float(mreach)
        MAX_REACH_R = None if val <= 0.0 else val
    cdist = arg_value("--collision-dist")
    if cdist is not None:
        SELF_COLLISION_TOL = float(cdist)
    if "--no-collision" in args:
        SELF_COLLISION_TOL = None
    if "--no-bidir-check" in args:
        CHECK_BIDIR_SAFETY = False

    # 调试用：覆盖静态位形数量，正式采集不要传这个参数
    poses = arg_value("--poses")
    if poses is not None:
        LHS_N_POSE = int(poses)
        print(f"LHS 位形数量已覆盖为 {LHS_N_POSE}")

    headless = "--headless" in args
    if "--dynamic" in args:
        main_dynamic(headless=headless)
    elif "--sweep" in args:
        main_sweep(headless=headless)
    else:
        main(headless=headless)