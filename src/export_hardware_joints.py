from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_arm_joint_generator as R

ROOT = Path(__file__).resolve().parent.parent

# 基参数秩检查用的 URDF（只用到运动学，惯性用不到）
URDF_BY_MODEL = {
    "rs": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
    "dm": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
}

# 实机限位 yaml（--hw-config 的默认值），与电机控制器用的是同一份
HW_CONFIG_BY_MODEL = {
    "rs": ROOT / "config" / "rebotRS.yaml",
    "dm": ROOT / "config" / "rebotDM.yaml",
}

# 五次多项式 s(τ)=10τ³-15τ⁴+6τ⁵ 的峰值导数（τ∈[0,1]）
QUINTIC_VMAX = 1.875
QUINTIC_AMAX = 5.773502691896258  # max |s''|


def load_hw_limits(path):
    """从电机配置 yaml 读 6 个关节的 posmin/posmax。

    只取 motor_can_id 1..6；第 7 个（夹爪）不参与。
    """
    import yaml  # rebotArm_handle 也用它，环境里已有

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lo = np.full(6, -np.inf)
    hi = np.full(6, np.inf)
    for joint in cfg["joints"]:
        k = int(joint["motor_can_id"]) - 1
        if 0 <= k < 6:
            lo[k] = float(joint["posmin"])
            hi[k] = float(joint["posmax"])
    return lo, hi


def load_model():
    model = mujoco.MjModel.from_xml_path(str(R.MODEL_PATH))
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    return model


class SafetyChecker:
    """关节限位 + 笛卡尔安全包络 + 自碰撞检查。

    hw_limits 可选，形如 (lo[6], hi[6])，用于把实机 yaml 的 posmin/posmax
    与模型限位取交集。实机控制器会把超限的指令静默夹紧，计划里一旦有
    这样的点，机械臂停下的位形就不是计划位形了。

    collision_tol 为自碰撞穿透阈值 (m)，None 表示关闭。父子连杆之间的
    重叠（如 base_link↔link1 那 3 mm 的 CAD 重叠）一律忽略。
    """

    def __init__(self, model, margin, hw_limits=None, collision_tol=0.005):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.margin = float(margin)
        self.names = list(R.NAMES[:6])
        jids = [R.object_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                for n in self.names]
        self.lo = np.array([model.jnt_range[j, 0] for j in jids])
        self.hi = np.array([model.jnt_range[j, 1] for j in jids])
        self.hw_limited = hw_limits is not None
        if self.hw_limited:
            self.lo = np.maximum(self.lo, np.asarray(hw_limits[0], float))
            self.hi = np.minimum(self.hi, np.asarray(hw_limits[1], float))

        # 自碰撞检查用另一份模型：load_model() 把 contype/conaffinity 清零了，
        # 那份模型永远不会产生接触。
        self.collision_tol = collision_tol
        if collision_tol is not None:
            self.coll_model = mujoco.MjModel.from_xml_path(str(R.MODEL_PATH))
            self.coll_data = mujoco.MjData(self.coll_model)
            self.arm_qpos = np.asarray(
                R._safety_ids(model)["arm_qpos"], dtype=int)
            self.body_names = [
                mujoco.mj_id2name(self.coll_model, mujoco.mjtObj.mjOBJ_BODY, i)
                for i in range(self.coll_model.nbody)
            ]
            self.adjacent = {
                frozenset((i, int(self.coll_model.body_parentid[i])))
                for i in range(self.coll_model.nbody)
            }

    def limit_note(self, q):
        bad = []
        for i, (v, lo, hi) in enumerate(zip(q, self.lo, self.hi)):
            if v < lo + self.margin:
                bad.append(f"{self.names[i]}={v:.3f}<{lo + self.margin:.3f}")
            elif v > hi - self.margin:
                bad.append(f"{self.names[i]}={v:.3f}>{hi - self.margin:.3f}")
        return "、".join(bad)

    def cart_note(self, q):
        return R.pose_safety_violation(self.model, self.scratch, q)

    def collision_note(self, q):
        """返回穿透超过阈值的非相邻连杆对；无碰撞返回空串。"""
        if self.collision_tol is None:
            return ""
        d = self.coll_data
        d.qpos[:] = self.coll_model.qpos0
        d.qpos[self.arm_qpos] = q
        mujoco.mj_kinematics(self.coll_model, d)
        mujoco.mj_collision(self.coll_model, d)
        bad = {}
        for c in d.contact[:d.ncon]:
            b1 = int(self.coll_model.geom_bodyid[c.geom1])
            b2 = int(self.coll_model.geom_bodyid[c.geom2])
            if frozenset((b1, b2)) in self.adjacent:
                continue
            if c.dist < -self.collision_tol:
                key = tuple(sorted((self.body_names[b1], self.body_names[b2])))
                bad[key] = min(bad.get(key, 0.0), float(c.dist))
        if not bad:
            return ""
        worst = sorted(bad.items(), key=lambda kv: kv[1])[:3]
        return "碰撞 " + "、".join(
            f"{a}↔{b} {dep * 1000:.0f}mm" for (a, b), dep in worst)

    def check(self, q):
        notes = [n for n in (self.limit_note(q), self.cart_note(q),
                             self.collision_note(q)) if n]
        return (not notes), "；".join(notes)

    def segment_safe(self, q0, q1, step=0.05):
        """检查关节空间直线段上的所有点（含端点）。"""
        d = np.max(np.abs(q1 - q0))
        n = max(2, int(np.ceil(d / step)) + 1)
        for s in np.linspace(0.0, 1.0, n):
            if not self.check(q0 + s * (q1 - q0))[0]:
                return False
        return True

    def limit_margin(self, q):
        """到最近限位的距离（rad）。"""
        return float(np.min(np.minimum(q - self.lo, self.hi - q)))


def plan_safe_path(qs, checker, span, step=0.01):
    """在安全连接图上贪心找一条尽量长的路径。

    边 (i,j) 安全 = 关节空间直线段全程通过限位与笛卡尔检查。
    返回 (path, unreachable_indices, n_safe_edges)。
    """
    n = len(qs)
    cache = {}
    n_edges = 0

    def safe(i, j):
        nonlocal n_edges
        key = (i, j) if i < j else (j, i)
        if key not in cache:
            ok = checker.segment_safe(qs[i], qs[j], step=step)
            cache[key] = ok
            if ok:
                n_edges += 1
        return cache[key]

    def greedy(start):
        visited = {start}
        path = [start]
        cur = start
        while True:
            cand = []
            for j in range(n):
                if j in visited or not safe(cur, j):
                    continue
                # 已访问邻居越少越优先（Warnsdorff 启发式），再按距离
                deg = sum(1 for k in range(n)
                          if k not in visited and k != j and safe(j, k))
                dist = float(np.linalg.norm((qs[j] - qs[cur]) / span))
                cand.append((deg, dist, j))
            if not cand:
                break
            _, _, nxt = min(cand)
            visited.add(nxt)
            path.append(nxt)
            cur = nxt
        return path

    best = []
    step_report = max(1, n // 10)
    for k, start in enumerate(range(n)):
        p = greedy(start)
        if len(p) > len(best):
            best = p
        if len(best) == n:
            break
        if (k + 1) % step_report == 0:
            print(f"[静态] 路径规划 {k + 1}/{n} 起点，"
                  f"已评估安全连接 {n_edges} 条", flush=True)
    unvisited = [i for i in range(n) if i not in set(best)]
    return best, unvisited, n_edges


def path_length(qs, span):
    """归一化关节空间总路程（各段最大关节位移的和）。"""
    if len(qs) < 2:
        return 0.0
    return float(sum(
        np.abs(qs[k + 1] - qs[k]).max() / np.maximum(span, 1e-9).max()
        for k in range(len(qs) - 1)))


def max_jump(qs):
    """相邻位形之间的最大单关节跳变 (rad)。"""
    if len(qs) < 2:
        return 0.0
    return float(np.abs(np.diff(qs, axis=0)).max())


def two_opt_path(path, qs, checker, span, step=0.01, max_rounds=20):
    """在安全连接图上做 2-opt，缩短相邻位形之间的跳变。

    plan_safe_path 的贪心目标是"位形尽量多"，不关心路程，所以相邻两点
    可能跨好几个弧度。2-opt 反转一段子路径：段内的边集合不变（仍然安全），
    只需检查新接上的两条边，因此重排后每条相邻段仍通过全部安全检查。
    """
    path = list(path)
    cache = {}

    def seg_safe(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = checker.segment_safe(qs[a], qs[b], step=step)
        return cache[key]

    def dist(a, b):
        return float(np.linalg.norm((qs[a] - qs[b]) / span))

    for _ in range(max_rounds):
        improved = False
        n = len(path)
        for i in range(n - 1):
            for j in range(i + 2, n):
                a, b = path[i], path[i + 1]
                c = path[j]
                tail = path[j + 1] if j + 1 < n else None
                old = dist(a, b) + (dist(c, tail) if tail is not None else 0.0)
                new = dist(a, c) + (dist(b, tail) if tail is not None else 0.0)
                if new >= old - 1e-9:
                    continue
                if not seg_safe(a, c):
                    continue
                if tail is not None and not seg_safe(b, tail):
                    continue
                path[i + 1:j + 1] = path[i + 1:j + 1][::-1]
                improved = True
        if not improved:
            break
    return path


def quintic_rows(q0, q1, T, dt, t0, waypoint):
    """五次多项式从 q0 到 q1，返回 (t, phase, q, qd) 列表。"""
    d = np.asarray(q1) - np.asarray(q0)
    n = max(1, int(np.ceil(T / dt)))
    h = T / n
    rows = []
    for k in range(1, n + 1):
        tau = k / n
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        sd = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
        rows.append((t0 + k * h, "move", waypoint,
                     q0 + s * d, sd * d / T))
    return rows


def hold_rows(q, T, dt, t0, waypoint):
    q = np.asarray(q, dtype=float)
    n = max(1, int(round(T / dt)))
    h = T / n
    return [(t0 + k * h, "hold", waypoint, q, np.zeros(6))
            for k in range(1, n + 1)]


def build_static_trajectory(qs_path, checker, hold, dt, vmax, amax,
                            return_home, t_min=0.5):
    """按安全路径生成稠密静态轨迹。返回 rows、统计和是否回到起点。"""
    rows = [(0.0, "hold", 0, np.asarray(qs_path[0], dtype=float),
             np.zeros(6))]
    rows.extend(hold_rows(qs_path[0], hold, dt, 0.0, 0))
    t = rows[-1][0]
    max_v, max_a = 0.0, 0.0
    for k in range(1, len(qs_path)):
        q0, q1 = qs_path[k - 1], qs_path[k]
        dmax = float(np.max(np.abs(q1 - q0)))
        T = max(t_min,
                QUINTIC_VMAX * dmax / vmax,
                np.sqrt(QUINTIC_AMAX * dmax / amax))
        mv = quintic_rows(q0, q1, T, dt, t, k)
        rows.extend(mv)
        t = rows[-1][0]
        hd = hold_rows(q1, hold, dt, t, k)
        rows.extend(hd)
        t = rows[-1][0]
    returned = False
    if (return_home and len(qs_path) > 1
            and checker.segment_safe(qs_path[-1], qs_path[0], step=0.01)):
        q0, q1 = qs_path[-1], qs_path[0]
        dmax = float(np.max(np.abs(q1 - q0)))
        T = max(t_min,
                QUINTIC_VMAX * dmax / vmax,
                np.sqrt(QUINTIC_AMAX * dmax / amax))
        rows.extend(quintic_rows(q0, q1, T, dt, t, len(qs_path)))
        t = rows[-1][0]
        rows.extend(hold_rows(q1, hold, dt, t, len(qs_path)))
        returned = True
    qd = np.array([r[4] for r in rows])
    if len(rows) > 2:
        tt = np.array([r[0] for r in rows])
        max_v = float(np.max(np.abs(qd)))
        max_a = float(np.max(np.abs(np.diff(qd, axis=0)
                                    / np.diff(tt)[:, None])))
    return rows, max_v, max_a, returned


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def joint_header(prefix="q"):
    return [f"{prefix}_{n}" for n in R.NAMES[:6]]


def export_static(args, out_dir):
    d = np.load(args.static_npz)
    q_all = np.asarray(d["qpos"], dtype=float)
    names = [str(x) for x in d["names"]] if "names" in d else list(R.NAMES)
    model = load_model()
    checker = SafetyChecker(model, args.joint_margin, args.hw_limits,
                            args.collision_tol)
    span = checker.hi - checker.lo

    # 1) 逐位形安全检查
    verdicts = []
    safe_idx = []
    for i, q in enumerate(q_all):
        ok, note = checker.check(q)
        verdicts.append((i, ok, note))
        if ok:
            safe_idx.append(i)
    q_safe = q_all[safe_idx]
    print(f"[静态] 位形 {len(q_all)} 个，通过安全检查 {len(q_safe)} 个")

    # 位形太多时路径规划是 O(n²) 段检查，会非常慢；可按需均匀抽样
    if args.max_waypoints and len(q_safe) > args.max_waypoints:
        keep = np.unique(np.linspace(0, len(q_safe) - 1,
                                     args.max_waypoints).astype(int))
        q_safe = q_safe[keep]
        safe_idx = [safe_idx[i] for i in keep]
        print(f"[静态] 均匀抽取 {len(q_safe)} 个位形参与路径规划")

    prefix = f"{args.model}_hw_static"
    write_csv(
        out_dir / f"{prefix}_waypoints.csv",
        ["source_index", "safe", "note"] + joint_header(),
        [[v[0], int(v[1]), v[2], *q_all[v[0]]] for v in verdicts],
    )
    if len(q_safe) == 0:
        (out_dir / f"{prefix}_report.txt").write_text(
            f"原始位形 {len(q_all)} 个，全部未通过安全检查，未生成轨迹。\n",
            encoding="utf-8")
        print("[静态] 没有安全位形，未生成轨迹")
        return False

    # 2) 规划安全路径（相邻位形之间整条直线段都要安全）
    path, unvisited, n_edges = plan_safe_path(q_safe, checker, span)
    q_path = q_safe[path]
    len_before, jump_before = path_length(q_path, span), max_jump(q_path)

    # 2.5) 2-opt 重排：保持每条相邻段仍安全，同时缩短总路程、压低跳变
    path = two_opt_path(path, q_safe, checker, span)
    q_path = q_safe[path]
    len_after, jump_after = path_length(q_path, span), max_jump(q_path)
    src_path = [safe_idx[i] for i in path]

    # 2.75) --force-special：把满足 j2≈0 & j3<-1.57 & j4<0 的安全位形，
    #       即使路径规划连不上，也强制追加到计划末尾。
    force_special_idx = []
    if args.force_special:
        force_special_idx = [i for i in unvisited
                             if R._special_region(q_safe[i])]
        if force_special_idx:
            q_path = q_safe[path + force_special_idx]
            src_path = [safe_idx[i] for i in path + force_special_idx]
            print(f"[静态] 强制追加特殊区（j2≈0 & j3<-1.57 & j4<0）位形 "
                  f"{len(force_special_idx)} 个：源下标 "
                  f"{[safe_idx[i] for i in force_special_idx]}；"
                  f"这些位形不参与过渡段安全检查")
    print(f"[静态] 安全连接 {n_edges} 条；可连通位形 {len(path)}/{len(q_safe)}")
    print(f"[静态] 2-opt 重排：总路程 {len_before:.1f} -> {len_after:.1f}"
          f"（归一化）；最大单关节跳变 {jump_before:.2f} -> {jump_after:.2f} rad")
    if unvisited:
        print(f"[静态] 无法安全接入、已跳过的位形（原数据下标）："
              f"{[safe_idx[i] for i in unvisited]}")

    # 3) 生成轨迹并复核每一个稠密点
    rows, max_v, max_a, returned = build_static_trajectory(
        q_path, checker, args.hold, args.sample_dt,
        args.vmax, args.amax, args.return_home)
    bad = []
    min_margin = float("inf")
    for r in rows:
        ok, note = checker.check(r[3])
        min_margin = min(min_margin, checker.limit_margin(r[3]))
        if not ok:
            bad.append((r[0], r[1], r[2], note))

    # 4) 规划后的位形还能不能支撑 10 个重力基参数
    rank = None
    try:
        from param_id.base_params import select_base_columns
        from param_id.regressor import build_static_Y
        from param_id.robot_model import build_model
        pm, pdata, _, _ = build_model(args.urdf)
        Y = build_static_Y(pm, pdata, q_path, np.zeros_like(q_path))
        _, rank, _ = select_base_columns(Y[:, :4 * (pm.njoints - 1)])
    except Exception as exc:  # pragma: no cover - 仅报告用
        print(f"[静态] 跳过基参数秩检查: {exc}")

    traj_rows = [[r[0], r[1], r[2], *r[3], *r[4]] for r in rows]
    write_csv(out_dir / f"{prefix}_trajectory.csv",
              ["time", "phase", "waypoint"] + joint_header()
              + joint_header("qd"), traj_rows)
    write_csv(out_dir / f"{prefix}_plan.csv",
              ["order", "source_index"] + joint_header(),
              [[k, src_path[k], *q_path[k]] for k in range(len(q_path))])

    lines = [
        "静态关节数据安全报告",
        "=" * 60,
        f"数据文件        : {args.static_npz}",
        f"原始位形数      : {len(q_all)}",
        f"通过安全检查    : {len(q_safe)}",
        f"关节限位余量    : {args.joint_margin:.3f} rad",
        f"实机限位约束    : " + (
            f"是（{args.hw_config}）" if args.hw_limits is not None else "否"),
        f"自碰撞检查      : " + (
            f"穿透 > {args.collision_tol * 1000:.0f} mm 剔除"
            if args.collision_tol is not None else "关闭"),
        f"安全策略        : 末端高度 [{R.BASE_TOP_Z:.2f}, "
        f"{f'{R.MAX_TOOL_Z:.2f}' if R.MAX_TOOL_Z is not None else '∞'}] m，"
        f"桌面净空 {R.TABLE_SAFE_Z:.2f} m，"
        f"最大伸出 {f'{R.MAX_REACH_R:.2f} m' if R.MAX_REACH_R is not None else '不限'}",
        f"安全连接边数    : {n_edges}",
        f"可连通位形      : {len(path)}/{len(q_safe)}",
        f"2-opt 重排      : 总路程 {len_before:.1f} -> {len_after:.1f}（归一化）；"
        f"最大跳变 {jump_before:.2f} -> {jump_after:.2f} rad",
        f"跳过位形(源下标): {[safe_idx[i] for i in unvisited]}",
        f"强制追加特殊区  : {len(force_special_idx)}"
        + (f"（源下标 {[safe_idx[i] for i in force_special_idx]}）"
           if force_special_idx else ""),
        f"轨迹总时长      : {rows[-1][0]:.2f} s",
        f"每点保持时间    : {args.hold:.2f} s",
        f"最大关节速度    : {max_v:.3f} rad/s (上限 {args.vmax:.3f})",
        f"最大关节加速度  : {max_a:.3f} rad/s² (上限 {args.amax:.3f})",
        f"最小限位余量    : {min_margin:.3f} rad",
        f"稠密点安全违规  : {len(bad)}",
        f"末尾回到起点    : {'是' if returned else '否（该段不安全，已省略）'}",
    ]
    if rank is not None:
        lines.append(f"规划位形重力秩  : {rank}（目标 10）")
    if bad:
        lines.append("")
        lines.append("违规点：")
        lines.extend(f"  t={b[0]:.3f}s {b[1]} wp{b[2]}: {b[3]}"
                     for b in bad[:20])
    lines += [
        "",
        "说明：",
        "1. 安全检查只覆盖关节限位和 run_mujoco.py 里的笛卡尔包络",
        "   （工具点半径/高度、小臂后仰），不检查自碰撞、线缆和周边障碍。",
        "2. 轨迹从第一个安全位形开始；实机移动到该位形之前请用你们自己的",
        "   安全流程（当前位形不在本数据的校验范围内）。",
        "3. q 是 URDF/MJCF 关节顺序与符号；实机零点、方向、减速比需另做映射。",
        "4. 静态位形是随机采样的，相邻位形跨度大；本脚本只在安全连接图上",
        "   规划，不建议直接按原始顺序做关节空间线性插值。",
    ]
    (out_dir / f"{prefix}_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"[静态] 已输出 -> {out_dir}")
    return len(bad) == 0 and rank in (None, 10)


def main():
    p = argparse.ArgumentParser(description="导出实机用安全关节数据")
    p.add_argument("--model", default="rs", choices=list(R.MODELS),
                   help="用哪套模型/数据：rs（默认）或 dm")
    p.add_argument("--urdf", default=None,
                   help="基参数秩检查用的 URDF，默认随 --model")
    p.add_argument("--static-npz", default=None,
                   help="默认随 --model 指向 results/sim_<model>/<model>_static_records.npz")
    p.add_argument("--out-dir", default=None,
                   help="默认 results/hardware_<model>（rs -> hardware_rs，dm -> hardware_dm）")
    p.add_argument("--hw-config", default=None,
                   help="电机配置 yaml：把实机 posmin/posmax 与模型限位取交集后"
                        "再做安全检查。默认随 --model 自动选 "
                        "config/rebotRS.yaml 或 config/rebotDM.yaml")
    p.add_argument("--no-hw-config", action="store_true",
                   help="不做实机限位交集，只按模型限位检查")
    p.add_argument("--joint-margin", type=float, default=0.05,
                   help="关节限位余量 (rad)，默认 0.05")
    p.add_argument("--min-z", type=float, default=None,
                   help="末端最低安全高度 (m)，默认随模型（0.085）")
    p.add_argument("--max-z", type=float, default=None,
                   help=f"末端最高安全高度 (m)，默认 {R.MAX_TOOL_Z}；<=0 表示不限制")
    p.add_argument("--max-reach", type=float, default=None,
                   help=f"最大水平伸出半径 (m)，默认 {R.MAX_REACH_R}；<=0 表示不限制")
    p.add_argument("--collision-dist", type=float, default=0.005,
                   help="自碰撞穿透阈值 (m)，超过即剔除该位形；默认 0.005")
    p.add_argument("--no-collision", action="store_true",
                   help="跳过自碰撞检查")
    p.add_argument("--max-waypoints", type=int, default=None,
                   help="通过检查后均匀抽样的位形上限；规划是 O(n^2) 段检查，"
                        "位形过多时用它控制耗时（例如 120）")
    p.add_argument("--vmax", type=float, default=0.5,
                   help="关节速度上限 (rad/s)，默认 0.5")
    p.add_argument("--amax", type=float, default=1.0,
                   help="关节加速度上限 (rad/s²)，默认 1.0")
    p.add_argument("--hold", type=float, default=2.0,
                   help="静态每个位形的保持时间 (s)，默认 2.0")
    p.add_argument("--sample-dt", type=float, default=0.01,
                   help="导出轨迹采样周期 (s)，默认 0.01")
    p.add_argument("--no-return-home", action="store_true",
                   help="静态轨迹末尾不回到第一个位形")
    p.add_argument("--waypoints-only", action="store_true",
                   help="静态只导出位形和检查结果，不生成轨迹")
    p.add_argument("--force-special", action="store_true",
                   help="把满足 j2≈0 & j3<-1.57 & j4<0 的安全位形强制追加进计划"
                        "（跳过路径连通/过渡段安全检查，过渡段可能不安全）")
    args = p.parse_args()
    args.return_home = not args.no_return_home

    # 切换模型：影响 load_model()、安全包络和工具端 body
    R.select_model(args.model)
    if args.min_z is not None:
        R.BASE_TOP_Z = float(args.min_z)
    if args.max_z is not None:
        R.MAX_TOOL_Z = None if args.max_z <= 0.0 else float(args.max_z)
    if args.max_reach is not None:
        R.MAX_REACH_R = None if args.max_reach <= 0.0 else float(args.max_reach)
    if args.static_npz is None:
        args.static_npz = str(R.NPZ_PATH)
    if args.urdf is None:
        args.urdf = str(URDF_BY_MODEL[args.model])
    if args.out_dir is None:
        args.out_dir = str(ROOT / "results" / f"hardware_{args.model}")
    # 实机限位：默认按模型自动选电机 yaml；--no-hw-config 可关掉
    if args.no_hw_config:
        hw_config = None
    elif args.hw_config:
        hw_config = Path(args.hw_config)
    else:
        default = HW_CONFIG_BY_MODEL[args.model]
        hw_config = default if default.exists() else None
    if hw_config is not None and not hw_config.exists():
        raise SystemExit(f"找不到电机配置: {hw_config}")
    args.hw_config = str(hw_config) if hw_config else None
    args.hw_limits = (load_hw_limits(hw_config)
                      if hw_config is not None else None)
    args.collision_tol = None if args.no_collision else args.collision_dist
    if hw_config is not None:
        print(f"[限位] 实机限位取 {hw_config.name} ∩ 模型限位")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = True
    if args.waypoints_only:
        # 仍然做逐位形检查，但不规划/生成轨迹
        d = np.load(args.static_npz)
        q_all = np.asarray(d["qpos"], dtype=float)
        checker = SafetyChecker(load_model(), args.joint_margin, args.hw_limits,
                                args.collision_tol)
        verdicts = []
        for i, q in enumerate(q_all):
            okq, note = checker.check(q)
            verdicts.append((i, okq, note))
        prefix = f"{args.model}_hw_static"
        write_csv(
            out_dir / f"{prefix}_waypoints.csv",
            ["source_index", "safe", "note"] + joint_header(),
            [[v[0], int(v[1]), v[2], *q_all[v[0]]] for v in verdicts])
        n_bad = sum(1 for v in verdicts if not v[1])
        (out_dir / f"{prefix}_report.txt").write_text(
            f"静态位形 {len(q_all)} 个，不安全 {n_bad} 个\n",
            encoding="utf-8")
        print(f"[静态] 仅导出位形：不安全 {n_bad}/{len(q_all)}")
        ok = ok and n_bad == 0
    else:
        ok = export_static(args, out_dir) and ok

    print("[结果] 导出数据通过安全检查（被剔除/跳过的位形见报告）"
          if ok else "[结果] 存在不安全项，见报告")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())