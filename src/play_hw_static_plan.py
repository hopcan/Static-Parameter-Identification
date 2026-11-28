import argparse
import csv
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_arm_joint_generator as R

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = {
    "rs": ROOT / "results" / "hardware_rs",
    "dm": ROOT / "results" / "hardware_dm",
}
HW_CONFIG = {
    "rs": ROOT / "config" / "rebotRS.yaml",
    "dm": ROOT / "config" / "rebotDM.yaml",
}
# DM 臂展更大（工具点最高约 0.9 m），默认相机要拉远一点
CAMERAS = {
    "rs": {"lookat": [0.0, 0.0, 0.30], "distance": 1.10},
    "dm": {"lookat": [0.0, 0.0, 0.38], "distance": 1.55},
}
NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

QUINTIC = lambda s: 10 * s**3 - 15 * s**4 + 6 * s**5
# 五次多项式在 [0,1] 上的峰值一阶/二阶导数
QUINTIC_VMAX = 1.875
QUINTIC_AMAX = 5.773502691896258


def load_plan(path):
    """读 hw_static_plan.csv → q[N,6]，按 order 排序。"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} 是空文件")
    rows.sort(key=lambda r: int(r["order"]))
    return np.array([[float(r[f"q_{n}"]) for n in NAMES] for r in rows])


def build_schedule(q, hold, vmax, amax=1.0, dt=0.02):
    """位形序列 → (time, pose) 的稠密时间表。

    相邻位形之间用五次多项式过渡，时长按峰值速度 vmax / 峰值加速度
    amax 估算；每个位形到达后保持 hold 秒。
    """
    times = [0.0]
    poses = [q[0].copy()]
    t = hold
    for k in range(1, len(q)):
        delta = float(np.abs(q[k] - q[k - 1]).max())
        T = max(0.3, QUINTIC_VMAX * delta / vmax,
                np.sqrt(QUINTIC_AMAX * delta / amax) if delta > 0 else 0.0)
        n = max(2, int(round(T / dt)))
        for i in range(1, n + 1):
            s = i / n
            times.append(t + s * T)
            poses.append(q[k - 1] + QUINTIC(s) * (q[k] - q[k - 1]))
        t += T
        if hold > 0.0:                 # 到达后保持（时间轴上留一段常量）
            times.append(t + hold)
            poses.append(q[k].copy())
        t += hold
    return np.array(times), np.array(poses)


def load_hw_limits(model_name):
    """读实机 yaml 的 posmin/posmax（与采集脚本用的是同一份）。"""
    cfg = HW_CONFIG.get(model_name)
    if cfg is not None and cfg.exists():
        return R.load_motor_limits(cfg)
    return np.full(6, -np.inf), np.full(6, np.inf)


def build_sequence(q, lo, hi, delta, margin):
    """把计划位形展开成双向采集序列：每个位形先后从两侧预偏移靠近。

    返回 (序列, 标签)；标签 0=目标位形，±1=该侧的预偏移位形。
    """
    seq, tags = [], []
    skipped = 0
    for k, qk in enumerate(q):
        for s in (+1.0, -1.0):
            pre = np.minimum(np.maximum(qk + s * delta, lo + margin),
                             hi - margin)
            move = qk - pre
            if np.any(move == 0.0) or np.any(np.sign(move) != -np.sign(s)):
                skipped += 1           # 被限位夹住，实机脚本会跳过这一侧
                continue
            seq.append(pre)
            tags.append(int(-s))
            seq.append(qk.copy())
            tags.append(0)
    if skipped:
        print(f"[回放] 有 {skipped} 个预偏移被限位夹住，实机脚本会跳过")
    return np.array(seq), np.array(tags)


def collision_report(model, poses, tol=0.005):
    """逐个轨迹点做自碰撞检查。

    返回 (有穿透的轨迹点数, {连杆对: 最深穿透})；父子/焊死对忽略。
    """
    ids = R._safety_ids(model)
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                  for i in range(model.nbody)]
    adjacent = {frozenset((i, int(model.body_parentid[i])))
                for i in range(model.nbody)}
    d = mujoco.MjData(model)
    n_bad = 0
    pairs = {}
    for q in poses:
        d.qpos[:] = model.qpos0
        d.qpos[ids["arm_qpos"]] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_collision(model, d)
        hit = False
        for c in d.contact[:d.ncon]:
            b1 = int(model.geom_bodyid[c.geom1])
            b2 = int(model.geom_bodyid[c.geom2])
            if frozenset((b1, b2)) in adjacent:
                continue
            if c.dist < -tol:
                hit = True
                pair = tuple(sorted((body_names[b1], body_names[b2])))
                pairs[pair] = min(pairs.get(pair, 0.0), float(c.dist))
        n_bad += int(hit)
    return n_bad, pairs


def main():
    p = argparse.ArgumentParser(description="按 hw_static_plan.csv 回放实机计划")
    p.add_argument("--model", default="dm", choices=list(R.MODELS),
                   help="用哪套模型/输出目录：dm（默认）或 rs")
    p.add_argument("--file", default=None,
                   help="计划 CSV，默认 results/hardware_<model>/<model>_hw_static_plan.csv")
    p.add_argument("--speed", type=float, default=4.0, help="播放倍速，默认 4")
    p.add_argument("--hold", type=float, default=1.0,
                   help="每个位形保持时间 (s)，默认 1.0")
    p.add_argument("--vmax", type=float, default=0.5,
                   help="位形间过渡的峰值关节速度 (rad/s)，默认 0.5")
    p.add_argument("--amax", type=float, default=1.0,
                   help="位形间过渡的峰值关节加速度 (rad/s²)，默认 1.0")
    p.add_argument("--delta", type=float, default=0.10,
                   help="双向采集的预偏移量 (rad)，默认 0.10")
    p.add_argument("--margin", type=float, default=0.04,
                   help="预偏移位形距实机限位的余量 (rad)，默认 0.04")
    p.add_argument("--check-only", action="store_true",
                   help="只做自碰撞检查并退出，不打开 viewer")
    p.add_argument("--collision-tol", type=float, default=0.005,
                   help="碰撞判定阈值 (m)，默认 0.005；与导出用同一个值比较方便")
    p.add_argument("--loop", action="store_true", help="循环播放")
    args = p.parse_args()

    R.select_model(args.model)
    path = (Path(args.file) if args.file
            else OUT_DIRS[args.model] / f"{args.model}_hw_static_plan.csv")
    if not path.exists():
        raise SystemExit(
            f"找不到 {path}，先运行 "
            f"export_hardware_joints.py --model {args.model}"
        )
    q = load_plan(path)
    lo, hi = load_hw_limits(args.model)
    seq, tags = build_sequence(q, lo, hi, args.delta, args.margin)
    times, poses = build_schedule(seq, args.hold, args.vmax, args.amax)
    print(f"[回放] {args.model} {path.name}：{len(q)} 个位形，"
          f"双向展开后 {len(seq)} 个动作"
          f"（{len(times)} 个轨迹点，{times[-1]:.1f}s，"
          f"{args.speed:g}x 播放 ≈ {times[-1] / args.speed:.1f}s）")

    model = mujoco.MjModel.from_xml_path(str(R.MODEL_PATH))
    n_bad, pairs = collision_report(model, poses, tol=args.collision_tol)
    if n_bad:
        print(f"[碰撞] {n_bad}/{len(poses)} 个轨迹点有非相邻穿透 "
              f"> {args.collision_tol * 1000:.0f} mm")
        for pair, dep in sorted(pairs.items(), key=lambda kv: kv[1]):
            print(f"    {pair[0]} ↔ {pair[1]}  最深 {dep * 1000:.0f} mm")
    else:
        print(f"[碰撞] 未发现非相邻连杆穿透 > {args.collision_tol * 1000:.0f} mm")
    if args.check_only:
        return 0
    data = mujoco.MjData(model)
    qpos_adr = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in NAMES])

    data.qpos[:] = model.qpos0
    data.qpos[qpos_adr] = poses[0]
    mujoco.mj_forward(model, data)

    cam = CAMERAS[args.model]
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = cam["lookat"]
        viewer.cam.distance = cam["distance"]
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0
        while True:
            t0 = time.perf_counter()
            last_draw = -1e9
            for i in range(len(times)):
                if not viewer.is_running():
                    return
                target = times[i] / args.speed
                now = time.perf_counter() - t0
                if target > now:
                    time.sleep(target - now)
                # 最多 60 帧/秒，倍速播放时自动跳帧
                if target - last_draw >= 1.0 / 60.0:
                    data.qpos[qpos_adr] = poses[i]
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    last_draw = target
            data.qpos[qpos_adr] = poses[-1]
            mujoco.mj_forward(model, data)
            viewer.sync()
            if not args.loop:
                break
        # 播完保持窗口，关闭窗口退出
        while viewer.is_running():
            time.sleep(0.05)


if __name__ == "__main__":
    sys.exit(main())