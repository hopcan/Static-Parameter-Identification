from pathlib import Path

import numpy as np
import pinocchio as pin

_ROOT = Path(__file__).resolve().parent.parent
DM_NPZ = _ROOT / "results" / "id_dm" / "real" / "dm_static_robust_wls.npz"
DM_URDF = _ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf"
RS_NPZ = _ROOT / "results" / "id_rs" / "real" / "rs_static_robust_wls.npz"
RS_URDF = _ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf"

MODELS = {
    "dm": (DM_NPZ, DM_URDF),
    "rs": (RS_NPZ, RS_URDF),
}

PER_LINK = 4          # [m, m·cx, m·cy, m·cz]（重力只用到这 4 个）


def _resolve_paths(model="dm", npz_path=None, urdf=None):
    if model not in MODELS:
        raise ValueError(f"未知模型 {model!r}，可选：{', '.join(MODELS)}")
    def_npz, def_urdf = MODELS[model]
    return (Path(npz_path) if npz_path is not None else def_npz,
            Path(urdf) if urdf is not None else def_urdf)


def _build(npz_path, urdf):
    """加载 npz + 模型，返回 (gravity 函数, nv, f_c_static, bias)。"""
    d = np.load(Path(npz_path), allow_pickle=True)
    pi_hat = np.asarray(d["pi_hat"], dtype=float).ravel()

    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    nv = model.nv
    zero = np.zeros(nv)

    # 重力回归子每连杆 10 列，取前 4 列 [m, m·cx, m·cy, m·cz]
    gravity_cols = np.array(
        [10 * j + k for j in range(model.njoints - 1) for k in range(PER_LINK)],
        dtype=int,
    )

    mode = str(d["param_mode"]) if "param_mode" in d else None
    if mode == "taccap":
        free_cols = np.asarray(d["free_cols"], dtype=bool)
        weights = pi_hat[: int(free_cols.sum())]
        cols = gravity_cols[free_cols]
    else:                                  # 旧格式：基列
        idx_g = np.asarray(d["idx_g"], dtype=int).ravel()
        weights = pi_hat[: idx_g.size]
        cols = gravity_cols[idx_g]

    f_c = (np.asarray(d["f_c_static"], dtype=float).reshape(nv)
           if "f_c_static" in d else np.zeros(nv))
    bias = (np.asarray(d["offset"], dtype=float).reshape(nv)
            if "offset" in d else np.zeros(nv))

    def gravity(q):
        q = np.asarray(q, dtype=float).reshape(nv)
        Y = np.asarray(
            pin.computeJointTorqueRegressor(model, data, q, zero, zero),
            dtype=float,
        )
        return np.einsum("ij,j->i", Y[:, cols], weights)

    return gravity, nv, f_c, bias


def make_gravity(npz_path=None, urdf=None, include_bias=True, model="dm"):
    """返回 f(q) -> ndarray(nv,)：q 处的静态保持力矩（关节侧 N·m）。

    include_bias=True 时把辨识里的每关节常值偏置 b 也加进去，使下发力矩
    和辨识模型完全一致。
    """
    npz_path, urdf = _resolve_paths(model, npz_path, urdf)
    gravity, nv, f_c, bias = _build(npz_path, urdf)
    if not include_bias:
        return gravity

    def g(q):
        return gravity(q) + bias
    return g


def make_drag_feedforward(npz_path=None, urdf=None, v_eps=0.05,
                          include_bias=True, skip_joints=(), model="dm"):
    """返回 f(q, dq) -> ndarray(nv,)：手拖模式的重力 + 静摩擦前馈。

        τ_ff = τ_g(q) + b + f_c_static · tanh(q̇ / v_eps)

    手拖时目标跟着实测走，无法用位置误差定向；这里按**速度方向**补摩擦：
    推着动时补上（推起来轻），静止时 tanh→0 不补（靠摩擦停住，不自己漂）。
    f_c_static 从双向数据算得，已存进 npz。

    skip_joints: 不补摩擦的关节下标（0 基）。竖直轴关节（如 joint1）重力矩≈0，
    sign 型摩擦补偿在速度噪声下会退化成继电器、引发极限环振荡，应跳过。
    """
    npz_path, urdf = _resolve_paths(model, npz_path, urdf)
    gravity, nv, f_c, bias = _build(npz_path, urdf)
    fric_mask = np.ones(nv, dtype=bool)
    fric_mask[list(skip_joints)] = False
    f_c_eff = f_c * fric_mask

    def feedforward(q, dq):
        tau_g = gravity(q)
        dq = np.asarray(dq, dtype=float).reshape(nv)
        base = tau_g + (bias if include_bias else 0.0)
        return base + f_c_eff * np.tanh(dq / v_eps)

    return feedforward


def make_feedforward(npz_path=None, urdf=None, deadband=1e-3,
                     include_bias=True, model="dm"):
    """返回 f(q, q_ref) -> ndarray(nv,)：重力 + 静摩擦前馈（保持位姿用）。

        τ_ff = τ_g(q) + b + sign(q_ref − q) · f_c_static

    静止时静摩擦方向取**位置误差方向**：臂往下沉时摩擦项帮忙托住。
    f_c_static 是从双向数据算出的每关节静摩擦幅值（已存在 npz 里）。
    偏差小于 deadband（rad）时摩擦项置 0，避免到位后来回抖。
    """
    npz_path, urdf = _resolve_paths(model, npz_path, urdf)
    gravity, nv, f_c, bias = _build(npz_path, urdf)

    def feedforward(q, q_ref):
        tau_g = gravity(q)
        err = (np.asarray(q_ref, dtype=float).reshape(nv)
               - np.asarray(q, dtype=float).reshape(nv))
        sign = np.sign(err)
        sign[np.abs(err) < deadband] = 0.0
        base = tau_g + (bias if include_bias else 0.0)
        return base + sign * f_c

    return feedforward