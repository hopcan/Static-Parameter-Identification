import argparse
from pathlib import Path
import time

from motorbridge import Controller
from rebotArm_handle import reBotArm_handle
from gravity_compute import make_gravity

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "dm": {
        "arm_version": "rebotDM",
        "config": ROOT / "config" / "rebotDM_gravity.yaml",
        "id_dir": ROOT / "results" / "id_dm",
        "urdf": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
        "transports": ("serial", "pcan"),
        "default_transport": "serial",
    },
    "rs": {
        "arm_version": "rebotRS",
        "config": ROOT / "config" / "rebotRS_gravity.yaml",
        "id_dir": ROOT / "results" / "id_rs",
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "transports": ("pcan",),
        "default_transport": "pcan",
    },
}

DEFAULT_CHANNELS = {
    "serial": "COM16",
    "pcan": "can0",
}
DEFAULT_BAUDRATE = 921600


def _open_controller(transport, channel, baudrate):
    if transport == "serial":
        return Controller.from_dm_serial(channel, baudrate)
    if transport == "pcan":
        return Controller(channel)
    raise ValueError(f"不支持的通信方式: {transport}")


def main():
    p = argparse.ArgumentParser(description="实机零力拖动（纯重力前馈）")
    p.add_argument("--model", choices=list(MODELS), default="dm",
                   help="机械臂型号：dm（默认）或 rs")
    p.add_argument("--transport", choices=["serial", "pcan"], default=None,
                   help="通信方式：dm 支持 serial/pcan（默认 serial），rs 仅支持 pcan")
    p.add_argument("--channel", type=str, default=None,
                   help="通道名（默认 serial->COM16，pcan->can0）")
    p.add_argument("--baudrate", "--baud", dest="baudrate", type=int,
                   default=DEFAULT_BAUDRATE,
                   help=f"serial 波特率（默认 {DEFAULT_BAUDRATE}，仅 serial 生效）")
    p.add_argument("--config", type=str, default=None,
                   help="重力模式电机配置 yaml（默认随 --model）")
    p.add_argument("--method", choices=["robust_wls", "ols", "huber"],
                   default="robust_wls",
                   help="辨识方法名，用于定位默认 npz（默认 robust_wls）")
    p.add_argument("--sim", action="store_true",
                   help="加载仿真辨识结果（results/id_<model>/sim/），默认加载实机 real/")
    p.add_argument("--npz", type=str, default=None,
                   help="显式指定辨识结果 npz 路径（默认随 --model / --method / --sim）")
    p.add_argument("--urdf", type=str, default=None,
                   help="URDF 路径（默认随 --model）")
    p.add_argument("--no-bias", action="store_true",
                   help="不叠加辨识出的常值力矩偏置 b")
    args = p.parse_args()

    cfg = MODELS[args.model]
    transport = args.transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise SystemExit(
            f"错误：--model {args.model} 只支持 {cfg['transports']}，不支持 {transport}"
        )
    channel = args.channel or DEFAULT_CHANNELS[transport]
    baudrate = args.baudrate
    config_path = Path(args.config) if args.config else cfg["config"]
    source_dir = "sim" if args.sim else "real"
    default_npz = cfg["id_dir"] / source_dir / f"{args.model}_static_{args.method}.npz"
    npz_path = Path(args.npz) if args.npz else default_npz
    urdf_path = Path(args.urdf) if args.urdf else cfg["urdf"]

    print(f"[重力补偿] model={args.model} ({cfg['arm_version']}), "
          f"transport={transport}, channel={channel}")
    print(f"           config={config_path}")
    print(f"           npz={npz_path}")
    print(f"           urdf={urdf_path}")

    torques = [0.0] * 7
    ctrl = _open_controller(transport, channel, baudrate)
    drag_ff = make_gravity(
        npz_path=npz_path,
        urdf=urdf_path,
        include_bias=not args.no_bias,
    )
    with reBotArm_handle(ctrl, cfg["arm_version"], config_path=config_path) as handle:
        if handle.is_connected:
            for motor_can_id in list(range(1, 8)):
                print(f"Motor id {handle.motors[motor_can_id].motor_id}")
                print(f"Motor Mit cfg:{handle.motors[motor_can_id].mit_cfg}")
                print(f"Motor Use Modes:{handle.motors[motor_can_id].use_mode}")
                print(f"Motor Pos Max:{handle.motors[motor_can_id].pos_max}")
                print(f"Motor Pos Min:{handle.motors[motor_can_id].pos_min}\n")
            print("Controller is connected. 手拖模式：只补重力")
        else:
            raise SystemExit("Controller failed to connect.")

        while True:
            joints_pos = handle.return_joints_last_pos()
            tau_ff = drag_ff(joints_pos[:6])         # 纯重力前馈（辨识的基参数）
            torques[:6] = tau_ff
            handle.move_to_joint_positions(positions=joints_pos, torque=torques)
            time.sleep(0.002)


if __name__ == "__main__":
    main()