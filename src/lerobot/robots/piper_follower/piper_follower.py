#!/usr/bin/env python
# Modified by zzw-rgb (2026) from the upstream version; see NOTICE.

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.motors.piper.piper import PiperMotorsBus, PiperMotorsBusConfig, action_pos_dict_from_piper_read

from ..robot import Robot
from .config_piper_follower import PIPERFollowerConfig

logger = logging.getLogger(__name__)

def get_motor_names(arm: dict[str, Any]) -> list[str]:
    """按总线配置顺序展开电机名，保证状态与动作的 7 个维度一一对应。"""
    return [motor for arm_key, bus in arm.items() for motor in bus.motors]

class PIPERFollower(Robot):
    """LeRobot 中的 Piper 从臂（执行端）实现。

    它把硬件编码器与三路相机组织成 observation（观测），把遥操作或策略产生的
    action（动作）经 EMA 平滑后交给 ``PiperMotorsBus``。采集时还可把从臂真实回读
    作为数据集动作，使训练目标更接近机械臂实际到达的位置。
    """

    config_class = PIPERFollowerConfig
    name = "piper_follower"

    def __init__(self, config: PIPERFollowerConfig):
        super().__init__(config)
        self.config = config
        self.bus = PiperMotorsBus(
            PiperMotorsBusConfig(
                can_name="can_follower",
                motors={
                    "joint_1": (1, "agilex_piper"),
                    "joint_2": (2, "agilex_piper"),
                    "joint_3": (3, "agilex_piper"),
                    "joint_4": (4, "agilex_piper"),
                    "joint_5": (5, "agilex_piper"),
                    "joint_6": (6, "agilex_piper"),
                    "gripper": (7, "agilex_piper"),
                }
            )
        )
        self.logs = {}
        self._is_connected = False
        self._is_calibrated = False
        self.cameras = make_cameras_from_configs(config.cameras)
        self._ema_cmd: list[float] | None = None

    @property
    def camera_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            key = f"observation.images.{cam_key}"
            cam_ft[key] = {
                "shape": (cam.height, cam.width, cam.channels),
                "names": ["height", "width", "channels"],
                "info": None,   
            }
        return cam_ft

    @property
    def motor_features(self) -> dict:
        arm_dict = {"follower": self.bus}
        action_names = get_motor_names(arm_dict)
        state_names = get_motor_names(arm_dict)
        return {
            "action": {
                "dtype": "float32",
                "shape": (len(action_names),),
                "names": action_names,
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (len(state_names),),
                "names": state_names,
            },
        }

    @property
    def _motors_ft(self) -> dict[str, type]:
        """用于 record/replay 的电机动作描述"""
        arm_dict = {"follower": self.bus}
        motor_names = get_motor_names(arm_dict)
        return {f"{name}.pos": float for name in motor_names}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """用于 record/replay 的相机图像描述"""
        #return {f"observation.images.{cam_key}": (cam.height, cam.width, 3) for cam_key, cam in self.cameras.items()}
        return {cam_key: (cam.height, cam.width, 3) for cam_key, cam in self.cameras.items()}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    def configure(self, **kwargs):
        # 不做任何事,过抽象类用
        pass

    @property
    def is_connected(self) -> bool:
        """机器人和所有相机是否都已连接"""
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        """机器人是否已完成标定"""
        return self.bus.is_calibrated

    @property
    def has_camera(self):
        return len(self.cameras) > 0

    @property
    def num_cameras(self):
        return len(self.cameras)

    def connect(self) -> None:
        """连接 Piper 机械臂与所有相机,并回到 home 位。"""
        if self._is_connected:
            raise DeviceAlreadyConnectedError(
                "Piper is already connected. Do not run robot.connect() twice."
            )

        self.bus.connect(enable=True)
        print("piper follower connected")

        # connect cameras
        for name in self.cameras:
            self.cameras[name].connect()
            self._is_connected = self._is_connected and self.cameras[name].is_connected
            print(f"camera {name} connected")

        print("All connected")
        self._is_connected = True

        self.calibrate()

    def disconnect(self) -> None:
        """回到 home 位、给 Piper 下电(失能),并断开相机。"""
        self.bus.safe_disconnect()
        print("piper disable after 5 seconds")
        time.sleep(5)
        self.bus.connect(enable=False)

        if len(self.cameras) > 0:
            for cam in self.cameras.values():
                cam.disconnect()

        self._is_connected = False
        self._ema_cmd = None

    def calibrate(self):
        """让 Piper 回到 home(初始)位置。"""
        if not self._is_connected:
            raise ConnectionError()

        self.bus.apply_calibration()
        self._is_calibrated = True  # 标记为已标定
        self._ema_cmd = None

    def get_observation(self) -> dict:
        """采集当前观测:从臂的关节/夹爪位置(弧度/米)+ 各相机图像。返回一个“裸键”字典。"""
        if not self._is_connected:
            raise DeviceNotConnectedError("Piper is not connected. Run `robot.connect()` first.")

        # 关节 + 夹爪:读硬件并换算成 {joint_i.pos: 弧度, gripper.pos: 米}
        obs_dict = action_pos_dict_from_piper_read(self.bus.read())

        # 读取图像(注意:这里用“裸相机名”作 key,如 "top"/"wrist"/"down";
        # 之后 build_dataset_frame 会据此拼成 observation.images.top 等数据集键)
        for name, cam in self.cameras.items():
            #obs_dict[f"observation.images.{name}"] = cam.async_read()
            obs_dict[name] = cam.async_read()  # async_read:从相机后台线程取“最新一帧”

        return obs_dict

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """接收动作字典(来自遥操作或策略推理),(经 EMA 平滑后)下发到从臂电机。返回真正下发的指令。"""
        if not self._is_connected:
            raise DeviceNotConnectedError("Piper is not connected.")

        # 固定电机顺序,从 action 字典里按 "{motor}.pos" 取出 7 个目标值(6 关节 + 1 夹爪)
        motor_order = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
        target_joints = [float(action[f"{motor}.pos"]) for motor in motor_order]

        # EMA 平滑系数:关节用 teleop_joint_alpha、夹爪用 teleop_gripper_alpha,先夹到 [0,1]。
        # α 越小越平滑(但延迟越大);约定 α<=0 时按 1.0 处理(等价于关闭平滑)。
        ja = min(1.0, max(0.0, float(self.config.teleop_joint_alpha)))
        ga = min(1.0, max(0.0, float(self.config.teleop_gripper_alpha)))
        if ja <= 0.0:
            ja = 1.0
        if ga <= 0.0:
            ga = 1.0

        if ja >= 1.0 - 1e-9 and ga >= 1.0 - 1e-9:
            cmd = list(target_joints)  # 两个 α 都≈1:不平滑,直接透传目标
        else:
            # 指数移动平均(EMA):cmd = α·目标 + (1-α)·上一次cmd,用来抑制主臂高频抖动
            if self._ema_cmd is None:
                # 首帧用从臂“当前实际位置”初始化 EMA 状态,避免开局第一步就大幅跳变
                init = self.bus.read_action_positions()
                self._ema_cmd = [float(init[f"{m}.pos"]) for m in motor_order]
            for i in range(6):
                self._ema_cmd[i] = ja * target_joints[i] + (1.0 - ja) * self._ema_cmd[i]
            self._ema_cmd[6] = ga * target_joints[6] + (1.0 - ga) * self._ema_cmd[6]
            cmd = self._ema_cmd

        self.bus.write(cmd)  # 真正写到硬件(内部再做 弧度→SDK单位 的换算)
        return {f"{motor_order[i]}.pos": cmd[i] for i in range(len(motor_order))}

    def get_record_action_from_follower(self) -> dict[str, float]:
        """★方案 B:把“从臂编码器实测回读”的关节/夹爪(弧度/米)作为数据集里的 action。

        与直觉不同——数据集里的 action 不是主臂发出的指令,而是从臂执行后真实到达的位形。
        由 config 的 record_action_from_follower 控制(默认 True)。
        """
        return self.bus.read_action_positions()
