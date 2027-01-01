# Modified by zzw-rgb (2026) from the upstream version; see NOTICE.
"""Piper 机械臂的 LeRobot 电机总线适配层。

本模块位于“LeRobot 统一机器人接口”和 ``piper_sdk`` 之间，负责三件事：

1. 通过 Linux SocketCAN 连接 Piper；
2. 在 LeRobot 使用的弧度/米与 SDK 使用的整数单位之间换算；
3. 把 6 个关节和 1 个夹爪组织成固定的 7 维动作。

初学者阅读时应重点关注 ``action_pos_dict_from_piper_read``、``write`` 和 ``read``。
它们共同决定了数据集中的状态/动作单位，也决定了策略输出如何真正驱动硬件。
"""

import time
from dataclasses import dataclass
from typing import Any

from piper_sdk import C_PiperInterface_V2

# piper_sdk 里关节字段是“0.001 度”的整数;这个常量 = 1000×180/π,用于 SDK 单位 ↔ 弧度 的换算。
# 它是整个项目里关节单位的“唯一换算基准”(与 PiperMotorsBus.joint_factor 相同)。
PIPER_SDK_JOINT_UNITS_TO_RAD = 57324.840764


def action_pos_dict_from_piper_read(raw: dict[str, Any]) -> dict[str, float]:
    """把 PiperMotorsBus.read() 的原始读数,转成 LeRobot 约定的 joint_i.pos(弧度)与 gripper.pos(米,行程)。

    这是硬件“原始单位 → 弧度/米”的唯一转换点:关节除以换算常数得弧度,夹爪除以 1e6 得米。
    数据集里“关节存弧度、夹爪存米”的根源就在这里。
    """
    out: dict[str, float] = {}
    for i in range(1, 7):
        key = f"joint_{i}"
        out[f"{key}.pos"] = float(raw[key]) / PIPER_SDK_JOINT_UNITS_TO_RAD  # 关节:0.001 度整数 → 弧度
    out["gripper.pos"] = float(raw["gripper"]) / 1_000_000  # 夹爪:0.001mm 整数 → 米(行程)
    return out


@dataclass
class PiperMotorsBusConfig:
    """描述一条 Piper CAN 总线及其电机名称映射。

    ``can_name`` 是 Linux SocketCAN 接口名；``motors`` 保存 LeRobot 特征名到
    ``(电机编号, 型号名)`` 的映射。Piper 当前固定使用 6 个关节加 1 个夹爪。
    """

    can_name: str
    motors: dict[str, tuple[int, str]]

class PiperMotorsBus:
    """把 Piper SDK 封装成供 follower/leader 共用的电机总线。

    该类不是策略模型，而是机器人控制器（robot controller）的硬件侧适配层。
    上层传入 7 维目标位置，``write`` 将其换算后下发；``read`` 则读取编码器原始值。
    """
    def __init__(self, 
                 config: PiperMotorsBusConfig):
        self.piper = C_PiperInterface_V2(config.can_name)
        self.piper.ConnectPort()
        self.motors = config.motors
        # 录制数据集时改成0
        self.init_joint_position = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] # [6 joints + 1 gripper] * 0.0
        self.safe_disable_position = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.pose_factor = 1000 # 单位 0.001mm
        self.joint_factor = 57324.840764 # 1000*180/3.14， rad -> 度（单位0.001度）

    @property
    def motor_names(self) -> list[str]:
        return list(self.motors.keys())

    @property
    def motor_models(self) -> list[str]:
        return [model for _, model in self.motors.values()]

    @property
    def motor_indices(self) -> list[int]:
        return [idx for idx, _ in self.motors.values()]


    def connect(self, enable:bool) -> bool:
        """请求机械臂使能或失能，并轮询 6 个关节驱动器的状态。

        参数 ``enable`` 为 ``True`` 时允许上层发送动作；为 ``False`` 时关闭关节和夹爪。
        返回值表示本次状态切换是否达到目标。真实硬件超时行为需要在 Piper 上继续验证。
        """
        enable_flag = False
        loop_flag = False
        # 设置超时时间（秒）
        timeout = 5
        # 记录进入循环前的时间
        start_time = time.time()
        while not (loop_flag):
            elapsed_time = time.time() - start_time
            print("--------------------")
            enable_list = []
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status)
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_2.foc_status.driver_enable_status)
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_3.foc_status.driver_enable_status)
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_4.foc_status.driver_enable_status)
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_5.foc_status.driver_enable_status)
            enable_list.append(self.piper.GetArmLowSpdInfoMsgs().motor_6.foc_status.driver_enable_status)
            if(enable):
                enable_flag = all(enable_list)
                while( not self.piper.EnablePiper()):
                    print('piper initing')
                    time.sleep(0.1)
                self.piper.GripperCtrl(0,1000,0x01, 0)
            else:
                # move to safe disconnect position
                enable_flag = any(enable_list)
                self.piper.DisableArm(7)
                self.piper.GripperCtrl(0,1000,0x02, 0)
            print(f"使能状态: {enable_flag}")
            print("--------------------")
            if(enable_flag == enable):
                loop_flag = True
                enable_flag = True
            else: 
                loop_flag = False
                enable_flag = False
            # 检查是否超过超时时间
            if elapsed_time > timeout:
                print("超时....")
                enable_flag = False
                loop_flag = True
                break
            time.sleep(0.5)
        resp = enable_flag
        print(f"Returning response: {resp}")
        return resp

    def set_calibration(self):
        return
    
    def revert_calibration(self):
        return

    def apply_calibration(self):
        """
            移动到初始位置
        """
        self.write(target_joint=self.init_joint_position)


    def apply_calibration_master(self):
        """
            master移动到初始位置
        """
        self.write(target_joint=self.init_joint_position)

    def write(self, target_joint:list):
        """
            关节控制(把目标关节角下发到硬件)
            - target_joint:单位为弧度(夹爪为米行程),长度 7 = 6 关节 + 1 夹爪
                joint_1 (float): 关节1角度 -92000 ~ 92000 / 57324.840764
                joint_2 (float): 关节2角度 -2400 ~ 120000 / 57324.840764
                joint_3 (float): 关节3角度 3000 ~ -110000 / 57324.840764
                joint_4 (float): 关节4角度 -90000 ~ 90000 / 57324.840764
                joint_5 (float): 关节5角度 80000 ~ -80000 / 57324.840764
                joint_6 (float): 关节6角度 -90000 ~ 90000 / 57324.840764
                gripper_range: 夹爪角度 0~0.08
        """
        # 弧度 → SDK 的 0.001 度整数(乘换算常数后取整)
        joint_0 = round(target_joint[0]*self.joint_factor)
        joint_1 = round(target_joint[1]*self.joint_factor)
        joint_2 = round(target_joint[2]*self.joint_factor)
        joint_3 = round(target_joint[3]*self.joint_factor)
        joint_4 = round(target_joint[4]*self.joint_factor)
        joint_5 = round(target_joint[5]*self.joint_factor)
        gripper_range = round(target_joint[6]*1000*1000)  # 米 → 0.001mm 整数(×1e6)
        
        self.piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)  # 设置运动控制模式(CAN 控制 / 位置模式 / 速度档 50)
        self.piper.JointCtrl(joint_0, joint_1, joint_2, joint_3, joint_4, joint_5)  # 下发 6 个关节目标
        self.piper.GripperCtrl(abs(gripper_range), 1000, 0x01, 0) # 下发夹爪目标(力度 1000、使能)

    def read(self) -> dict[str, Any]:
        """读取 6 个关节和夹爪的 SDK 原始值。

        返回值尚未换算：关节单位为 0.001 度，夹爪为 SDK 的 0.001 mm 整数表示。
        上层通常应调用 ``read_action_positions`` 获取弧度/米形式的数据。
        """
        joint_msg = self.piper.GetArmJointMsgs()
        joint_state = joint_msg.joint_state

        gripper_msg = self.piper.GetArmGripperMsgs()
        gripper_state = gripper_msg.gripper_state

        return {
            "joint_1": joint_state.joint_1,
            "joint_2": joint_state.joint_2,
            "joint_3": joint_state.joint_3,
            "joint_4": joint_state.joint_4,
            "joint_5": joint_state.joint_5,
            "joint_6": joint_state.joint_6,
            "gripper": gripper_state.grippers_angle
        }

    def read_action_positions(self) -> dict[str, float]:
        """返回关节角与夹爪行程,单位与 write() 一致(关节 = 弧度,夹爪 = 米)。"""
        return action_pos_dict_from_piper_read(self.read())

    def safe_disconnect(self):
        """先下发预设安全位形；实际失能由调用方随后执行。"""
        self.write(target_joint=self.safe_disable_position)

    def safe_disconnect_master(self):
        """主臂安全断开预留接口；当前主流程未调用，需结合真机确认。"""
        self.write_master(target_joint=self.safe_disable_position)
