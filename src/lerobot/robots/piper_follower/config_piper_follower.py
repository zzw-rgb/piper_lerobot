#!/usr/bin/env python
# Modified by zzw-rgb (2026) from the upstream version; see NOTICE.

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv import OpenCVCameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("piper_follower")
@dataclass
class PIPERFollowerConfig(RobotConfig):
    """Piper 从臂、三路相机和遥操作平滑参数的统一配置。

    从臂是动作的执行端。默认相机名会成为数据集中的
    ``observation.images.top/wrist/down``，因此采集、训练和部署必须保持一致。
    """

    #cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # # cameras
    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "top": OpenCVCameraConfig(
                index_or_path="/dev/video_top",
                fps=30,
                width=480,
                height=640,
                rotation=90,  # 顶部相机旋转 90°(采集时按实际画面方向可调 0/90/180/270)
            ),
            "wrist": OpenCVCameraConfig(
                index_or_path="/dev/video_wrist",
                fps=30,
                width=640,
                height=480,
                rotation=0,
            ),
            "down": OpenCVCameraConfig(
                index_or_path="/dev/video_down",
                fps=30,
                width=640,
                height=480,
                rotation=0,
            ),
        }
    )
    # 遥操作目标在下发 JointCtrl 前做 EMA 平滑:系数越小越平滑、延迟越大;1.0 = 关闭平滑。
    teleop_joint_alpha: float = 0.25
    teleop_gripper_alpha: float = 0.5
    # 为 True 时,lerobot-record 把 send_action 之后“从臂编码器回读”的值存为数据集 action(方案 B)。
    record_action_from_follower: bool = True
