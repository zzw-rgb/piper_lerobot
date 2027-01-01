#!/usr/bin/env python
# Modified by zzw-rgb (2026) from the upstream version; see NOTICE.

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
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
from typing import Any

import torch

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME


def make_act_pre_post_processors(
    config: ACTConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """为 ACT 策略创建预处理与后处理两条流水线。

    预处理流水线负责:归一化、补 batch 维、把模型输入放到目标设备。
    后处理流水线负责:反归一化、把模型输出搬回 CPU。

    参数:
        config (ACTConfig): ACT 策略配置对象。
        dataset_stats: 数据集统计量(如 mean、std),用于归一化;默认 None。

    返回:
        一个二元组 (预处理流水线, 后处理流水线)。
    """

    # 预处理流水线:对一个 batch 按顺序执行下面几步(训练主循环里的 preprocessor(batch) 跑的就是这些)
    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),  # 观测 key 改名(这里空映射=不改名)
        AddBatchDimensionProcessorStep(),                # 补出 batch 维(推理单帧时把 (…) 变成 (1, …))
        DeviceProcessorStep(device=config.device),       # 张量搬到目标设备(cuda / cpu)
        NormalizerProcessorStep(                         # ★归一化:用 dataset_stats 把观测与动作标准化到训练友好的范围
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
            device=config.device,
        ),
    ]
    # 后处理流水线:作用在模型输出的动作上
    output_steps = [
        UnnormalizerProcessorStep(                       # ★反归一化:把网络输出的动作还原回真实物理尺度(弧度 / 米)
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        DeviceProcessorStep(device="cpu"),               # 搬回 CPU,便于发给机器人 / 环境
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
