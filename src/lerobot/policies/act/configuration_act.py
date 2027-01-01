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
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig


@PreTrainedConfig.register_subclass("act")
@dataclass
class ACTConfig(PreTrainedConfig):
    """动作分块 Transformer(ACT)策略的配置类。

    默认值针对双臂 Aloha 任务(如 "insertion"、"transfer")的训练做了配置。

    你最可能需要改动的,是那些依赖具体环境 / 传感器的参数,即输入形状 `input_shapes` 与输出形状 `output_shapes`。

    关于输入与输出的约定:
        - 二者至少满足其一:
            - 至少有一个以 "observation.image" 开头的 key 作为输入;
              以及/或者
            - 有 "observation.environment_state" 这个 key 作为输入。
        - 若有多个以 "observation.images." 开头的 key,会被当作多个相机视角。目前要求所有图像形状一致。
        - 可以没有 "observation.state"(本体感知状态)这个 key。
        - "action" 必须作为输出 key。

    参数说明:
        n_obs_steps: 传给策略的观测步数(取当前步及往前若干步)。本实现目前只支持 1。
        chunk_size: 动作预测“分块(chunk)”的长度,单位是环境步。
        n_action_steps: 策略每被调用一次,实际在环境里执行的动作步数。应不超过 chunk_size。
            例如 chunk_size=100、n_action_steps=50,表示模型一次预测 100 步、只执行前 50 步,其余丢弃。
        input_shapes: 定义各输入数据形状的字典。key 是输入名,value 是维度列表。
            例如 "observation.image" 对应相机输入 [3, 96, 96](3 个颜色通道、96×96 分辨率)。注意不含 batch 维和时间维。
        output_shapes: 定义各输出数据形状的字典。key 是输出名,value 是维度列表。
            例如 "action" 对应输出形状 [14](14 维动作)。同样不含 batch 维和时间维。
        input_normalization_modes: 字典,key 是模态(如 "observation.state"),value 指定归一化方式。
            可选两种:"mean_std"(减均值、除标准差)与 "min_max"(线性缩放到 [-1, 1])。
        output_normalization_modes: 与上面类似,但用于把输出反归一化回原始尺度;注意训练时它也用来归一化目标动作。
        vision_backbone: 用作图像编码器的 torchvision ResNet 主干名称。
        pretrained_backbone_weights: 初始化主干用的 torchvision 预训练权重;None 表示不加载预训练权重。
        replace_final_stride_with_dilation: 是否把 ResNet 最后的 2×2 stride 替换成空洞(dilated)卷积。
        pre_norm: Transformer 块是否使用 “pre-norm”。
        dim_model: Transformer 块的主隐藏维 D。
        n_heads: Transformer 多头注意力的头数。
        dim_feedforward: 前馈(feed-forward)层把隐藏维扩展到的维度。
        feedforward_activation: 前馈层使用的激活函数。
        n_encoder_layers: Transformer 编码器的层数。
        n_decoder_layers: Transformer 解码器的层数(注意下方关于原始实现 bug 的说明)。
        use_vae: 训练时是否启用变分目标(CVAE)。启用会额外引入一个 Transformer 充当 VAE 的编码器
            (勿与 Transformer 编码器混淆,详见策略类的文档)。
        latent_dim: VAE 的隐空间维度。
        n_vae_encoder_layers: VAE 编码器使用的 Transformer 层数。
        temporal_ensemble_coeff: 时间集成的指数加权系数。默认 None 表示不使用时间集成。
            启用该特性时 n_action_steps 必须为 1(需要每步都推理才能形成集成)。集成原理详见 ACTTemporalEnsembler。
        dropout: Transformer 层使用的 dropout(细节见代码)。
        kl_weight: 启用变分目标时,损失中 KL 散度项的权重。总损失 = 重建损失 + kl_weight × KL 损失。
    """

    # 输入 / 输出结构
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # 网络结构
    # 视觉主干
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False
    # Transformer 层
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # 注意:原始 ACT 实现里 n_decoder_layers 为 7,但其代码有个 bug 导致实际只有第一层被使用。
    # 这里设为 1,以对齐原始实现的真实行为。
    # 参见 issue https://github.com/tonyzhaozh/act/issues/25#issue-2258740521
    n_decoder_layers: int = 1
    # VAE
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    # 推理
    # 注意:ACT 启用时间集成时使用的系数是 0.01。
    temporal_ensemble_coeff: float | None = None

    # 训练与损失计算
    dropout: float = 0.1
    kl_weight: float = 10.0

    # 训练预设(优化器)
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    def __post_init__(self):
        super().__post_init__()

        """输入校验(不穷尽)。"""
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling. This is "
                "because the policy needs to be queried every step to compute the ensembled action."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
