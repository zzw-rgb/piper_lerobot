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
"""动作分块 Transformer 策略(Action Chunking Transformer,简称 ACT)

对应论文:Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
(https://huggingface.co/papers/2304.13705)。

核心思想:策略一次性预测未来一整段(chunk)连续动作,而不是每一步只预测一个动作。
这样能显著缓解模仿学习中因“逐步预测”造成的误差累积,让机械臂动作更平滑、更稳定。

本文件包含两层:
  - ACTPolicy:对外的策略封装,提供训练入口 forward() 与推理入口 select_action()。
  - ACT:底层神经网络(CVAE + Transformer 编解码器),真正完成“观测 → 动作序列”的计算。
"""

import math
from collections import deque
from collections.abc import Callable
from itertools import chain

import einops
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


class ACTPolicy(PreTrainedPolicy):
    """
    动作分块 Transformer 策略(ACT)。

    对外暴露两个核心入口:
      - forward(batch):训练时用。前向一次并计算损失(L1 动作重建损失 +(可选)VAE 的 KL 损失)。
      - select_action(batch):推理时用。每次返回“一个”动作(内部用动作队列缓存已预测的整段动作)。

    论文:https://huggingface.co/papers/2304.13705
    """

    config_class = ACTConfig
    name = "act"

    def __init__(
        self,
        config: ACTConfig,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.model = ACT(config)

        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)

        self.reset()

    def get_optim_params(self) -> dict:
        # TODO(aliberts, rcadene): As of now, lr_backbone == lr
        # Should we remove this and just `return self.parameters()`?
        return [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not n.startswith("model.backbone") and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if n.startswith("model.backbone") and p.requires_grad
                ],
                "lr": self.config.optimizer_lr_backbone,
            },
        ]

    def reset(self):
        """This should be called whenever the environment is reset."""
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()  # 推理阶段不需要梯度,关闭以省显存、提速
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """给定一帧观测,返回“单个”要在环境/真机里执行的动作。

        模型一次会预测一整段动作(chunk),但控制回路每一步只需要一个动作。这里用一个动作队列
        self._action_queue 缓存已经预测好的一段动作:队列空了才重新跑一次网络补满队列,否则直接
        从队列左端弹出一个,避免每一步都推理一次(既慢又浪费)。
        """
        self.eval()  # 强制 eval 模式:队列被逐步消费期间,策略可能被外部切回 train,这里确保始终处于推理状态

        if self.config.temporal_ensemble_coeff is not None:
            # 时间集成(temporal ensembling)分支:每一步都重新预测整段,并与历史各次预测按指数权重融合。
            # 该模式要求 n_action_steps == 1(见 configuration_act.py 的校验),因此不走队列逻辑。
            actions = self.predict_action_chunk(batch)
            action = self.temporal_ensembler.update(actions)
            return action

        # n_action_steps > 1 的常规分支:队列耗尽时,预测一整段动作,只保留前 n_action_steps 步填入队列。
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]

            # model 输出形状为 (batch_size, n_action_steps, action_dim);而队列按“时间步”逐个存放,
            # 每个元素形状 (batch_size, action_dim)。故先 transpose(0,1) 变成 (n_action_steps, batch_size, action_dim)
            # 再逐个 extend 进队列,这样每次 popleft 得到的就是某一时间步、整个 batch 的动作。
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()  # 弹出并返回队首(最早未执行)的那一步动作

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """给定观测,预测“一整段”动作,返回形状 (batch, chunk_size, action_dim)。"""
        self.eval()

        if self.config.image_features:
            batch = dict(batch)  # 浅拷贝:下面要往 batch 里加一个新 key,浅拷贝可避免污染调用方传入的原字典
            # 把配置里列出的多个相机图像张量收集成一个列表,统一放到 OBS_IMAGES 这个 key 下,交给底层网络处理
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions = self.model(batch)[0]  # self.model 返回 (actions, (mu, log_sigma)),推理只需要动作,取 [0]
        return actions

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """训练/验证入口:把一个 batch 送入网络,前向一次并计算损失。返回 (总损失, 各分项损失字典)。"""
        if self.config.image_features:
            batch = dict(batch)  # 浅拷贝,理由同 predict_action_chunk:避免往调用方的原字典里塞 key
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        # actions_hat:预测的动作序列,形状 (B, chunk_size, action_dim)
        # (mu_hat, log_sigma_x2_hat):VAE 隐变量分布的参数(均值、2·log(标准差));不使用 VAE 时为 (None, None)
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)

        # 主损失:预测动作与真值动作 batch[ACTION] 的 L1 距离。
        # reduction="none" 先保留逐元素误差;再乘以 ~action_is_pad 把“为凑满 chunk 而补的填充帧”屏蔽掉
        # (action_is_pad 中填充位为 True,取反后填充位=0、有效位=1);unsqueeze(-1) 让 (B, chunk) 的
        # mask 能广播到 (B, chunk, action_dim)。最后 .mean() 在所有有效元素上求平均。
        l1_loss = (
            F.l1_loss(batch[ACTION], actions_hat, reduction="none") * ~batch["action_is_pad"].unsqueeze(-1)
        ).mean()

        loss_dict = {"l1_loss": l1_loss.item()}
        if self.config.use_vae:
            # KL 散度 Dₖₗ(隐变量后验分布 ‖ 标准正态 N(0,I)),把隐空间往标准正态拉,起正则化作用。
            # 先对每个隐维度独立算 KL,再沿隐维度求和得到每个样本的总 KL,最后对 batch 取平均。
            # 闭式公式见 VAE 原论文附录 B(https://huggingface.co/papers/1312.6114)。
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - (log_sigma_x2_hat).exp())).sum(-1).mean()
            )
            loss_dict["kld_loss"] = mean_kld.item()
            # 总损失 = L1 重建损失 + kl_weight · KL 损失;kl_weight 越大越强调隐空间规整(默认 10.0)。
            loss = l1_loss + mean_kld * self.config.kl_weight
        else:
            loss = l1_loss

        return loss, loss_dict


class ACTTemporalEnsembler:
    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:
        """时间集成(temporal ensembling),对应论文算法 2(https://huggingface.co/papers/2304.13705)。

        权重按 wᵢ = exp(-temporal_ensemble_coeff · i) 计算(w₀ 对应最“旧”的那次预测),再除以 Σwᵢ 归一化到和为 1。
        系数取值的直觉:
            - 取 0:所有历史预测等权平均。
            - 取正:越旧的预测权重越大。
            - 取负:越新的预测权重越大。
        注意:原始 ACT 采用的默认值为 0.01,即更偏重较旧的预测(实验表明过度偏重最新预测反而可能削弱动作分块的收益)。

        这里采用“在线”增量方式更新加权平均,而不是缓存全部历史动作再离线平均。对一个一维序列,等价写法大致如下:

        ```
        import torch

        seq = torch.linspace(8, 8.5, 100)
        print(seq)

        m = 0.01
        exp_weights = torch.exp(-m * torch.arange(len(seq)))
        print(exp_weights)

        # Calculate offline
        avg = (exp_weights * seq).sum() / exp_weights.sum()
        print("offline", avg)

        # Calculate online
        for i, item in enumerate(seq):
            if i == 0:
                avg = item
                continue
            avg *= exp_weights[:i].sum()
            avg += item * exp_weights[i]
            avg /= exp_weights[: i + 1].sum()
        print("online", avg)
        ```
        """
        self.chunk_size = chunk_size
        self.ensemble_weights = torch.exp(-temporal_ensemble_coeff * torch.arange(chunk_size))
        self.ensemble_weights_cumsum = torch.cumsum(self.ensemble_weights, dim=0)
        self.reset()

    def reset(self):
        """Resets the online computation variables."""
        self.ensembled_actions = None
        # (chunk_size,) count of how many actions are in the ensemble for each time step in the sequence.
        self.ensembled_actions_count = None

    def update(self, actions: Tensor) -> Tensor:
        """
        Takes a (batch, chunk_size, action_dim) sequence of actions, update the temporal ensemble for all
        time steps, and pop/return the next batch of actions in the sequence.
        """
        self.ensemble_weights = self.ensemble_weights.to(device=actions.device)
        self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device=actions.device)
        if self.ensembled_actions is None:
            # Initializes `self._ensembled_action` to the sequence of actions predicted during the first
            # time step of the episode.
            self.ensembled_actions = actions.clone()
            # Note: The last dimension is unsqueeze to make sure we can broadcast properly for tensor
            # operations later.
            self.ensembled_actions_count = torch.ones(
                (self.chunk_size, 1), dtype=torch.long, device=self.ensembled_actions.device
            )
        else:
            # self.ensembled_actions will have shape (batch_size, chunk_size - 1, action_dim). Compute
            # the online update for those entries.
            self.ensembled_actions *= self.ensemble_weights_cumsum[self.ensembled_actions_count - 1]
            self.ensembled_actions += actions[:, :-1] * self.ensemble_weights[self.ensembled_actions_count]
            self.ensembled_actions /= self.ensemble_weights_cumsum[self.ensembled_actions_count]
            self.ensembled_actions_count = torch.clamp(self.ensembled_actions_count + 1, max=self.chunk_size)
            # The last action, which has no prior online average, needs to get concatenated onto the end.
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)
            self.ensembled_actions_count = torch.cat(
                [self.ensembled_actions_count, torch.ones_like(self.ensembled_actions_count[-1:])]
            )
        # "Consume" the first action.
        action, self.ensembled_actions, self.ensembled_actions_count = (
            self.ensembled_actions[:, 0],
            self.ensembled_actions[:, 1:],
            self.ensembled_actions_count[1:],
        )
        return action


class ACT(nn.Module):
    """动作分块 Transformer(ACT):ACTPolicy 背后真正干活的神经网络。

    命名约定:代码里出现 `vae_encoder`、`encoder`、`decoder` 三个词,含义如下:
        - `vae_encoder`:CVAE 中的编码器,把“目标动作序列 + 条件(机器人关节状态)”编码成隐变量分布。
          它只在“开启 VAE 且处于训练”时使用,推理时完全不参与。
        - `encoder` / `decoder`:一个带交叉注意力的标准 Transformer 编码器-解码器,它整体充当 CVAE 的“解码器”。
          这里去掉 `vae_` 前缀,是因为本模型也支持关闭变分目标(此时 `vae_encoder` 整个丢弃,模型与 VAE 再无关联)。
        下图展示三者的连接关系(推理时只走右侧的 Transformer 编码器-解码器):

                                 Transformer
                                 Used alone for inference
                                 (acts as VAE decoder
                                  during training)
                                ┌───────────────────────┐
                                │             Outputs   │
                                │                ▲      │
                                │     ┌─────►┌───────┐  │
                   ┌──────┐     │     │      │Transf.│  │
                   │      │     │     ├─────►│decoder│  │
              ┌────┴────┐ │     │     │      │       │  │
              │         │ │     │ ┌───┴───┬─►│       │  │
              │ VAE     │ │     │ │       │  └───────┘  │
              │ encoder │ │     │ │Transf.│             │
              │         │ │     │ │encoder│             │
              └───▲─────┘ │     │ │       │             │
                  │       │     │ └▲──▲─▲─┘             │
                  │       │     │  │  │ │               │
                inputs    └─────┼──┘  │ image emb.      │
                                │    state emb.         │
                                └───────────────────────┘
    """

    def __init__(self, config: ACTConfig):
        # 采用 BERT 风格的 VAE 编码器,输入 token 序列为 [cls, robot_state, *动作序列]。
        # 其中 cls token 对应的输出会被用来生成隐变量分布的参数(形如 [*均值, *log方差])。
        super().__init__()
        self.config = config

        if self.config.use_vae:
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)
            # 把机器人关节状态投影到隐藏维 D 的线性层
            if self.config.robot_state_feature:
                self.vae_encoder_robot_state_input_proj = nn.Linear(
                    self.config.robot_state_feature.shape[0], config.dim_model
                )
            # 把动作(关节空间目标)投影到隐藏维 D 的线性层
            self.vae_encoder_action_input_proj = nn.Linear(
                self.config.action_feature.shape[0],
                config.dim_model,
            )
            # 把 VAE 编码器输出(cls token)投影到隐变量分布的参数空间;维度 latent_dim×2:一半是均值、一半是 log 方差
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            # VAE 编码器输入用的固定正弦位置编码;unsqueeze(0) 补出 batch 维。
            # 输入 token 数 = 1(cls) + chunk_size(动作序列),若含机器人状态再 +1
            num_input_token_encoder = 1 + config.chunk_size
            if self.config.robot_state_feature:
                num_input_token_encoder += 1
            self.register_buffer(
                "vae_encoder_pos_enc",
                create_sinusoidal_pos_embedding(num_input_token_encoder, config.dim_model).unsqueeze(0),
            )

        # 图像特征提取主干(ResNet)
        if self.config.image_features:
            backbone_model = getattr(torchvision.models, config.vision_backbone)(
                replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
                weights=config.pretrained_backbone_weights,
                norm_layer=FrozenBatchNorm2d,
            )
            # 注意:这里假定使用的是 ResNet 系列(故取 layer4 作为最终特征图)。
            # 注意:下面 IntermediateLayerGetter 的 forward 返回字典 {"feature_map": 输出}。
            self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})

        # 主 Transformer(开启变分目标训练时,它整体充当 CVAE 的“解码器”)
        self.encoder = ACTEncoder(config)
        self.decoder = ACTDecoder(config)

        # Transformer 编码器的输入投影层。token 序列结构为
        # [latent, (robot_state), (env_state), (图像特征图的各个像素点)]。
        if self.config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(
                self.config.robot_state_feature.shape[0], config.dim_model
            )
        if self.config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(
                self.config.env_state_feature.shape[0], config.dim_model
            )
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        if self.config.image_features:
            self.encoder_img_feat_input_proj = nn.Conv2d(
                backbone_model.fc.in_features, config.dim_model, kernel_size=1
            )
        # Transformer 编码器里“非图像”1D token 的位置编码
        n_1d_tokens = 1  # latent 占 1 个
        if self.config.robot_state_feature:
            n_1d_tokens += 1
        if self.config.env_state_feature:
            n_1d_tokens += 1
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        if self.config.image_features:
            self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)

        # Transformer 解码器
        # 解码器的可学习位置编码(DETR object query 风格:每个 query 负责输出动作序列中的一步)
        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)

        # 作用在解码器输出上的最终动作回归头:把 D 维隐藏向量线性映射到 action_dim 维动作
        self.action_head = nn.Linear(config.dim_model, self.config.action_feature.shape[0])

        self._reset_parameters()

    def _reset_parameters(self):
        """对 Transformer 参数做 Xavier 均匀初始化(与原始实现一致)。"""
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        """动作分块 Transformer 的一次前向(可选带 VAE 编码器)。

        入参 `batch` 的结构:
        {
            [robot_state_feature](可选):(B, state_dim) 机器人本体状态(如各关节角 + 夹爪开合)。

            [image_features]:(B, n_cameras, C, H, W) 多相机图像。
                以及/或者
            [env_state_feature]:(B, env_dim) 环境状态(一般仿真里才有)。

            [action_feature](可选,仅“用 VAE 训练”时提供):(B, chunk_size, action_dim) 真值动作序列。
        }

        返回:
            (B, chunk_size, action_dim) 预测的动作序列;
            以及隐变量分布参数 (均值, log(σ²)),两者形状均为 (B, L),L 为隐空间维度;不使用 VAE 时为 (None, None)。
        """
        if self.config.use_vae and self.training:
            assert ACTION in batch, (
                "actions must be provided when using the variational objective in training mode."
            )

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]

        # 准备要送入 Transformer 编码器的隐变量 latent
        if self.config.use_vae and ACTION in batch and self.training:
            # 构造 VAE 编码器的输入序列:[cls, *机器人关节状态, *动作序列]
            cls_embed = einops.repeat(
                self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size
            )  # (B, 1, D):可学习的 cls 向量,复制到 batch 里每个样本
            if self.config.robot_state_feature:
                robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                robot_state_embed = robot_state_embed.unsqueeze(1)  # (B, 1, D):关节状态线性投影到隐藏维 D
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])  # (B, S, D):动作序列投影到隐藏维,S=chunk_size

            if self.config.robot_state_feature:
                vae_encoder_input = [cls_embed, robot_state_embed, action_embed]  # (B, S+2, D)
            else:
                vae_encoder_input = [cls_embed, action_embed]
            vae_encoder_input = torch.cat(vae_encoder_input, axis=1)

            # 准备固定的正弦位置编码。
            # 注意:detach() 未必必要,但沿用原始实现保持一致,以防意外。
            pos_embed = self.vae_encoder_pos_enc.clone().detach()  # (1, S+2, D)

            # 为 Transformer 编码器准备 key padding mask。序列开头有 1~2 个额外 token(cls,以及可选的机器人状态),
            # 具体几个取决于是否使用状态输入。mask 中 False 表示“不是填充 token”(即有效,需要参与注意力)。
            cls_joint_is_pad = torch.full(
                (batch_size, 2 if self.config.robot_state_feature else 1),
                False,
                device=batch[OBS_STATE].device,
            )
            key_padding_mask = torch.cat(
                [cls_joint_is_pad, batch["action_is_pad"]], axis=1
            )  # (bs, seq+1 或 +2)

            # 前向通过 VAE 编码器,取 cls token 的输出,用于生成隐变量分布参数。
            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),
                pos_embed=pos_embed.permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]  # 取出 class token,形状 (B, D)
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            # 注意:这里存的是 2·log(σ),沿用原始实现的写法(后面除以 2 再 exp 即可还原标准差 σ)。
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]

            # 重参数化技巧(reparameterization trick):latent = μ + σ·ε,其中 ε~N(0, I)。
            # 把随机性移到 ε 上,采样这一步才可导,梯度得以回传到 μ、σ。
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            # 不使用 VAE(以及所有推理场景):隐变量直接置零,相当于取分布均值,行为变确定性。
            mu = log_sigma_x2 = None
            # TODO(rcadene, alexander-soare): 去掉 .to 调用以加速前向;可预先算好放进 buffer
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
                batch[OBS_STATE].device
            )

        # 组装 Transformer 编码器的输入 token 序列:[隐变量, (机器人状态), (环境状态), (各相机图像块…)]
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]  # 第 1 个 token:隐变量投影到 D 维
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        # 机器人本体状态 token(各关节角 + 夹爪)
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        # 环境状态 token(一般仅仿真环境才有)
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))

        if self.config.image_features:
            # 逐个相机处理图像;不同相机的 H、W 可能不同,但展平后的 token 数 H*W 需一致。
            # 注意:若改动这一段,请在 MPS 设备上验证梯度稳定(不出现爆炸或 NaN)。
            for img in batch[OBS_IMAGES]:
                cam_features = self.backbone(img)["feature_map"]  # ResNet 主干提取特征图,形状 (B, C, H, W)
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)  # 2D 正弦位置编码
                cam_features = self.encoder_img_feat_input_proj(cam_features)  # 1x1 卷积把通道数压到 D 维

                # 把特征图展平成序列:(B, C, H, W) -> (H*W, B, C),即每个空间位置当作一个 token
                cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
                cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")

                # 直接把该相机的全部图像 token 追加进编码器输入序列(不额外累积再拼接)
                encoder_in_tokens.extend(list(cam_features))
                encoder_in_pos_embed.extend(list(cam_pos_embed))

        # 把所有 token 沿“序列”维堆叠成一个张量:(seq_len, B, D)
        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)

        # 送入 Transformer 编码器,得到融合了隐变量 / 状态 / 图像的上下文特征 (seq_len, B, D)
        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        # 解码器输入 query 全部初始化为 0,共 chunk_size 个(对应要预测的 chunk_size 步动作)。
        # 真正区分每一步的是下面的可学习位置编码 decoder_pos_embed(DETR 风格的 object query)。
        # TODO(rcadene, alexander-soare): 去掉 device 调用;预先算好放进 buffer
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )

        # 换回 (B, chunk_size, D) 的常规排布
        decoder_out = decoder_out.transpose(0, 1)

        actions = self.action_head(decoder_out)  # 线性回归头:每个 query 输出一步动作 → (B, chunk_size, action_dim)

        return actions, (mu, log_sigma_x2)


class ACTEncoder(nn.Module):
    """便捷模块:顺序跑过多个编码器层,末尾可选接一个 LayerNorm。"""

    def __init__(self, config: ACTConfig, is_vae_encoder: bool = False):
        super().__init__()
        self.is_vae_encoder = is_vae_encoder
        num_layers = config.n_vae_encoder_layers if self.is_vae_encoder else config.n_encoder_layers
        self.layers = nn.ModuleList([ACTEncoderLayer(config) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(config.dim_model) if config.pre_norm else nn.Identity()

    def forward(
        self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x


class ACTEncoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)

        # Feed forward layers.
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.dropout = nn.Dropout(config.dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)

        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)

        self.activation = get_activation_fn(config.feedforward_activation)
        self.pre_norm = config.pre_norm

    def forward(self, x, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x if pos_embed is None else x + pos_embed
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)
        x = x[0]  # 取 [0]:MultiheadAttention 返回 (输出, 注意力权重),这里只要输出
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x


class ACTDecoder(nn.Module):
    def __init__(self, config: ACTConfig):
        """便捷模块:顺序跑过多个解码器层,末尾接一个 LayerNorm。"""
        super().__init__()
        self.layers = nn.ModuleList([ACTDecoderLayer(config) for _ in range(config.n_decoder_layers)])
        self.norm = nn.LayerNorm(config.dim_model)

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x, encoder_out, decoder_pos_embed=decoder_pos_embed, encoder_pos_embed=encoder_pos_embed
            )
        if self.norm is not None:
            x = self.norm(x)
        return x


class ACTDecoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        self.multihead_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)

        # Feed forward layers.
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.dropout = nn.Dropout(config.dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)

        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.norm3 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)

        self.activation = get_activation_fn(config.feedforward_activation)
        self.pre_norm = config.pre_norm

    def maybe_add_pos_embed(self, tensor: Tensor, pos_embed: Tensor | None) -> Tensor:
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        """
        参数:
            x: (解码器序列长度, Batch, Channel) 输入 token。
            encoder_out: (编码器序列长度, B, C) 编码器最后一层的输出特征,交叉注意力从这里读取信息。
            encoder_pos_embed: (ES, 1, C) 编码器侧 key 的位置编码。
            decoder_pos_embed: (DS, 1, C) 解码器侧 query 的位置编码。
        返回:
            (DS, B, C) 解码器输出特征。
        """
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self.maybe_add_pos_embed(x, decoder_pos_embed)
        x = self.self_attn(q, k, value=x)[0]  # 只取注意力输出,丢弃注意力权重
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.multihead_attn(
            query=self.maybe_add_pos_embed(x, decoder_pos_embed),
            key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            value=encoder_out,
        )[0]  # 只取注意力输出,丢弃注意力权重
        x = skip + self.dropout2(x)
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x


def create_sinusoidal_pos_embedding(num_positions: int, dimension: int) -> Tensor:
    """1D 正弦位置编码,做法同论文《Attention is All You Need》。

    参数:
        num_positions: 需要的 token 位置数量。
    返回: (num_positions, dimension) 位置编码张量。

    """

    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / dimension) for hid_j in range(dimension)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(num_positions)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1
    return torch.from_numpy(sinusoid_table).float()


class ACTSinusoidalPositionEmbedding2d(nn.Module):
    """2D 正弦位置编码,思路类似《Attention Is All You Need》,用于给图像特征图上每个空间位置编码。

    区别在于:位置索引被归一化到 [0, 2π] 区间(严格说,下界在竖直方向是 1/H、水平方向是 1/W)。
    """

    def __init__(self, dimension: int):
        """
        Args:
            dimension: The desired dimension of the embeddings.
        """
        super().__init__()
        self.dimension = dimension
        self._two_pi = 2 * math.pi
        self._eps = 1e-6
        # Inverse "common ratio" for the geometric progression in sinusoid frequencies.
        self._temperature = 10000

    def forward(self, x: Tensor) -> Tensor:
        """
        参数:
            x: (B, C, H, W) 的 2D 特征图,为它生成位置编码。
        返回:
            (1, C, H, W) 对应的正弦位置编码。
        """
        not_mask = torch.ones_like(x[0, :1])  # (1, H, W)
        # 注意:y_range、x_range 相当于 range(1, H+1) 和 range(1, W+1),而多数实现用的是 range(0, H)、range(0, W)。
        # 这里保持原样以对齐原始实现。
        y_range = not_mask.cumsum(1, dtype=torch.float32)
        x_range = not_mask.cumsum(2, dtype=torch.float32)

        # 把位置索引“归一化”到 [0, 2π] 区间。
        # 注意:分母加 epsilon 理论上不必要(y_range、x_range 按构造均非零),此处是沿用原始实现的产物。
        y_range = y_range / (y_range[:, -1:, :] + self._eps) * self._two_pi
        x_range = x_range / (x_range[:, :, -1:] + self._eps) * self._two_pi

        inverse_frequency = self._temperature ** (
            2 * (torch.arange(self.dimension, dtype=torch.float32, device=x.device) // 2) / self.dimension
        )

        x_range = x_range.unsqueeze(-1) / inverse_frequency  # (1, H, W, 1)
        y_range = y_range.unsqueeze(-1) / inverse_frequency  # (1, H, W, 1)

        # 注意:先 stack 再 flatten,得到的是正弦、余弦项交错排列的结果。
        # pos_embed_x、pos_embed_y 的形状均为 (1, H, W, C // 2)。
        pos_embed_x = torch.stack((x_range[..., 0::2].sin(), x_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_embed_y = torch.stack((y_range[..., 0::2].sin(), y_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_embed = torch.cat((pos_embed_y, pos_embed_x), dim=3).permute(0, 3, 1, 2)  # (1, C, H, W)

        return pos_embed


def get_activation_fn(activation: str) -> Callable:
    """根据字符串名返回对应的激活函数。"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")
