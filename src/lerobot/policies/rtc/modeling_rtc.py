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

"""
LeRobot 的实时分块(Real-Time Chunking, RTC)实现。

算法出自 Physical Intelligence 的 real-time-chunking 工作。
参考文献:https://www.physicalintelligence.company/download/real_time_chunking.pdf
"""

import logging
import math

import torch
from torch import Tensor

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.debug_tracker import Tracker

logger = logging.getLogger(__name__)


class RTCProcessor:
    """面向动作分块策略的实时分块(RTC)处理器。

    实现 RTC 的几项关键技术:速度(velocity)计算、前缀注意力(prefix attention)、自适应分块处理。
    要解决的问题:推理存在延迟时,让“新预测的动作段”头部平滑衔接“上一段还没执行完的前缀”,避免动作跳变。
    仅适用于 flow matching / 扩散式策略(pi0/pi05/smolvla),ACT 这类回归策略用 temporal ensembling 而非 RTC。
    """

    def __init__(self, rtc_config: RTCConfig):
        self.rtc_config = rtc_config

        self.tracker = None

        if rtc_config.debug:
            self.tracker = Tracker(
                enabled=rtc_config.debug,
                maxlen=rtc_config.debug_maxlen,
            )

    # ====================== Tracker Proxy Methods ======================
    def track(
        self,
        time: float | Tensor,
        x_t: Tensor | None = None,
        v_t: Tensor | None = None,
        x1_t: Tensor | None = None,
        correction: Tensor | None = None,
        err: Tensor | None = None,
        weights: Tensor | None = None,
        guidance_weight: float | Tensor | None = None,
        inference_delay: int | None = None,
        execution_horizon: int | None = None,
        **metadata,
    ) -> None:
        """Proxy method to track debug information.

        If tracker is None or disabled, this method does nothing.
        Otherwise, it forwards the call to tracker.track().
        """
        if self.tracker is not None:
            self.tracker.track(
                time=time,
                x_t=x_t,
                v_t=v_t,
                x1_t=x1_t,
                correction=correction,
                err=err,
                weights=weights,
                guidance_weight=guidance_weight,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                **metadata,
            )

    def get_all_debug_steps(self) -> list:
        """Get all debug steps from tracker.

        Returns empty list if tracker is disabled or None.
        """
        if self.tracker is not None:
            return self.tracker.get_all_steps()
        return []

    def is_debug_enabled(self) -> bool:
        """Check if debug tracking is enabled.

        Returns True if tracker exists and is enabled.
        """
        return self.tracker is not None and self.tracker.enabled

    def reset_tracker(self) -> None:
        """Reset the tracker, clearing all recorded steps.

        Does nothing if tracker is None.
        """
        if self.tracker is not None:
            self.tracker.reset()

    # ====================== End Tracker Proxy Methods ======================

    def denoise_step(
        self,
        x_t,
        prev_chunk_left_over,
        inference_delay,
        time,
        original_denoise_step_partial,
        execution_horizon=None,
    ) -> Tensor:
        """在已有去噪器外面套一层 RTC 引导(guidance)。

        本方法包装一个原始去噪回调(它只吃 x_t、返回基础去噪速度 v_t),再利用“上一段未执行完的前缀”
        对去噪过程施加 RTC 前缀引导,让新动作段的头部贴合旧段前缀。

        参数:
            x_t (Tensor): 当前待去噪的隐状态,形状 (B, T, A) 或 (T, A)。
            prev_chunk_left_over (Tensor | None): 上一段未执行完的前缀,形状 (B, T_prev, A) 或 (T_prev, A);
                为 None 时不施加引导,直接返回原始去噪器的 v_t。
            inference_delay (int): 前缀中用于引导的时间步数(对应推理延迟)。
            time (float | Tensor): [0,1] 的归一化时间标量,需能与 x_t 广播。
            original_denoise_step_partial (Callable): 只吃 x_t、返回基础去噪速度的可调用对象。
            execution_horizon (int | None): 构造前缀权重用的 horizon;None 时用 config 的 execution_horizon。

        返回:
            Tensor: 施加引导后的速度,形状与 v_t 相同。

        说明:
            - 输入为 2D 时临时补/去 batch 维。
            - prev_chunk_left_over 比当前 chunk 短时,右侧补零到等长。
            - 前缀权重由 get_prefix_weights(inference_delay, execution_horizon, T) 构造,再广播到 (B, T, A)。
            - 引导修正量用 autograd 计算:x1_t = x_t + time·v_t,error = (prev_chunk_left_over - x1_t)·weights。
            - 最终引导权重被 config 的 max_guidance_weight 上限截断。

        参考:https://www.physicalintelligence.company/download/real_time_chunking.pdf
        """

        # 原始实现里时间从 0→1,而本实现里时间从 1→0,所以这里把时间翻转一下
        tau = 1 - time

        if prev_chunk_left_over is None:
            # 第一步没有“上一段前缀”,不做引导,直接返回基础去噪速度 v_t
            v_t = original_denoise_step_partial(x_t)
            return v_t

        x_t = x_t.clone().detach()

        squeezed = False
        if len(x_t.shape) < 3:
            # Add batch dimension
            x_t = x_t.unsqueeze(0)
            squeezed = True

        if len(prev_chunk_left_over.shape) < 3:
            # Add batch dimension
            prev_chunk_left_over = prev_chunk_left_over.unsqueeze(0)

        if execution_horizon is None:
            execution_horizon = self.rtc_config.execution_horizon

        # 上一段前缀太短时,用很长的 execution_horizon 没意义(没那么多可衔接的动作),故截断到前缀长度
        if execution_horizon > prev_chunk_left_over.shape[1]:
            execution_horizon = prev_chunk_left_over.shape[1]

        batch_size = x_t.shape[0]
        action_chunk_size = x_t.shape[1]
        action_dim = x_t.shape[2]

        if prev_chunk_left_over.shape[1] < action_chunk_size or prev_chunk_left_over.shape[2] < action_dim:
            padded = torch.zeros(batch_size, action_chunk_size, action_dim).to(x_t.device)
            padded[:, : prev_chunk_left_over.shape[1], : prev_chunk_left_over.shape[2]] = prev_chunk_left_over
            prev_chunk_left_over = padded

        assert prev_chunk_left_over.shape == x_t.shape, (
            "The padded previous chunk must be the same size as the input tensor"
        )

        weights = (
            self.get_prefix_weights(inference_delay, execution_horizon, action_chunk_size)
            .to(x_t.device)
            .unsqueeze(0)
            .unsqueeze(-1)
        )

        # 用 autograd 计算“引导修正量”:先由速度 v_t 外推出干净动作估计 x1_t,再看它与目标前缀的加权误差 err,
        # 对 x_t 反向求梯度得到 correction,使 x_t 朝“贴合前缀”的方向被修正。
        with torch.enable_grad():
            v_t = original_denoise_step_partial(x_t)
            x_t.requires_grad_(True)

            x1_t = x_t - time * v_t  # noqa: N806  # 由当前速度外推得到的“干净动作”估计
            err = (prev_chunk_left_over - x1_t) * weights  # 与前缀的误差,按前缀权重加权
            grad_outputs = err.clone().detach()
            correction = torch.autograd.grad(x1_t, x_t, grad_outputs, retain_graph=False)[0]

        # 下面这段引导权重公式改编自 Physical Intelligence 的实现(数学等价性未逐行核验,深究请以论文为准)。
        # 直觉:随去噪进程调节引导强度,并用 max_guidance_weight 封顶,避免修正过猛导致动作发散。
        max_guidance_weight = torch.as_tensor(self.rtc_config.max_guidance_weight)
        tau_tensor = torch.as_tensor(tau)
        squared_one_minus_tau = (1 - tau_tensor) ** 2
        inv_r2 = (squared_one_minus_tau + tau_tensor**2) / (squared_one_minus_tau)
        c = torch.nan_to_num((1 - tau_tensor) / tau_tensor, posinf=max_guidance_weight)
        guidance_weight = torch.nan_to_num(c * inv_r2, posinf=max_guidance_weight)
        guidance_weight = torch.minimum(guidance_weight, max_guidance_weight)

        result = v_t - guidance_weight * correction  # 最终速度 = 基础速度 − 引导权重 · 修正量

        # 若前面临时补了 batch 维,这里去掉
        if squeezed:
            result = result.squeeze(0)
            correction = correction.squeeze(0)
            x1_t = x1_t.squeeze(0)
            err = err.squeeze(0)

        self.track(
            time=time,
            x1_t=x1_t,
            correction=correction,
            err=err,
            weights=weights,
            guidance_weight=guidance_weight,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
        )

        return result

    def get_prefix_weights(self, start, end, total):
        """构造长度为 total 的前缀权重向量:前 start 步(推理延迟内)权重≈1(强约束、近乎冻结),
        start~end(execution_horizon)之间按 schedule(ZEROS/ONES/LINEAR/EXP)递减,end 之后为 0(不约束)。
        """
        start = min(start, end)

        if self.rtc_config.prefix_attention_schedule == RTCAttentionSchedule.ZEROS:
            weights = torch.zeros(total)
            weights[:start] = 1.0
        elif self.rtc_config.prefix_attention_schedule == RTCAttentionSchedule.ONES:
            weights = torch.ones(total)
            weights[end:] = 0.0
        elif self.rtc_config.prefix_attention_schedule == RTCAttentionSchedule.LINEAR:
            lin_weights = self._linweights(start, end, total)
            weights = self._add_trailing_zeros(lin_weights, total, end)
            weights = self._add_leading_ones(weights, start, total)
        elif self.rtc_config.prefix_attention_schedule == RTCAttentionSchedule.EXP:
            lin_weights = self._linweights(start, end, total)
            lin_weights = lin_weights * torch.expm1(lin_weights).div(math.e - 1)
            weights = self._add_trailing_zeros(lin_weights, total, end)
            weights = self._add_leading_ones(weights, start, total)

        return weights

    def _linweights(self, start, end, total):
        skip_steps_at_end = max(total - end, 0)

        linspace_steps = total - skip_steps_at_end - start

        if end <= start or linspace_steps <= 0:
            return torch.tensor([])

        return torch.linspace(1, 0, linspace_steps + 2)[1:-1]

    def _add_trailing_zeros(self, weights, total, end):
        zeros_len = total - end

        if zeros_len <= 0:
            return weights

        zeros = torch.zeros(zeros_len)
        return torch.cat([weights, zeros])

    def _add_leading_ones(self, weights, start, total):
        ones_len = min(start, total)

        if ones_len <= 0:
            return weights

        ones = torch.ones(ones_len)
        return torch.cat([ones, weights])
