# Real-Time Chunking（RTC）中文导读

## 模块简介

RTC（Real-Time Chunking，实时动作分块）是推理阶段增强方法，不是独立 policy。它在机器人执行当前动作块的同时请求新动作，并把新旧动作块衔接起来，用于降低 flow-matching 策略的推理延迟和块切换停顿。

当前实现面向 π₀、π₀.₅、SmolVLA 等 flow-matching 动作分块策略。

## 适合谁

- 已经能稳定部署基础策略，开始关注真实控制频率和推理延迟的人；
- 想理解动作队列、后台线程和新旧动作块融合的人。

## 安装、数据、推理

RTC 不改变训练数据格式，也不单独训练模型。使用前先安装目标策略依赖，再参考：

```bash
python examples/rtc/eval_with_real_robot.py \
    --policy.path=<checkpoint> \
    --rtc.enabled=true \
    --robot.type=piper_follower \
    --task="<task>"
```

上面只展示参数结构；Piper 相机、设备和频率需要结合实际命令确认。`piper_real/deploy.py` 当前没有直接启用 RTC。

## 文件结构

- `configuration_rtc.py`：执行 horizon、引导权重和注意力调度；
- `action_queue.py`：待执行动作队列；
- `modeling_rtc.py`：RTC 推理包装；
- `latency_tracker.py`、`debug_*`：延迟测量与调试。

## 常见问题与学习建议

- 队列补充阈值必须覆盖推理延迟，否则机器人会等动作；
- RTC 提升时序连续性，但不能修复错误的单位、归一化或检查点；
- 先稳定跑通非 RTC 部署，再记录延迟并逐步启用。

论文：[Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339)。实现许可证沿用 LeRobot 的 Apache 2.0。
