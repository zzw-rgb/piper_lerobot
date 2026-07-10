# TD-MPC 策略中文导读

## 模块简介

TD-MPC 是 model-based reinforcement learning（基于模型的强化学习）路线：学习潜在动力学、价值/奖励和策略，并通过时间差分目标训练。它与本仓库默认的离线示教模仿学习路径不同。

## 适合谁

- 已理解环境、reward、episode、replay buffer 和 actor/critic 的读者；
- 想研究“预测环境动态 + 规划/策略”而非纯行为克隆的人。

## 安装、数据、训练与推理

代码依赖包含在项目中，但 TD-MPC 需要能够交互并提供奖励、终止条件的环境。`piper_real/` 当前只录制示教和评估数据，没有为 Piper 定义 reward 或在线安全探索流程，因此不能只把 `policy_type` 改成 `tdmpc` 就用于真机训练。若要接入，需要先设计环境接口、奖励、回放缓冲与安全约束。

## 文件结构

- `configuration_tdmpc.py`：环境、时间尺度、优化与模型超参数；
- `processor_tdmpc.py`：状态/图像和动作处理；
- `modeling_tdmpc.py`：潜在动力学、价值、奖励、actor 与训练目标。

## 常见问题与学习建议

- reward 缺失时不是简单的配置报错，而是训练问题本身尚未定义；
- 真机在线探索存在设备风险，应先在仿真验证；
- 先学习本仓库的 ACT 数据流，再补强化学习基础后阅读 TD-MPC。

项目结构和真机边界见 [根 README](../../../../README.md)。
