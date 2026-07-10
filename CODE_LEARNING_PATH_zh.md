# Piper × LeRobot 代码学习路径

这份清单面向会基本 Python、但没有系统学过具身智能或 LeRobot 的读者。建议先沿 Piper 真机闭环理解“数据如何产生、策略如何学习、动作如何回到机器人”，再选择一个模型深入。

## 1. 先建立基础概念

| 概念 | 在本项目中的含义 |
| --- | --- |
| Embodied AI（具身智能） | 模型通过真实机器人与环境交互，而不只处理离线文本或图像 |
| Agent（智能体） | 这里可把“策略 + Piper 从臂”整体看成智能体 |
| Environment（环境） | 桌面、物体、相机视野和人工复位共同构成真实环境 |
| Observation（观测） | 三路相机图像加从臂 6 个关节和夹爪状态 |
| Action（动作） | 6 个关节目标加 1 个夹爪目标，共 7 维 |
| Reward（奖励） | 强化学习的反馈信号；当前 Piper 主流程是模仿学习，不直接用奖励训练 |
| Episode（回合） | 一次从开始录制到任务结束的完整示教或评估过程 |
| Trajectory（轨迹） | 一个回合中按时间排列的观测与动作序列 |
| Policy（策略） | 根据当前观测（以及语言指令）预测下一步或一段动作的模型 |
| Imitation Learning（模仿学习） | 用人类遥操作示教作为监督信号学习策略 |
| Reinforcement Learning（强化学习） | 通过奖励与环境交互优化策略；不是 `piper_real/` 默认路径 |
| Rollout（交互采样） | 让策略连续执行动作并观察后续结果的过程 |
| Batch（一批数据） | 训练时一次送入模型的多个样本 |
| Loss（损失） | 衡量预测动作与示教动作差异，用于反向传播 |
| Checkpoint（检查点） | 保存的模型、优化器与训练状态；部署时加载其中的预训练模型目录 |
| Vision Encoder（视觉编码器） | 把相机图像变成模型可以处理的特征 |
| Language Instruction（语言指令） | YAML 中的 `task`，如“拿起苹果并放入篮子” |
| Action Chunk（动作块） | 模型一次预测未来多步动作，降低逐步推理抖动和延迟 |
| Robot Controller（机器人控制器） | 本项目中由 Piper SDK/CAN 适配层负责把目标动作下发到硬件 |

## 2. 先看项目入口

按下面顺序阅读，不要一开始就在 250 多个框架文件中跳转：

1. [`README.md`](README.md)：知道安装、硬件准备和标准命令。
2. [`piper_real/README.md`](piper_real/README.md)：知道五个脚本的分工。
3. [`piper_real/config/act_pnp.yaml`](piper_real/config/act_pnp.yaml)：用最简单的 ACT 配置理解一份任务如何贯穿三阶段。
4. [`piper_real/_common.py`](piper_real/_common.py)：理解 YAML 如何变成原生 LeRobot 参数。
5. [`piper_real/collect_data.py`](piper_real/collect_data.py)、[`train.py`](piper_real/train.py)、[`deploy.py`](piper_real/deploy.py)：理解项目封装没有重写底层算法。

为什么先看 ACT：它是监督式模仿学习，输入、动作块和 loss 比 VLA 更容易建立直觉，也不依赖预训练语言模型。

## 3. 整体运行流程

### 3.1 采集与训练

```text
任务 YAML
  → 主臂/从臂与相机配置
  → 主臂产生专家动作
  → 从臂执行并回读
  → LeRobotDataset 保存 episode
  → Dataset / DataLoader 组成 batch
  → 预处理与归一化
  → Policy 预测动作
  → Loss
  → Optimizer 更新参数
  → Checkpoint
```

### 3.2 真机推理与评估

```text
任务 YAML
  → 加载 pretrained_model
  → 连接从臂与相机
  → 获取 observation
  → 预处理
  → Policy 预测 action / action chunk
  → 反归一化
  → follower 执行动作
  → 录制评估 episode
  → 人工或外部流程统计成功率
```

当前 `deploy.py` 会录制评估数据，但没有内置自动任务成功判定；success rate（成功率）需要人工标注或另行实现评估器。

## 4. 数据流

### 4.1 原始观测与动作

- 图像：`top`、`wrist`、`down` 三路相机；
- 状态：`observation.state`，7 维；
- 动作：`action`，7 维或一段 `chunk × 7`；
- 任务：`task` / `single_task` 语言字符串；
- 单位：关节为弧度，夹爪行程为米。

单位换算的唯一硬件入口是 [`src/lerobot/motors/piper/piper.py`](src/lerobot/motors/piper/piper.py)。第一次排查训练数值或真机动作异常时，先确认这里与数据集统计量是否一致。

### 4.2 Dataset 到 Batch

1. [`src/lerobot/scripts/lerobot_record.py`](src/lerobot/scripts/lerobot_record.py) 组织采集循环；
2. [`src/lerobot/datasets/lerobot_dataset.py`](src/lerobot/datasets/lerobot_dataset.py) 保存/读取 parquet、视频和元数据；
3. `DataLoader` 把多个样本堆叠成 batch；
4. [`src/lerobot/processor/`](src/lerobot/processor/) 完成重命名、设备迁移和归一化；
5. policy 接收标准化 batch，返回 loss 或动作；
6. checkpoint 保存模型，部署时再由 postprocessor 反归一化动作。

## 5. 模型结构怎么选

| 策略 | 输入重点 | 输出 | 本仓库定位 | 阅读建议 |
| --- | --- | --- | --- | --- |
| ACT | 图像 + 机器人状态 | 动作块 | 默认入门策略，可从零训练 | 最先学习 |
| pi05 | 图像 + 状态 + 语言 | flow matching 动作块 | 开放世界 VLA 微调 | ACT 跑通后再看 |
| SmolVLA | 图像 + 状态 + 语言 | 动作块 | 较轻量 VLA 微调 | 与 pi05 对比 |
| RTC | 已有 flow policy 的输出 | 动作块在线更新 | 推理增强，不是独立策略 | 最后学习 |
| Diffusion/VQ-BeT/TD-MPC/GR00T | 见各目录 README | 依策略而定 | 非默认 Piper 配置 | 按研究需要选读 |

模型和 policy 的关系：`modeling_*.py` 通常包含策略包装类和底层网络；policy 还负责加载权重、维护动作队列、计算 loss，并与 preprocessor/postprocessor 对接。

## 6. 训练逻辑

推荐沿 ACT 主线阅读：

1. [`piper_real/train.py`](piper_real/train.py)：YAML 到 CLI 参数；
2. [`src/lerobot/scripts/lerobot_train.py`](src/lerobot/scripts/lerobot_train.py)：数据集、策略、优化器、训练循环与 checkpoint；
3. [`src/lerobot/policies/act/configuration_act.py`](src/lerobot/policies/act/configuration_act.py)：`chunk_size`、`n_action_steps`、VAE 和 Transformer 超参数；
4. [`src/lerobot/policies/act/processor_act.py`](src/lerobot/policies/act/processor_act.py)：训练前归一化、部署后反归一化；
5. [`src/lerobot/policies/act/modeling_act.py`](src/lerobot/policies/act/modeling_act.py)：`forward` 如何计算动作 L1 loss 和 KL loss。

训练时需要能回答：

- batch 中每个 tensor（张量）的形状是什么；
- 为什么动作是未来一段而不是单步；
- `action_is_pad` 为什么要屏蔽回合尾部填充值；
- optimizer 在哪一步更新；
- checkpoint 保存在哪里、部署加载哪个子目录。

## 7. 推理与评估逻辑

1. [`piper_real/deploy.py`](piper_real/deploy.py) 把检查点路径传给 `lerobot-record`；
2. `PIPERFollower.get_observation()` 读取状态和相机；
3. preprocessor 把观测转换为策略输入；
4. `policy.select_action()` 或 `predict_action_chunk()` 预测动作；
5. postprocessor 恢复真实物理单位；
6. `PIPERFollower.send_action()` 平滑并下发硬件；
7. 评估观测和动作被记录成新的数据集。

如果研究 RTC，再读 [`examples/rtc/eval_with_real_robot.py`](examples/rtc/eval_with_real_robot.py) 和 [`src/lerobot/policies/rtc/`](src/lerobot/policies/rtc/)。RTC 使用后台推理和动作队列减少动作块切换带来的停顿，但当前 `piper_real/deploy.py` 没有直接开启 RTC。

## 8. 环境与机器人交互

仿真项目通常有 `reset()`、`step(action)`、reward 和 done；本项目主路径是真机：

- `reset`：回合之间由人工重新摆放物体；
- observation space：三路图像 + 7 维状态；
- action space：7 维关节/夹爪位置目标；
- reward：默认没有自动奖励；
- done：由录制时长、操作者结束或外部逻辑决定；
- controller：`PiperMotorsBus` 通过 `piper_sdk` 和 SocketCAN 下发目标。

不要把仿真环境中的归一化动作范围直接当成真机物理量。任何动作空间变化都应先在空载、低速和可急停条件下验证。

## 9. 推荐阅读顺序

| 阶段 | 文件/目录 | 学习目标 | 难度 | 阅读建议 |
| --- | --- | --- | --- | --- |
| 1 | `README.md`、`piper_real/README.md` | 建立运行地图 | 入门 | 先看命令和目录 |
| 2 | `piper_real/config/act_pnp.yaml` | 理解一份配置贯穿全流程 | 入门 | 逐字段对应脚本 |
| 3 | `piper_real/*.py` | 理解封装层只翻译参数 | 入门 | 重点看 `build_argv` |
| 4 | `motors/piper/piper.py` | 理解硬件单位与 7 维动作 | 中等 | 手工验证一次换算 |
| 5 | `piper_follower.py`、`piper_leader.py` | 理解 observation/action 来源 | 中等 | 画出主从臂数据流 |
| 6 | `lerobot_record.py`、`lerobot_dataset.py` | 理解 episode 如何落盘 | 较难 | 跟一帧数据走完整链路 |
| 7 | ACT config/processor/modeling | 理解 batch、loss、动作块 | 核心难点 | 先看接口，再看网络细节 |
| 8 | `lerobot_train.py` | 理解训练循环和 checkpoint | 较难 | 对照一次小规模训练日志 |
| 9 | `deploy.py` + policy 推理接口 | 理解模型如何驱动真机 | 核心难点 | 同时核对反归一化与安全 |
| 10 | pi05/SmolVLA/RTC | 扩展到 VLA 与实时推理 | 核心难点 | 按研究需求选读 |

更深入的函数级讲解见 [`docs/study/piper_lerobot_零基础学习导读.md`](docs/study/piper_lerobot_零基础学习导读.md)。

## 10. 新手常见卡点

| 卡点 | 解决建议 |
| --- | --- |
| 文件太多，不知道哪些属于 Piper | 先只看 `piper_real/` 和三个 `piper*` 硬件目录 |
| 分不清状态和动作 | 画一条时间线：先读观测，再发目标，再读从臂实际位置 |
| 张量形状混乱 | 每次写出 batch 维 B、时间维 T、动作维 7、图像维 C/H/W |
| 训练值和真机单位对不上 | 同时检查数据集 stats、processor 和 `piper.py` 单位换算 |
| checkpoint 路径不清楚 | 部署需要指向 `.../pretrained_model`，不是只指向上层输出目录 |
| VLA 显存不足 | 先用 ACT 跑通；再降低 batch 或启用适用的混合精度/梯度检查点 |
| README 命令能打印但真机不动 | `--dry-run` 只验证参数，不验证 CAN、相机、SDK 和硬件安全 |

## 11. 最小运行路径

按风险由低到高执行：

1. 创建 Python 3.10 环境并安装依赖；
2. 运行 `python -m compileall piper_real src/lerobot examples`；
3. 对 ACT 配置运行采集、训练和部署的 `--dry-run`；
4. 准备或下载一个真实数据集，运行 `visualize_data.py` 检查回合；
5. 用 ACT 做很少步数的 smoke train，确认 loss 和 checkpoint；
6. 在急停可用、空载和低速条件下完成主从臂/相机自检；
7. 采集少量回合，先可视化检查动作与图像时间关系；
8. 扩大数据量并正式训练；
9. 部署前再次核对检查点、相机键、动作单位和归一化统计；
10. 只修改一个简单参数（如 ACT `chunk_size` 或训练 `steps`），记录对结果的影响。

完成这条路径后，再选择 pi05、SmolVLA 或 RTC，避免同时引入硬件、数据、模型和实时推理四类变量。
