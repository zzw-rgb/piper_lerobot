# piper_lerobot 零基础学习导读

> 适用代码:本仓库根目录(HuggingFace **LeRobot** 库 + **Piper** 机械臂定制)
> 面向:会 Python、懂一点深度学习,但没读过这个库的人。
> 目标:用最短路径搞懂「这个项目是什么、四条主线怎么跑通、我该按什么顺序读、哪里能改」。
>
> 定位约定:本文主要用「文件名 + 函数/类名」定位代码(行号会随注释增改而漂移,故只在少数地方给"约 N 行"作参考)。

---

## 0. 一句话概括

这是一套**真机模仿学习(imitation learning)闭环**:用 **Piper 主臂(leader)遥操作从臂(follower)** 采集"看到什么图像 + 机械臂什么姿态 → 该做什么动作"的示范数据,训练一个**策略网络**(默认 **ACT**,也支持 **pi05** 这类视觉-语言-动作大模型),再把训练好的策略部署回真机,让机械臂**自主完成任务**(如"把苹果放进篮子")。

放进"采数据 → 训练 → 部署"的大图里,本项目**四条主线**正好覆盖整个闭环:

```
[主线B] 遥操作+采数据 ──> 数据集(parquet+mp4) ──> [主线A] 训练ACT ──> checkpoint ──> [主线C] 部署/推理 ──> 真机自主执行
                                                    └─> [主线D] 训练/推理 pi05(VLA 大模型,可替代 ACT)
```

---

## 1. 快速上手路线图(强烈建议按此顺序读)

如果你只有半天,想最快看懂"一个策略是怎么训练出来、又怎么让机械臂动起来的",按这个顺序:

| 步骤 | 读什么 | 你会搞懂 |
|---|---|---|
| ① | 本文档第 3 节(前置知识)| 动作分块、归一化、CVAE 等词是什么意思 |
| ② | 本文档第 4 节 · 主线A(ACT 训练)+ 源码 `policies/act/modeling_act.py` | 一个 batch 的数据怎么变成 loss(**整个项目最核心**)|
| ③ | 本文档第 4 节 · 主线B(采数据)+ `robots/piper_follower/piper_follower.py` | 数据集里那一帧 `(observation, action)` 到底是什么、7 维怎么来的 |
| ④ | 本文档第 4 节 · 主线C(推理)+ `modeling_act.py` 的 `select_action` | 训练好的模型怎么一步步出动作、驱动机械臂 |
| ⑤ | 第 5 节(Piper 硬件与数据格式)、第 6 节(可改点)| 单位/维度这些"魔鬼细节",以及你能动手改哪里 |
| ⑥(选)| 主线D(pi05)| VLA 大模型和 ACT 差在哪 |

> **只盯两个函数就能抓住 80% 的精髓**:`ACTPolicy.forward`(训练怎么算 loss)和 `ACTPolicy.select_action`(推理怎么出动作)。二者都在 [modeling_act.py](../../src/lerobot/policies/act/modeling_act.py),且已加详细中文注释。

---

## 2. 项目结构地图(只列你会用到的)

```
piper_lerobot/
├── src/lerobot/
│   ├── scripts/                    ← 四个命令行入口(主线的起点)
│   │   ├── lerobot_teleoperate.py  ← 遥操作(主臂带从臂)
│   │   ├── lerobot_record.py       ← 采数据(遥操作 + 录制)
│   │   ├── lerobot_train.py        ← 训练(主线A/D 入口)
│   │   └── lerobot_eval.py         ← 仿真评测
│   ├── policies/                   ← 各种策略(模型)
│   │   ├── act/                    ← ★ACT:configuration/modeling/processor 三件套
│   │   ├── pi05/                   ← pi05(VLA 大模型)
│   │   └── rtc/                    ← RTC 实时分块(真机部署平滑)
│   ├── robots/piper_follower/      ← ★Piper 从臂(执行端)
│   ├── teleoperators/piper_leader/ ← ★Piper 主臂(遥操作端)
│   ├── motors/piper/               ← ★Piper 底层电机通信(piper_sdk / CAN,单位换算在这)
│   ├── cameras/                    ← 相机(opencv)
│   ├── datasets/                   ← LeRobotDataset(采数据写盘、训练读盘)
│   ├── processor/                  ← 归一化 / 改名 / 上设备 等"处理步骤"流水线
│   ├── policies/factory.py         ← make_policy:按名字造出策略
│   └── async_inference/            ← 异步推理(显存不够时,推理放远程服务器)
├── examples/rtc/eval_with_real_robot.py  ← ★真机部署(pi05/pi0/smolvla)
├── README.md                     ← 项目总览、安装和真机运行命令
├── CODE_LEARNING_PATH_zh.md      ← 规范化学习顺序与最小运行路径
├── ANNOTATION_REPORT_zh.md       ← 本轮注释/文档整理报告
└── docs/study/                     ← 本导读所在
```

带 ★ 的是「Piper 定制 + 你最该读」的部分。其余 `policies/` 下的 diffusion、vqbet、tdmpc、sac、smolvla、groot 等策略本项目基本用不到,可先忽略。

---

## 3. 先学什么(前置知识清单)

读之前把这几个概念搞懂到"能自己讲清"的程度即可,不必深究数学推导:

- [ ] **模仿学习 / 行为克隆(Behavior Cloning)** —— 核心就是监督学习:输入观测,输出"专家会做的动作",用回归 loss 拟合。→ 主线A 的 loss 就是这个思想。
- [ ] **动作分块(action chunking)** —— 模型**一次预测未来一整段动作**(如 100 步),而不是每步只预测 1 步。能说清"为什么这样能减少误差累积、让动作更连贯"即可。→ 贯穿 ACT 的训练和推理。
- [ ] **归一化 / 反归一化(normalize / unnormalize)** —— 训练在"零均值单位方差"的空间里进行;推理时模型输出要**还原**回真实物理量(弧度、米)才能发给机械臂。知道"训练在归一化空间、推理要还原"这一点就够。→ 在 `processor/` 流水线里做,**极易踩坑**。
- [ ] **CVAE(条件变分自编码器)的直觉** —— ACT 训练时用一个额外的编码器把"真值动作序列"压成一个隐变量 `z`,让模型学到"人类示范的多样性";推理时 `z` 直接置零。只需理解"训练多一条 VAE 支路、推理不用它 + 多一项 KL 损失"。→ 主线A。
- [ ] **Transformer 的 encoder/decoder + 交叉注意力** —— 知道"encoder 融合多种输入 token、decoder 用一组 query 输出一段序列"的直觉即可。→ ACT 网络主体。
- [ ] **ResNet 提图像特征** —— 知道它把一张图变成一个特征图 `(C,H,W)`,再拍平成一串 token 喂给 Transformer。→ 主线A 的视觉分支。
- [ ] **gym 的 `reset()` / `step(action)` 接口** —— 仿真评测(主线C)靠这两个函数推进环境。→ 只在仿真评测用到。
- [ ] **(主线D 才需要)flow matching / 扩散去噪的直觉** —— pi05 不是直接回归动作,而是从噪声出发迭代"去噪"成动作序列。只需直觉理解。

> 第 3 节是这份文档的灵魂:上面每一条都**真的会在某条主线的某一步用到**,不是通用凑数。读到对应主线卡住时,回来重看这一条。

---

## 4. 四条主线详解

### 主线 A:ACT 训练(从数据集到一个训练好的策略)★最该先读

**一句话**:反复从数据集取一批 `(观测, 真值动作段)`,送进 ACT 网络前向算出"预测动作段",和真值比 L1 距离(加一项 VAE 的 KL 正则),反向传播更新参数。

**调用链 / 数据流**(入口 [lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py) 的 `train()`):

```
命令行参数 → TrainPipelineConfig
   │
   ▼
make_dataset(cfg)                                  # datasets/factory.py:造 LeRobotDataset
   │   dataset[idx] → 一帧: {observation.state (7,), observation.images.top/wrist/down, action (chunk,7), action_is_pad ...}
   ▼
make_policy(cfg.policy, ds_meta)                   # policies/factory.py:按 cfg.policy.type="act" 造 ACTPolicy
   │
   ▼
make_pre_post_processors(...)                      # 造归一化流水线(preprocessor/postprocessor)
   │
   ▼
DataLoader(EpisodeAwareSampler)                    # 打包成 batch (B, ...)
   │
   ▼ ── 主循环 for step in range(steps) ──
   batch = next(dl_iter)
   batch = preprocessor(batch)                     # ★归一化 + 上设备 + 加batch维(processor/)
   loss, _ = update_policy(...) → policy.forward(batch)   # ★前向算loss
   accelerator.backward(loss); optimizer.step()    # 反向 + 更新
   │
   ▼
周期性 save_checkpoint / (仿真)eval
```

**关键站点**:

- **`datasets/lerobot_dataset.py : LeRobotDataset.__getitem__`** —— 取一帧。低维字段(`observation.state`、`action`)从 parquet 读;图像字段按时间戳**从 mp4 解码**;因为 ACT 的 `action_delta_indices = range(chunk_size)`(见 [configuration_act.py](../../src/lerobot/policies/act/configuration_act.py) 的 `action_delta_indices`),`action` 会取出**从当前帧往后 chunk_size 步**的一整段,不足处用 `action_is_pad=True` 标记。
  - 输入:一个整数 idx → 输出:一个 dict,`action` 形状 `(chunk_size, 7)`,`observation.state` 形状 `(7,)`,三个相机各一张图。

- **`processor` 流水线(预处理)** —— 见 [policies/act/processor_act.py](../../src/lerobot/policies/act/processor_act.py) 的 `make_act_pre_post_processors`。预处理顺序:`Rename → 加batch维 → 上设备 → 归一化(MEAN_STD)`;归一化用数据集统计量 `dataset.meta.stats`(mean/std),实现于 [processor/normalize_processor.py](../../src/lerobot/processor/normalize_processor.py) 的 `NormalizerProcessorStep`。
  - **易踩坑**:模型看到的永远是**归一化后**的数,不是弧度/米原值。调试形状/数值时务必记得这一层。

- **`policies/act/modeling_act.py : ACTPolicy.forward`** —— ★训练心脏。已加详细中文注释。
  - 先 `self.model(batch)` 前向得到 `actions_hat (B, chunk, 7)` 和 VAE 隐变量参数 `(mu, log_sigma)`。
  - `l1_loss`:预测动作与真值 `batch["action"]` 的 L1 距离,**乘 `~action_is_pad` 屏蔽填充帧**再取平均。
  - `use_vae` 时加 `kld_loss`(把隐空间拉向标准正态),总 `loss = l1_loss + kl_weight * kld_loss`(`kl_weight` 默认 10)。

- **`ACT.forward`(底层网络)** —— ★数据流心脏,已逐段加中文注释。三步:
  1.(仅训练且开 VAE)VAE 编码器吃 `[cls, 关节状态, 动作序列]`,输出隐变量分布 → 重参数化采样得 `latent`;推理时 `latent` 置零。
  2. Transformer 编码器把 `[latent, 关节状态, (环境状态), 各相机图像块…]` 融合成上下文。图像经 ResNet → 1×1 卷积压到 `dim_model=512` 维 → 拍平成 token。
  3. Transformer 解码器用 `chunk_size` 个可学习 query(DETR 风格)交叉注意力读上下文,`action_head` 线性回归出 `(B, chunk, 7)` 动作序列。

- **`lerobot_train.py : update_policy`** —— 一个训练步:`forward → backward → 梯度裁剪 → optimizer.step`。用 `accelerate` 库自动管理混合精度和多卡。

**读完主线A你应能回答**:一个 idx 怎么变成含 chunk 段动作的一帧?loss 由哪两部分组成、`action_is_pad` 干嘛?推理时 VAE 为什么不参与?

---

### 主线 B:遥操作 + 采数据(造出数据集)

**一句话**:主臂 leader 每一小步读自己的关节角,(经处理后)发给从臂 follower 执行;采数据时同时把"从臂看到的图像 + 从臂关节状态"和"这一步的动作"打包成一帧,存进 `LeRobotDataset`,最后编码成 parquet + mp4。

**遥操作调用链**(入口 [lerobot_teleoperate.py](../../src/lerobot/scripts/lerobot_teleoperate.py) 的 `teleop_loop`,`while True`):

```
teleop.get_action()            # PIPERLeader 读主臂关节 → {joint_1.pos: rad, ..., gripper.pos: m}
   │  (teleop_action_processor,默认恒等透传)
   ▼
robot.send_action(action)      # PIPERFollower 下发到从臂
   ▼
busy_wait(1/fps - dt)          # 限速,默认 fps=60
```

**采数据调用链**(入口 [lerobot_record.py](../../src/lerobot/scripts/lerobot_record.py) 的 `record` → `record_loop`,每帧):

```
obs = robot.get_observation()                     # 从臂关节状态(7,) + 三相机图像
observation_frame = build_dataset_frame(..., "observation")
act = teleop.get_action()                          # 主臂读数(遥操作分支)
robot.send_action(...)                             # 下发从臂
── ★方案B ── action = robot.get_record_action_from_follower()   # 存入数据集的 action = 从臂"发送指令后"的编码器实测回读!
action_frame = build_dataset_frame(..., "action")
dataset.add_frame({**obs, **action, "task": ...}) # 追加到内存 buffer,图像先写临时PNG
   │  (一个 episode 结束)
   ▼
dataset.save_episode()                             # 落盘 parquet + 编码 mp4
```

**关键站点 / 必须理解的三个"魔鬼细节"**:

1. **`motors/piper/piper.py` 的单位换算**(全套单位的唯一来源):
   - 关节:piper_sdk 给的是 **0.001 度整数**,`read` 时 `rad = raw / 57324.840764` 转弧度,`write` 时反向。→ **数据集里关节存的是弧度**。
   - 夹爪:sdk 字段 `grippers_angle` 实际是线性行程,`read` 时 `m = raw / 1_000_000` 转米。→ **数据集里夹爪存的是米**(量程约 0~0.08m)。
   - `calibrate()` 实际只是"回零位"(写 `init_joint_position=[0]*7`),**没有真正的关节零点标定文件**。

2. **`robots/piper_follower/piper_follower.py : send_action` 的 EMA 平滑**:从臂对主臂目标做指数移动平均 `cmd = α·目标 + (1-α)·上次cmd`,抑制主臂抖动。`α` 由 `--robot.teleop_joint_alpha`(默认 0.25)、`--robot.teleop_gripper_alpha`(默认 0.5)控制,`1.0` 等价关闭平滑。

3. **★方案 B(`record_action_from_follower=True`,默认开)**:存进数据集的 `action` **不是主臂原始指令,而是从臂执行后编码器读回的真实关节**。从 [lerobot_record.py](../../src/lerobot/scripts/lerobot_record.py) 的 `record_loop` 可看到时间语义:同一帧 `observation` 在发送指令**前**采集、`action` 在发送**后**采集。这是本项目**最反直觉**的点,训练时按此一致使用即可;想恢复"action=主臂指令"设 `--robot.record_action_from_follower=false`。

**一帧数据的确切结构**(Piper 默认配置):

| key | shape | 含义 |
|---|---|---|
| `action` | `(7,)` | 6 关节(弧度)+ 1 夹爪(米);默认为从臂实测回读 |
| `observation.state` | `(7,)` | 从臂当前 6 关节 + 夹爪 |
| `observation.images.top` | `(640, 480, 3)` | 顶部相机(config 480×640 + rotation=90 → 输出 H=640,W=480)|
| `observation.images.wrist` | `(480, 640, 3)` | 腕部相机 |
| `observation.images.down` | `(480, 640, 3)` | 下方相机 |
| `timestamp/frame_index/episode_index/index/task_index` | | 数据集自动追加 |

> 维度和相机数都能改:关节/夹爪在 `motors/piper/piper.py` 的电机字典;相机在 [config_piper_follower.py](../../src/lerobot/robots/piper_follower/config_piper_follower.py)。

---

### 主线 C:推理 / 部署(让训练好的策略驱动机械臂)

分**仿真评测**和**真机部署**两条支路。

#### C-1 仿真评测(入口 [lerobot_eval.py](../../src/lerobot/scripts/lerobot_eval.py))

```
make_policy(加载checkpoint) → make_env(建仿真环境)
   │
   ▼  eval_policy → rollout(单次回合):
policy.reset(); obs = env.reset(seed)
while 未done 且 step<max:
    obs = preprocess + 归一化
    action = policy.select_action(obs)     # ★推理出一个动作
    action = 反归一化 → numpy
    obs, reward, done, info = env.step(action)   # 环境推进
统计 pc_success(成功率)、sum_reward
```

- 核心函数:`rollout`(最内层单回合循环)、`eval_policy`(跑多回合 + 统计成功率)。
- **易踩坑**:`eval_policy` 里用 done **首次出现的位置**做 mask,把回合结束后多余的步截断掉,再算成功率——这是初学者最易看错的地方。

#### C-2 `select_action`:动作分块在推理时怎么走(★核心机制)

[modeling_act.py](../../src/lerobot/policies/act/modeling_act.py) 的 `ACTPolicy.select_action`(已加详细注释):

- 维护一个动作队列 `_action_queue`(长度 `n_action_steps`)。
- 队列空了 → 调 `predict_action_chunk` 跑一次网络,预测 `chunk_size`(默认 100)步,**只取前 `n_action_steps` 步**填入队列。
- 队列非空 → 直接 `popleft` 弹一个,**不再跑网络**。
- 所以:**预测一大段、执行一小段、执行完再重新预测**。`chunk_size` 是预测长度,`n_action_steps` 是执行长度,二者在 [configuration_act.py](../../src/lerobot/policies/act/configuration_act.py) 配置。
- 可选 **temporal ensembling**(`temporal_ensemble_coeff`):每步都重新预测整段,并与历史各次预测按指数权重在线加权平均,动作更平滑,但要求 `n_action_steps=1`(每步都得推理)。

#### C-3 真机部署(入口 [examples/rtc/eval_with_real_robot.py](../../examples/rtc/eval_with_real_robot.py))

- **双线程架构**,经 `ActionQueue` 通信:
  - **推理线程 `get_actions`**:队列快空时,读 obs → 预处理 → `policy.predict_action_chunk(...)` 预测一段 → `merge` 进队列。
  - **执行线程 `actor_control`**:按 `1/fps` 的节奏从队列取动作 → `robot.send_action` 下发从臂;用 `time.sleep` 补偿控制频率。
- **⚠ 重要限制**:此脚本开头 `assert` **只支持 pi05 / pi0 / smolvla**,**不支持 ACT**。ACT 的真机部署走 `lerobot-record` 的 policy 分支(录制时用策略预测代替遥操作)或异步推理。
- **RTC(real-time chunking,实时分块)**,代码在 [policies/rtc/](../../src/lerobot/policies/rtc):解决"推理有延迟时,新预测的动作段头部与上一段没执行完的尾部**衔接不平滑**"的问题。做法是把新 chunk 的生成当作 inpainting,用 prefix guidance 软约束,让新段头部贴合旧段前缀,同时丢弃 `real_delay` 个已被执行掉的动作补偿延迟。
  - 与 temporal ensembling 的区别:RTC 作用在 **flow matching/扩散去噪过程内部**(适用 pi0/pi05/smolvla);temporal ensembling 作用在 **多个重叠 chunk 的输出上**做加权平均(适用 ACT 这类回归策略)。
  - ⚠ 诚实标注:RTC 内部的时间符号约定与 guidance 权重公式是从 openpi 改编的,结构对应 real-time chunking 论文,但**未逐行验证数学等价性**,深究时以论文为准。

---

### 主线 D:pi05(视觉-语言-动作 VLA 大模型,可替代 ACT)

**一句话**:pi05 在 ACT 的"图像+状态→动作"基础上,**加入了语言指令**,用 **PaliGemma(视觉-语言大模型)** 做主干,并用 **flow matching** 生成动作(而非直接回归)。它和 ACT 共用同一套训练主线(主线A),只是换了 `--policy.type=pi05`。

**与 ACT 的关键区别**(基于 `policies/pi05/`):

| 维度 | ACT | pi05 |
|---|---|---|
| 语言指令 | 无 | **有**:把 `Task:… State:… Action:` 拼成文本,PaliGemma tokenizer 分词 |
| 主干 | ResNet + 自建 Transformer | **PaliGemma**(Gemma-2B 语言 + SigLIP 视觉)+ 300M 动作专家 |
| 动作生成 | 回归(`action_head` 直接输出)| **flow matching**:从噪声出发 Euler 积分去噪(默认 10 步)|
| 归一化 | MEAN_STD 等 | STATE/ACTION 用 **分位数(QUANTILES)** |
| 权重加载 | 基类默认 | 覆写 `from_pretrained`,加载并转换 **openpi 预训练权重** |
| chunk/执行 | 100 / 100(默认)| 50 / 50;内部把动作维 pad 到 32 |

- pi05 需要**先下载预训练权重**(如 `lerobot/pi05_base`)再微调,显存需求远大于 ACT。
- pi05 的 `select_action` 在开启 RTC 时会 `assert` 禁止,必须用 `predict_action_chunk`。

---

## 5. Piper 硬件与数据格式速查(魔鬼细节合集)

- **动作/状态维度**:`7 = 6 关节 + 1 夹爪`。改维度动 `motors/piper/piper.py`。
- **单位**:关节 = **弧度**;夹爪 = **米**(约 0~0.08m)。换算常数 `57324.840764 = 1000×180/π` 在 `motors/piper/piper.py`。
- **相机**:默认 3 个(top/wrist/down),通道硬编码 3;设备名用 udev 别名 `/dev/video_top` 等。改相机动 [config_piper_follower.py](../../src/lerobot/robots/piper_follower/config_piper_follower.py)。
- **通信**:全部经 `piper_sdk.C_PiperInterface_V2`(内部封装 SocketCAN),`can_name` 是 Linux SocketCAN 接口名(`can_follower`/`can_master`)。
- **默认处理管线是恒等透传**:遥操作/采数据里的 `teleop_action_processor`、`robot_action_processor` 等默认什么都不做,初学者可先当"直连"。
- **仅 Linux**:相机走 `cv2.CAP_V4L2`、CAN 走 SocketCAN,所以采数据/真机部署必须在 Linux 上跑;Windows 本机只用于读代码。

> ⚠ 探索代码时发现几处**疑似死代码/潜在坑**(需真机运行确认,不影响主流程):`piper_follower.py` 的 `is_connected`/`is_calibrated` property 会访问 bus 上不存在的属性;`camera_features` 用了相机没有的 `channels` 属性。主循环实际不走这些分支,故实跑不炸,但改代码时留意。

---

## 6. 可修改 / 创新点

落到真实文件/字段,从易到难:

| 想达到的效果 | 改哪里 | 怎么改 | 注意什么 |
|---|---|---|---|
| 调训练规模/超参 | 命令行 或 [configuration_act.py](../../src/lerobot/policies/act/configuration_act.py) | `--batch_size`、`--steps`、`chunk_size`、`n_action_steps`、`kl_weight`、`dim_model` | `n_action_steps ≤ chunk_size`;显存不够先降 batch_size |
| 换/加相机 | [config_piper_follower.py](../../src/lerobot/robots/piper_follower/config_piper_follower.py) | 增删 `cameras` 字典项 | 数据集特征键会随之变;训练/推理要一致 |
| 动作更平滑(推理)| `select_action` / config | 开 `temporal_ensemble_coeff`(如 0.01)| 必须同时设 `n_action_steps=1`,推理变慢 |
| 遥操作更稳/更跟手 | `--robot.teleop_joint_alpha` 等 | 调 EMA 系数(小=稳、大=跟手)| 太小会有明显延迟 |
| 改动作表示 | `motors/piper/piper.py` + 归一化 | 改单位换算/维度 | 采集与训练/推理必须同一套表示,否则模型输出发到真机会乱 |
| 关掉 VAE 支路做消融 | `configuration_act.py` | `use_vae=False` | loss 只剩 L1;对比能理解 VAE 的作用 |
| 换策略架构 | `--policy.type` | 换 `act`/`pi05`/`diffusion`… | pi05 要预训练权重 + 大显存 |
| 自定义损失/结构 | [modeling_act.py](../../src/lerobot/policies/act/modeling_act.py) `ACTPolicy.forward` / `ACT.forward` | 加损失项、改 backbone、加输入模态 | 改完先小步训练验证不炸(见第 7 节)|

---

## 7. 在 Linux 上验证 / 跑起来

> 本机(Windows)只写代码,不运行。以下命令到 **Linux** 机器执行,把结果/报错反馈回来再继续。环境:`conda activate lerobot`,目录:`cd piper_lerobot`。

**① 跑通一小步训练**(验证主线A没断,10 步很快):
```bash
lerobot-train \
  --dataset.repo_id=jokeru/record2 \
  --policy.type=act \
  --output_dir=outputs/train/smoke_test \
  --job_name=smoke \
  --policy.device=cuda \
  --wandb.enable=false \
  --batch_size=8 \
  --steps=10 \
  --num_workers=4
```
看到 loss 正常打印、`outputs/` 下生成 checkpoint 即说明训练主线通了。

**② 遥操作 / 采数据**(需真机 + 相机,见 [README.md](../../README.md) 的完整准备步骤):
```bash
bash find_all_can_port.sh
bash can_activate.sh can_master 1000000 "<你的主臂CAN口>"
bash can_activate.sh can_follower 1000000 "<你的从臂CAN口>"
lerobot-teleoperate --robot.type=piper_follower --teleop.type=piper_leader --display_data=true
```

**③ 想确认某个张量形状**:在 [modeling_act.py](../../src/lerobot/policies/act/modeling_act.py) 的 `ACT.forward` 里临时加 `print(actions.shape)`,再跑命令①,观察输出(应为 `(B, chunk_size, 7)`)。

**④ 完整采集/训练/部署命令**:见 [README.md](../../README.md) 和 [piper_real 操作手册](../../piper_real/README.md)。

---

## 8. 读完你应该能回答

1. 一个数据集样本 `dataset[idx]` 到底是什么?`action` 为什么是 `(chunk_size, 7)` 而不是 `(7,)`?
2. ACT 的 loss 由哪两部分组成?`action_is_pad` 和 `kl_weight` 各起什么作用?
3. 推理时 `select_action` 为什么不是每步都跑网络?`chunk_size` 和 `n_action_steps` 有什么区别?
4. Piper 的 7 维动作是怎么来的?关节和夹爪各是什么单位?数据集里的 `action` 默认存的是主臂指令还是从臂回读?
5. pi05 比 ACT 多了什么?为什么它能"听懂"任务指令?
6. 如果我想让机械臂动作更平滑,该改哪个参数、有什么代价?

---

## 附:已加中文注释的源码文件

以下文件的核心部分已就地加详细中文注释(**只加注释、不改动任何代码逻辑**),按主线组织:

**ACT 训练主线**
- [policies/act/modeling_act.py](../../src/lerobot/policies/act/modeling_act.py) —— ACT 策略与网络(训练/推理入口 + CVAE/Transformer 数据流),全文中文化
- [policies/act/configuration_act.py](../../src/lerobot/policies/act/configuration_act.py) —— 所有超参数说明
- [policies/act/processor_act.py](../../src/lerobot/policies/act/processor_act.py) —— 归一化 / 反归一化流水线
- [scripts/lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py) —— 训练循环(update_policy + train 主循环)

**Piper 定制**
- [motors/piper/piper.py](../../src/lerobot/motors/piper/piper.py) —— 单位换算、读写硬件
- [robots/piper_follower/piper_follower.py](../../src/lerobot/robots/piper_follower/piper_follower.py) + config —— 从臂(EMA 平滑、方案 B)
- [teleoperators/piper_leader/piper_leader.py](../../src/lerobot/teleoperators/piper_leader/piper_leader.py) + config —— 主臂(遥操作动作来源)

**采数据 / 遥操作主线**
- [scripts/lerobot_teleoperate.py](../../src/lerobot/scripts/lerobot_teleoperate.py) —— 遥操作主循环
- [scripts/lerobot_record.py](../../src/lerobot/scripts/lerobot_record.py) —— 采数据循环(record_loop,含方案 B)

**推理 / 部署主线**
- [scripts/lerobot_eval.py](../../src/lerobot/scripts/lerobot_eval.py) —— 仿真评测(rollout + eval_policy 成功率统计)
- [examples/rtc/eval_with_real_robot.py](../../examples/rtc/eval_with_real_robot.py) —— 真机部署(推理线程 + 执行线程)
- [policies/rtc/modeling_rtc.py](../../src/lerobot/policies/rtc/modeling_rtc.py) —— RTC 实时分块(概念注释,数学部分已标注来源与"未逐行验证")

**pi05(VLA)主线**
- [policies/pi05/configuration_pi05.py](../../src/lerobot/policies/pi05/configuration_pi05.py) —— pi05 配置(与 ACT 差异一目了然)
- [policies/pi05/modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) —— 关键方法(flow matching 采样、推理/训练接口、openpi 权重加载)

> 在 Linux 上用 `git diff` 或直接看文件即可对照注释。
> 说明:超大文件(如 modeling_pi05.py 的 VLA 底层实现)只对与学习目标最相关的关键方法加注释,不是逐行全覆盖;RTC 的数学公式如实标注了来源与未逐行验证之处。
