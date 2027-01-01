# Piper × LeRobot 真机模仿学习项目

基于 [jokeru8/piper_lerobot](https://github.com/jokeru8/piper_lerobot)（[LeRobot](https://github.com/huggingface/lerobot) 0.4.2 的 Piper 适配版）的 AgileX Piper 真机项目，覆盖“遥操作采集 → 数据核对 → 策略训练 → 真机部署 → 结果录制”的完整流程。

仓库中的项目级入口统一放在 [`piper_real/`](piper_real/)；[`src/lerobot/`](src/lerobot/) 是底层框架和 Piper 硬件适配层。日常换任务、换数据集或调训练参数时，优先修改 YAML，不要直接改底层 LeRobot 源码。

> **代码来源：** `src/lerobot/` 来自 Hugging Face LeRobot，其中的 Piper 适配（电机、主臂、从臂）来自 jokeru8。本仓库增加了 `piper_real/` 的一份 YAML 走完整流程的封装、前置自检和中文学习文档，并给部分上游文件补了中文注释。具体改动见 [`NOTICE`](NOTICE)。本仓库不是上述项目的官方版本。

> [!WARNING]
> 真机运行会驱动机械臂。首次运行、换 USB 口或更改动作表示后，请先空载、低速验证，并确保急停可用。本文档只能验证软件组织和命令构造，CAN 接线、相机序列号、关节限位与安全位形必须在现场确认。

## 目录

- [适用场景](#适用场景)
- [项目结构](#项目结构)
- [环境与安装](#环境与安装)
- [真机接口准备](#真机接口准备)
- [快速开始](#快速开始)
- [配置文件](#配置文件)
- [数据与模型流](#数据与模型流)
- [验证与排错](#验证与排错)
- [文档导航](#文档导航)
- [已知边界](#已知边界)

## 适用场景

本仓库适合：

- 使用 Piper 主臂（leader）遥操作 Piper 从臂（follower）采集示教数据；
- 使用 ACT、π₀.₅（pi05）或 SmolVLA 训练模仿学习策略；
- 把训练检查点部署回 Piper，从真实观测预测并执行动作；
- 学习 LeRobot 的数据集、策略、机器人和训练入口如何串成真机闭环。

不接真机时，仍可在 Windows/macOS 上阅读代码或执行 `--dry-run`；CAN、V4L2 相机和真机部署仅支持 Linux。

## 项目结构

```text
piper_lerobot/
├── piper_real/                    # 项目级真机入口：平时主要在这里工作
│   ├── config/                    # 一个任务一份 YAML，统一采集/训练/部署参数
│   ├── udev/                      # 相机设备别名规则模板
│   ├── _common.py                 # 配置解析、参数拼装、LeRobot 入口复用
│   ├── preflight.py               # CAN、相机和 piper_sdk 前置自检
│   ├── collect_data.py            # 1. 遥操作采集
│   ├── visualize_data.py          # 2. 回放核对数据
│   ├── train.py                   # 3. 训练策略
│   ├── deploy.py                  # 4. 真机部署并录制评估回合
│   └── push_dataset.py            # 可选：上传数据集到 Hugging Face Hub
├── src/lerobot/                   # LeRobot 0.4.2 底层框架（大部分来自上游）
│   ├── motors/piper/              # Piper SDK、CAN 和单位换算
│   ├── robots/piper_follower/     # 从臂、相机观测、动作执行
│   ├── teleoperators/piper_leader/# 主臂遥操作输入
│   ├── scripts/                   # lerobot-record/train/eval 等原生入口
│   ├── datasets/                  # LeRobotDataset 读写与视频处理
│   └── policies/                  # ACT、pi05、SmolVLA 等策略实现
├── examples/                      # 上游示例；不属于默认 Piper 流水线
├── docs/study/                    # 深入学习资料
├── utils/                         # 少量独立辅助脚本
├── CODE_LEARNING_PATH_zh.md       # 推荐阅读顺序与概念地图
├── ANNOTATION_REPORT_zh.md        # 注释和文档整理范围
├── pyproject.toml                 # Python 包、依赖和命令行入口
└── requirements.txt               # Piper 项目的推荐安装入口
```

详细的目录职责和“哪些文件适合改、哪些尽量不要动”，见 [`docs/PROJECT_STRUCTURE_zh.md`](docs/PROJECT_STRUCTURE_zh.md)。

## 环境与安装

### 1. 创建环境

```bash
conda create -n lerobot python=3.10
conda activate lerobot
cd /path/to/piper_lerobot
```

### 2. 安装推荐依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 会以 editable 模式安装本仓库，并启用 `pi`、`smolvla` 两组策略依赖，同时安装 `pyyaml`、`piper_sdk` 和 `python-can`。

按使用场景可精简：

| 场景 | 建议 |
| --- | --- |
| 只训练 ACT | 将 `-e .[pi,smolvla]` 简化为 `-e .`，无需 Piper SDK 时也可去掉硬件依赖 |
| 训练/可视化，不接真机 | 可不安装 `piper_sdk`、`python-can` |
| 使用 pi05 | 保留 `.[pi]`；首次运行会下载预训练权重 |
| 使用 SmolVLA | 保留 `.[smolvla]`；混合精度由 `accelerate` 控制 |

## 真机接口准备

### 1. 激活两路 CAN

```bash
cd /path/to/piper_lerobot/piper_real
bash find_all_can_port.sh
sudo bash can_activate.sh can_master   1000000 "<主臂 USB 地址>"
sudo bash can_activate.sh can_follower 1000000 "<从臂 USB 地址>"
```

主臂必须命名为 `can_master`，从臂必须命名为 `can_follower`。同一次开机中接口已经完成重命名时，可用：

```bash
sudo bash can_up.sh
```

### 2. 配置三路相机别名

根据 [`piper_real/udev/99-piper-cameras.rules`](piper_real/udev/99-piper-cameras.rules) 顶部说明填写相机序列号或 USB 端口，然后执行：

```bash
sudo cp piper_real/udev/99-piper-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger
ls -l /dev/video_top /dev/video_wrist /dev/video_down
```

### 3. 单独执行前置检查

```bash
cd /path/to/piper_lerobot/piper_real
python preflight.py
```

采集和部署脚本也会自动执行该检查；只有已经人工确认环境时才使用 `--skip-preflight`。

## 快速开始

下面以 pi05 抓放配置为例。ACT 与 SmolVLA 只需替换 `--config_path`。

```bash
conda activate lerobot
cd /path/to/piper_lerobot/piper_real

# 0. 不加载 torch、不连接真机，仅预览底层命令
python collect_data.py --config_path=config/pi05_pnp.yaml --dry-run

# 1. 主臂遥操作从臂并采集示教回合
python collect_data.py --config_path=config/pi05_pnp.yaml

# 2. 用 rerun 检查第 0 个回合的图像、状态和动作
python visualize_data.py --config_path=config/pi05_pnp.yaml --episode-index=0

# 3. 单卡训练
CUDA_VISIBLE_DEVICES=0 python train.py --config_path=config/pi05_pnp.yaml

# 4. 加载检查点，让策略驱动从臂，并录制评估回合
CUDA_VISIBLE_DEVICES=0 python deploy.py --config_path=config/pi05_pnp.yaml

# 5. 可选：把本地数据集上传到 Hub
python push_dataset.py --config_path=config/pi05_pnp.yaml
```

多卡训练示例：

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 \
    train.py --config_path=config/pi05_pnp.yaml
```

## 配置文件

现有模板：

| 文件 | 策略 | 适合用途 |
| --- | --- | --- |
| [`act_pnp.yaml`](piper_real/config/act_pnp.yaml) | ACT | 从零训练、结构清晰，适合作为第一条跑通链路 |
| [`pi05_pnp.yaml`](piper_real/config/pi05_pnp.yaml) | π₀.₅ | 使用视觉、语言和机器人状态的 VLA 微调 |
| [`smolvla_pnp.yaml`](piper_real/config/smolvla_pnp.yaml) | SmolVLA | 较轻量的 VLA 微调 |

统一 YAML 分为顶层字段和三个阶段：

| 区域 | 关键字段 | 作用 |
| --- | --- | --- |
| 顶层 | `task`, `fps` | 语言任务和录制帧率 |
| `collect` | `repo_id`, `num_episodes`, `episode_time_s`, `push_to_hub` | 采集目标与回合设置 |
| `train` | `policy_type`, `pretrained_path`, `dataset_repo_id`, `output_dir`, `steps` | 数据、策略、训练和检查点设置 |
| `train.policy_overrides` | `chunk_size`, `n_action_steps` 等 | 仅传给当前策略的专属字段 |
| `deploy` | `policy_path`, `eval_repo_id`, `num_episodes` | 推理检查点和评估录制设置 |

复制模板创建新任务时，至少检查：

1. `task` 是否准确描述当前操作；
2. `collect.repo_id` 和 `train.dataset_repo_id` 是否指向你自己的数据集；
3. `deploy.policy_path` 是否指向实际的 `pretrained_model` 目录；
4. `eval_repo_id` 是否会覆盖或混入已有评估集；
5. 相机名称、分辨率、帧率是否与采集数据一致。

未被封装脚本识别的 `--k=v` 会透传给底层 LeRobot，可用于一次性覆盖参数：

```bash
python train.py --config_path=config/act_pnp.yaml --steps=1000
python deploy.py --config_path=config/act_pnp.yaml --policy.path=./outputs/new/checkpoints/last/pretrained_model
```

## 数据与模型流

```text
Piper leader 编码器
        │ 7 维专家动作（6 关节弧度 + 夹爪米）
        ▼
Piper follower ── 三路相机 + 从臂状态 ──► LeRobotDataset
        │                                      │
        │                                      ▼
        │                              Dataset / DataLoader
        │                                      │ batch
        │                                      ▼
        └──────────── 策略动作 ◄── ACT / pi05 / SmolVLA
                                  │
                                  └── checkpoint
```

默认 `record_action_from_follower=True` 时，数据集中的 `action` 使用从臂执行后的编码器回读，而不是主臂原始指令。关节单位为弧度，夹爪单位为米；换算入口在 [`src/lerobot/motors/piper/piper.py`](src/lerobot/motors/piper/piper.py)。

## 验证与排错

### 无真机静态检查

```bash
python -m compileall piper_real src/lerobot examples
python piper_real/train.py --config_path=piper_real/config/act_pnp.yaml --dry-run
python piper_real/deploy.py --config_path=piper_real/config/act_pnp.yaml --dry-run
```

### 常见问题

| 现象 | 优先检查 |
| --- | --- |
| `can_master` / `can_follower` 不存在 | 重新运行 `find_all_can_port.sh` 和 `can_activate.sh`，确认主从未接反 |
| 找不到 `/dev/video_*` | 检查 udev 规则、相机序列号和 USB 端口 |
| `FileExistsError` | 换 `train.output_dir`，或明确使用 `--resume=true` |
| 找不到数据集 | 修改示例中的 `jokeru/...` 为自己的 Hub 仓库，或确认本地 HF 缓存存在 |
| 策略字段未知 | 只把该策略支持的字段放进 `policy_overrides`；pi05 专属字段不要复制给 ACT/SmolVLA |
| 显存不足 | 先降低 `batch_size`，再考虑混合精度、梯度检查点或多卡 |
| 部署动作异常 | 立即急停；核对动作维度、单位、归一化统计、相机键和训练/部署配置是否一致 |

## 文档导航

| 文档 | 用途 |
| --- | --- |
| [`piper_real/README.md`](piper_real/README.md) | 面向操作者的脚本和配置速查 |
| [`docs/PROJECT_STRUCTURE_zh.md`](docs/PROJECT_STRUCTURE_zh.md) | 目录职责、修改边界和新增文件放置规则 |
| [`CODE_LEARNING_PATH_zh.md`](CODE_LEARNING_PATH_zh.md) | 零基础概念、阅读顺序和最小运行路径 |
| [`docs/study/piper_lerobot_零基础学习导读.md`](docs/study/piper_lerobot_零基础学习导读.md) | ACT、数据采集、部署和 pi05 的深入讲解 |
| [`ANNOTATION_REPORT_zh.md`](ANNOTATION_REPORT_zh.md) | 已处理文件、未处理范围和待确认项 |

## 已知边界

- 仓库没有随附自动化测试目录；当前能在无硬件环境中完成的是语法检查、导入检查和 `--dry-run` 命令检查。
- `src/lerobot/` 大部分继承自上游 LeRobot，本项目重点维护 Piper 相关目录和 `piper_real/`；升级上游版本时应单独做兼容性回归。
- 6 个策略目录的上游 README 原本只保存了指向 `docs/source` 的路径，但该目录未包含在本仓库；中文 README 已给出本仓库范围内的替代说明。
- CAN、相机、关节范围、安全位形和实际控制延迟需要在真机上逐项验证，不应仅凭静态检查认定安全。
- 示例配置中的 Hub 用户名、数据集名和权重路径不是通用默认值，使用前必须替换。

## 许可证

使用 [Apache-2.0 许可证](LICENSE)。再分发时请一并保留 [`NOTICE`](NOTICE) 和各文件原有的版权声明。
