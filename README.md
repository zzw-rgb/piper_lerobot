# piper_lerobot：Piper 真机 采集 / 训练 / 部署

基于定制版 LeRobot（含 `piper_follower` / `piper_leader` / `motors/piper` 硬件支持）的 AgileX Piper 真机项目。
真机全流程的**一键运行脚本都在 [`piper_real/`](piper_real) 一个文件夹里**：采集 → 可视化 → 训练 → 部署 → 上传，
每一步一个脚本、一个任务一份 YAML，命令统一为 `python 脚本.py --config_path=config/xxx.yaml`。

整个仓库即"拷到 Linux、装好依赖就能直接跑"的自包含单元。

```
piper_lerobot/
├── src/lerobot/...          # 定制版 LeRobot(piper 硬件支持 + 中文注释)——底层库，一般不用动
├── pyproject.toml           # 包与依赖定义
├── requirements.txt         # ← 唯一的环境需求(一条命令装齐)
├── README.md                # ← 本文件(唯一说明)
├── docs/study/              # 零基础学习导读(选读)
└── piper_real/              # ← 一键运行脚本都在这
    ├── collect_data.py      # 步骤1 采集     (lerobot-record + piper_leader 遥操作)
    ├── visualize_data.py    # 步骤2 回放核对  (lerobot-dataset-viz + rerun)
    ├── train.py             # 步骤3 训练     (lerobot-train；pi05 / ACT / SmolVLA)
    ├── deploy.py            # 步骤4 真机部署  (lerobot-record + --policy.path)
    ├── push_dataset.py      # [可选] 上传数据集到 Hub
    ├── preflight.py         # 真机前置自检(CAN / 相机 / piper_sdk)
    ├── can_activate.sh / can_up.sh / find_all_can_port.sh   # CAN 激活脚本
    ├── udev/99-piper-cameras.rules   # 相机 udev 别名规则模板
    └── config/{pi05,act,smolvla}_pnp.yaml                   # 三套任务配置
```

## 能不能直接跑真机？

**封装代码本身是对的**——它调用的与原生 `lerobot-record` / `lerobot-train` 完全等价，`piper_follower` /
`piper_leader` 会被自动注册，特征维度也对得上。但"开箱直接跑"还需要满足**真机前置条件**（任何封装都省不掉）：

1. 装好依赖（下面「1. 装依赖」一条命令）；
2. 激活 CAN：`can_master`（主臂）、`can_follower`（从臂），1Mbps，需 `sudo`；
3. 配好相机 udev 别名：`/dev/video_top`、`/dev/video_wrist`、`/dev/video_down`。

采集/部署脚本启动时会先跑 [`preflight.py`](piper_real/preflight.py) 自检这三项，缺什么会打印可执行的修复命令再退出，
不会让底层抛出晦涩的 `OSError` / `ModuleNotFoundError`。

## 一次性准备

### 1. 装依赖（每台机器一次）

```bash
conda create -n lerobot python=3.10 && conda activate lerobot
cd /path/to/piper_lerobot
pip install -r requirements.txt      # 装齐定制 LeRobot + pi05/SmolVLA 依赖 + piper_sdk + python-can
```

> `requirements.txt` 里 `-e .[pi,smolvla]` 会按 `pyproject.toml` 装齐 torch/opencv/draccus/rerun 等核心依赖，
> 不含 mujoco/gym 等仿真依赖。只跑 ACT 可把它简化为 `-e .`；不接真机可去掉 `piper_sdk`/`python-can`。

### 2. 真机接口准备（每次开机 / 换 USB 口后都要做，采集/部署才需要）

**a) 激活两路 CAN**（需 `sudo`；脚本就在 `piper_real/`）

```bash
cd /path/to/piper_lerobot/piper_real
bash find_all_can_port.sh                              # 打印每路 CAN 的 USB 端口地址
sudo bash can_activate.sh can_master   1000000 "<主臂USB地址>"   # 用上一步实测地址替换
sudo bash can_activate.sh can_follower 1000000 "<从臂USB地址>"
# 主=can_master、从=can_follower 千万别接反，否则遥操作会驱动错臂。
# 同一开机会话内接口已命名过，可直接：sudo bash can_up.sh
```

> 首次/重启/重插 USB 后必须跑 `can_activate.sh`（接口名会丢失）；`can_up.sh` 只在接口已叫
> `can_master`/`can_follower` 时能一键重激活。`can_activate.sh` 需要 `ethtool`、`can-utils`（会自检提示安装）。

**b) 配好相机 udev 别名**

按 [`piper_real/udev/99-piper-cameras.rules`](piper_real/udev/99-piper-cameras.rules) 顶部说明，用
`v4l2-ctl --list-devices` / `udevadm info` 查到三路相机的序列号或 USB 口，填进规则后：

```bash
sudo cp piper_real/udev/99-piper-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
ls -l /dev/video_top /dev/video_wrist /dev/video_down   # 三个软链都在即成功
```

## 快速开始（以 pi05 为例）

```bash
conda activate lerobot
cd /path/to/piper_lerobot/piper_real

# 1. 遥操作采集（真机；启动会先 preflight 自检 CAN/相机/piper_sdk）
python collect_data.py --config_path=config/pi05_pnp.yaml

# 2. 回放核对采集质量（rerun）
python visualize_data.py --config_path=config/pi05_pnp.yaml --episode-index=0

# 3. 训练（GPU 机，不需要真机/CAN）
CUDA_VISIBLE_DEVICES=0 python train.py --config_path=config/pi05_pnp.yaml
# 多卡：
CUDA_VISIBLE_DEVICES=3,4,5,6,7 accelerate launch --num_processes=5 \
    train.py --config_path=config/pi05_pnp.yaml

# 4. 部署到真机执行（策略驱动从臂）
CUDA_VISIBLE_DEVICES=0 python deploy.py --config_path=config/pi05_pnp.yaml

# [可选] 单独上传数据集
python push_dataset.py --config_path=config/pi05_pnp.yaml
```

换 ACT / SmolVLA 只需把 `--config_path` 换成 `config/act_pnp.yaml` / `config/smolvla_pnp.yaml`。

每个脚本运行时会**打印它拼出的等价 lerobot 命令**（便于核对/手动复现）；加 `--dry-run` 只打印不执行
（无需 torch/真机，可在开发机上预览）；未识别的 `--k=v` 会原样透传给底层 lerobot（不改 YAML 也能临时改参数）。

## 配置说明

一份 YAML 分四段：顶层 `task` / `fps`，以及 `collect` / `train` / `deploy`。

| 段 | 关键字段 | 说明 |
|----|----------|------|
| 顶层 | `task` | 语言指令（single_task），采集与部署共用 |
| 顶层 | `fps` | 录制帧率，与相机一致（默认 30） |
| `collect` | `repo_id` / `num_episodes` / `reset_time_s` / `push_to_hub` | 采集数据集名、回合数、复位秒数、是否上传 |
| `train` | `policy_type` / `pretrained_path` / `dataset_repo_id` / `output_dir` / `batch_size` / `steps` | 策略类型、基座权重、训练集、检查点目录、批大小、步数 |
| `train` | `policy_overrides` | 策略专属超参，透传为 `--policy.<k>`（如 ACT 的 `chunk_size`） |
| `deploy` | `policy_path` / `eval_repo_id` / `num_episodes` | 检查点目录、评估录制数据集名、评估回合数 |

换任务/物体：改 `task`（语言指令）与 `collect.repo_id`（数据集名）即可，例如把 apple 换成 orange。
检查点默认落在 `piper_real/outputs/` 下（相对该目录，结果自包含）。

## 注意事项（易踩的坑）

- **训练默认不推 Hub**：LeRobot 里 `policy.push_to_hub` 默认 True 且要求 `policy_repo_id`，本封装已改为默认不推送。
  要推送就在 `train:` 段写 `push_to_hub: true` 并给 `policy_repo_id`。
- **策略专属字段别乱加**：`dtype` / `compile_model` / `gradient_checkpointing` 只有 pi05 有；给 ACT/SmolVLA 加会被
  draccus 判为未知参数报错。SmolVLA 要 bf16 用 `accelerate launch --mixed_precision=bf16`。
- **重复训练同一 output_dir 会报 `FileExistsError`**：续训加 `--resume=true`，或换 `train.output_dir`，或先删旧目录。
- **deploy 想临时换检查点**：命令行 `--policy.path=...`（覆盖 YAML 里的 `deploy.policy_path`）；或改 YAML。
- **训练集要真实存在**：`dataset_repo_id` 指向的数据集必须已在本地 HF 缓存或 Hub 上；默认都指向采集集
  `record_p3_apple`，先采集或先下载再训练。

## 学习资料

[`docs/study/piper_lerobot_零基础学习导读.md`](docs/study/piper_lerobot_零基础学习导读.md)：零基础读懂这套代码的导读（选读）。
