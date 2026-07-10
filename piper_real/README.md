# Piper 真机流水线操作手册

本目录是项目级工作区：通常只需要复制一份 [`config/`](config/) 中的 YAML，然后按顺序运行脚本，不必修改 `src/lerobot/` 的训练或硬件框架代码。

> 真机运行前请阅读根目录 [`README.md`](../README.md) 的安全提示、CAN 激活和相机 udev 配置。

## 脚本顺序

| 顺序 | 脚本 | 底层入口 | 是否需要真机 |
| --- | --- | --- | --- |
| 0 | `preflight.py` | 本地检查 | 是 |
| 1 | `collect_data.py` | `lerobot-record` | 主臂 + 从臂 + 相机 |
| 2 | `visualize_data.py` | `lerobot-dataset-viz` | 否 |
| 3 | `train.py` | `lerobot-train` | 否，通常需要 GPU |
| 4 | `deploy.py` | `lerobot-record --policy.path=...` | 从臂 + 相机 |
| 可选 | `push_dataset.py` | `LeRobotDataset.push_to_hub` | 否 |

## 最小命令

```bash
cd /path/to/piper_lerobot/piper_real

# 先确认参数翻译结果，不连接硬件
python collect_data.py --config_path=config/act_pnp.yaml --dry-run
python train.py --config_path=config/act_pnp.yaml --dry-run
python deploy.py --config_path=config/act_pnp.yaml --dry-run

# 真正运行
python collect_data.py --config_path=config/act_pnp.yaml
python visualize_data.py --config_path=config/act_pnp.yaml --episode-index=0
CUDA_VISIBLE_DEVICES=0 python train.py --config_path=config/act_pnp.yaml
CUDA_VISIBLE_DEVICES=0 python deploy.py --config_path=config/act_pnp.yaml
```

## 新建任务

1. 复制最接近的 YAML，例如 `cp config/act_pnp.yaml config/act_orange.yaml`。
2. 修改顶层 `task`，使语言指令与真实任务一致。
3. 修改 `collect.repo_id`、`train.dataset_repo_id` 和 `deploy.eval_repo_id`，避免混入其他实验。
4. 给 `train.output_dir` 使用新的目录。
5. 训练结束后，把 `deploy.policy_path` 指向实际检查点的 `pretrained_model`。
6. 先用 `--dry-run` 核对底层命令，再连接真机。

## 参数覆盖规则

- YAML 是可复现实验的主记录。
- 命令行中未被封装识别的 `--k=v` 会追加给原生 LeRobot。
- `deploy.py` 对 `--policy.path` 做了特殊处理：命令行值优先于 YAML。
- 临时覆盖适合排错；确定有效后应回写到新的 YAML，避免实验无法复现。

## 输出位置

- 训练检查点默认写到 YAML 的 `train.output_dir`。
- 相对路径会在脚本执行前以本目录为工作目录解析。
- 数据集默认使用 Hugging Face 缓存；具体位置由 LeRobot/Hugging Face 环境变量决定。
- `outputs/` 已在 `.gitignore` 中忽略，不应提交权重、视频和训练日志。

## 文件职责

- `_common.py`：只负责配置加载、路径自举、参数拼装和调用底层入口。
- `preflight.py`：只检查，不自动执行需要 `sudo` 的修复操作。
- `config/*.yaml`：任务和实验参数的唯一推荐编辑点。
- `can_*.sh`：Linux SocketCAN 接口激活。
- `udev/`：稳定相机设备名，避免 `/dev/video0` 随插拔变化。

深入理解数据、策略和硬件层时，回到 [`CODE_LEARNING_PATH_zh.md`](../CODE_LEARNING_PATH_zh.md)。
