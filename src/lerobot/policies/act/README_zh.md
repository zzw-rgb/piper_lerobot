# ACT 策略中文导读

## 模块简介

ACT（Action Chunking with Transformers）是一种模仿学习策略：根据相机图像和机器人状态，一次预测未来一段动作。它不需要预训练 VLA 基座，适合用来跑通 Piper 的第一条采集—训练—部署链路。

## 适合谁

- 第一次学习 LeRobot policy、batch、loss 和 action chunk 的读者；
- 想用自己的 Piper 示教数据从零训练策略的使用者；
- 想研究 CVAE、Transformer 和动作分块的人。

## 安装、数据、训练与推理

ACT 使用项目核心依赖，安装 `pip install -e .` 即可。训练数据应是 LeRobotDataset，且采集与部署必须保持相同的图像键、7 维状态/动作和单位。

```bash
# 在仓库根目录预览/训练
python piper_real/train.py --config_path=piper_real/config/act_pnp.yaml --dry-run
python piper_real/train.py --config_path=piper_real/config/act_pnp.yaml

# 真机部署前先预览
python piper_real/deploy.py --config_path=piper_real/config/act_pnp.yaml --dry-run
```

## 文件结构

- `configuration_act.py`：输入/输出特征、动作块、CVAE 和 Transformer 超参数；
- `processor_act.py`：训练归一化与推理反归一化；
- `modeling_act.py`：`ACTPolicy`、底层网络、训练 loss 和推理动作队列。

## 常见问题

- `n_action_steps` 应小于或等于 `chunk_size`；
- 训练和部署使用不同数据统计量会导致真实动作异常；
- 回合尾部的动作块包含 padding，loss 需要用 `action_is_pad` 屏蔽；
- 本项目默认动作是 6 个关节弧度加夹爪米，共 7 维。

## 学习建议

先读配置，再读 processor，最后顺着 `ACTPolicy.forward`（训练）和 `select_action`（推理）进入网络。完整阅读顺序见 [代码学习路径](../../../../CODE_LEARNING_PATH_zh.md)。
