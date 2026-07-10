# SmolVLA 中文导读

## 模块简介

SmolVLA 是较轻量的 Vision-Language-Action（视觉-语言-动作）策略，接收图像、机器人状态和语言任务，输出动作块。本仓库提供 [`piper_real/config/smolvla_pnp.yaml`](../../../../piper_real/config/smolvla_pnp.yaml) 作为 Piper 抓放模板。

## 适合谁

- 已理解 ACT，想学习 VLA 如何加入语言指令的人；
- 希望在 pi05 之外尝试较轻量预训练模型微调的人。

## 安装、数据、训练与推理

```bash
pip install -e ".[smolvla]"
python piper_real/train.py --config_path=piper_real/config/smolvla_pnp.yaml --dry-run
python piper_real/train.py --config_path=piper_real/config/smolvla_pnp.yaml
python piper_real/deploy.py --config_path=piper_real/config/smolvla_pnp.yaml --dry-run
```

数据集需要图像、状态、动作和一致的 `task` 文本。`pretrained_path` 首次使用时会下载基座权重。

## 文件结构

- `configuration_smolvla.py`：输入输出、动作块和模型参数；
- `processor_smolvla.py`：图像、状态、动作和文本处理；
- `modeling_smolvla.py`：策略训练/推理接口；
- `smolvlm_with_expert.py`：视觉语言模型与动作专家的组合。

## 常见问题与学习建议

- `dtype`、`compile_model`、`gradient_checkpointing` 不是 SmolVLA 配置字段，不要从 pi05 YAML 直接复制；
- 需要 bf16 时使用 `accelerate launch --mixed_precision=bf16 ...`；
- 先对照 ACT 看语言输入、tokenizer 和动作专家新增了什么。

完整真机流程见 [根 README](../../../../README.md)。
