# GR00T 策略中文导读

## 模块简介

本目录是 LeRobot 的 NVIDIA GR00T N1 相关策略实现，包含视觉语言主干、动作头、处理器和配置。它属于较重的 VLA 路线，不是当前 Piper 一键配置的默认策略。

## 适合谁

- 已经跑通 ACT 或轻量 VLA，希望研究大规模视觉语言动作模型的人；
- 需要理解视觉语言主干与 flow-matching 动作头如何连接的读者。

## 安装、数据、训练与推理

可选依赖定义在 `pyproject.toml` 的 `groot` extra 中：

```bash
pip install -e ".[groot]"
```

其中包含 `flash-attn` 等对平台、CUDA 和编译环境敏感的依赖。数据需按该处理器要求提供图像、状态、动作和语言字段。仓库没有 Piper 专用 GR00T YAML；训练、权重转换和真机推理均需要结合本地 GPU/权重实际验证，不要直接套用 pi05 参数。

## 文件结构

- `configuration_groot.py`：策略与特征配置；
- `processor_groot.py`：多模态输入处理；
- `modeling_groot.py`、`groot_n1.py`：策略包装和模型主体；
- `action_head/`：动作编码与 flow-matching 动作头；
- `eagle2_hg_model/`：视觉语言模型实现。

## 常见问题与学习建议

- 先确认 CUDA、PyTorch、flash-attn 版本兼容，再排查模型代码；
- 不同 VLA 的 tokenizer、状态离散化和动作归一化不能互换；
- 建议先读 ACT 和 pi05，再读 `configuration_groot.py → processor_groot.py → modeling_groot.py`。

项目级安装、数据和目录说明见 [根 README](../../../../README.md)。
