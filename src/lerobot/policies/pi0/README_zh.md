# π₀（pi0）中文导读

## 模块简介

本目录是 Hugging Face 对 Physical Intelligence [OpenPI](https://github.com/Physical-Intelligence/openpi) 中 π₀ 的移植。π₀ 是面向通用机器人控制的 Vision-Language-Action 模型，通过图像、语言和机器人状态生成动作。

## 与 π₀.₅ 的主要区别

| 特征 | π₀ | π₀.₅ |
| --- | --- | --- |
| 时间条件 | 时间与动作经 `action_time_mlp_*` 拼接 | 用 `time_mlp_*` 做 AdaRMS 条件化 |
| AdaRMS | 不使用 | 在动作专家中使用 |
| tokenizer 长度 | 48 tokens | 200 tokens |
| 离散状态输入 | 否，使用 `state_proj` | 是 |

## 安装、数据、训练与推理

```bash
pip install -e ".[pi]"
```

训练需要与预训练权重处理方式兼容的图像、状态、动作和语言字段。本仓库默认提供的是 pi05 Piper YAML，没有 pi0 专用模板；如需使用 pi0，应新建配置并结合实际权重、显存和真机输入验证。

## 文件结构

- `configuration_pi0.py`：特征、动作块和模型参数；
- `processor_pi0.py`：多模态预处理与动作后处理；
- `modeling_pi0.py`：策略加载、训练 loss 和 flow-matching 推理。

## 常见问题与学习建议

- pi0 与 pi05 的 tokenizer、状态表示和权重不能随意互换；
- VLA 调试应同时检查文本、图像键、状态维度和动作统计；
- 先用 ACT 跑通数据闭环，再读 pi0 的 flow matching。

论文：[π₀: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)。许可证沿用原英文 README 所述 Apache 2.0。
