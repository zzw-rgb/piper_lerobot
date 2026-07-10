# π₀.₅（pi05）中文导读

## 模块简介

本目录是 Hugging Face 对 Physical Intelligence [OpenPI](https://github.com/Physical-Intelligence/openpi) 中 π₀.₅ 的移植。π₀.₅ 是强调开放世界泛化的 Vision-Language-Action 模型，也是本仓库三条 Piper 默认训练路线之一。

## 与 π₀ 的主要区别

| 特征 | π₀ | π₀.₅ |
| --- | --- | --- |
| 时间条件 | 时间与动作经 `action_time_mlp_*` 拼接 | 用 `time_mlp_*` 做 AdaRMS 条件化 |
| AdaRMS | 不使用 | 在动作专家中使用 |
| tokenizer 长度 | 48 tokens | 200 tokens |
| 离散状态输入 | 否 | 是 |

## 安装、数据、训练与推理

```bash
pip install -e ".[pi]"
python piper_real/train.py --config_path=piper_real/config/pi05_pnp.yaml --dry-run
python piper_real/train.py --config_path=piper_real/config/pi05_pnp.yaml
python piper_real/deploy.py --config_path=piper_real/config/pi05_pnp.yaml --dry-run
```

数据集必须包含图像、状态、动作和任务文本。`pretrained_path: lerobot/pi05_base` 首次使用时会下载基座权重；显存需求明显高于 ACT。

## 文件结构

- `configuration_pi05.py`：特征、动作块、精度和模型设置；
- `processor_pi05.py`：图像、语言、状态离散化和动作后处理；
- `modeling_pi05.py`：OpenPI 权重加载、训练 loss 和 flow-matching 采样；
- `DOCUMENTATION.md`：上游移植的详细英文实现文档。

## 常见问题与学习建议

- 不要把 ACT/SmolVLA 的 processor 或归一化设置直接套给 pi05；
- 先用 `--dry-run` 检查策略专属参数，再做小步训练；
- 部署时必须使用与微调数据相同的相机键、语言任务和动作表示。

论文：[π₀.₅: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)。许可证沿用原英文 README 所述 Apache 2.0。
