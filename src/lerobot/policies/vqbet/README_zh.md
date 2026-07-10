# VQ-BeT 策略中文导读

## 模块简介

VQ-BeT（Vector-Quantized Behavior Transformer）先把连续动作压缩成离散代码，再用 Transformer 预测动作代码与残差，适合学习具有多种合理行为模式的示教数据。

## 适合谁

- 已理解行为克隆和 Transformer，想研究动作离散化/聚类的人；
- 希望对比 ACT 连续动作回归与 VQ-BeT 离散动作建模的人。

## 安装、数据、训练与推理

项目包含该策略代码。训练仍使用 LeRobotDataset，并要求训练与部署特征一致。`piper_real/` 没有 VQ-BeT 模板；接入时应创建独立 YAML、使用原生 `--policy.type=vqbet` 参数并验证配置字段，不能直接复制 ACT 的专属超参数。真机部署需确认推理频率和动作反归一化。

## 文件结构

- `configuration_vqbet.py`：动作分块、离散代码和 Transformer 参数；
- `processor_vqbet.py`：策略输入输出处理；
- `modeling_vqbet.py`：训练与推理主体；
- `vqbet_utils.py`：动作量化和模型组件。

## 常见问题与学习建议

- 代码本（codebook）大小和聚类质量会影响动作表达；
- 数据较少时，离散代码可能学不到稳定模式；
- 先画出“连续动作 → 代码 → Transformer → 残差修正 → 连续动作”的流程再读源码。

通用安装、数据准备和安全说明见 [根 README](../../../../README.md)。
