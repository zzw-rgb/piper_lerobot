# Diffusion Policy 中文导读

## 模块简介

Diffusion Policy（扩散策略）把动作序列视为需要逐步去噪的信号，并以当前观测为条件生成动作块。它适合研究多峰动作分布和序列生成，但不是 `piper_real/config/` 当前三套默认配置之一。

## 适合谁

- 已理解行为克隆与动作分块，想继续学习扩散模型控制的人；
- 希望对比 ACT 直接回归与迭代去噪动作生成的人。

## 安装、数据、训练与推理

`diffusers` 已在项目核心依赖中。数据仍使用 LeRobotDataset；输入/输出特征必须与 Piper 数据一致。原生训练入口采用 `--policy.type=diffusion`。若接入 `piper_real/`，建议复制 ACT YAML、新建独立配置，并先用 `--dry-run` 检查参数；真机兼容性需要结合实际训练和部署确认。

## 文件结构

- `configuration_diffusion.py`：观测窗口、动作窗口、网络和噪声调度参数；
- `processor_diffusion.py`：特征处理与归一化；
- `modeling_diffusion.py`：训练噪声预测 loss 和推理去噪循环。

## 常见问题与学习建议

- 去噪步数越多通常推理越慢，真机控制频率必须实际测量；
- 动作窗口、执行步数和数据帧率需要一起设计；
- 先读配置中的时间索引，再跟踪训练时如何加噪、推理时如何去噪。

项目安装、数据准备和部署安全说明见 [根 README](../../../../README.md)。
