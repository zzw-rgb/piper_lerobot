# Piper × LeRobot 注释与文档整理报告

整理日期：2026-07-10

## 1. 结果概览

本轮以“文件结构、文档布局和 README 规范化”为主，没有移动 Python 包、重构函数或修改运行参数。

- 盘点 289 个仓库文件；
- 将仓库说明整理为“项目总览 → 真机操作 → 目录规范 → 学习路径 → 深入导读”五层；
- 为当前 11 个 `README.md` 全部提供对应 `README_zh.md`；
- 修复学习导读中的旧绝对路径和 3 处失效本地文档链接；
- 为 Piper 核心硬件/封装代码补充模块、类和关键函数中文 docstring；
- 生成 [`CODE_LEARNING_PATH_zh.md`](CODE_LEARNING_PATH_zh.md) 和 [`docs/PROJECT_STRUCTURE_zh.md`](docs/PROJECT_STRUCTURE_zh.md)；
- 未改变代码逻辑、变量名、配置键、模型结构、依赖版本或命令行行为。

## 2. 本轮添加/补充中文注释的代码文件

| 文件 | 补充内容 |
| --- | --- |
| `piper_real/collect_data.py` | `build_argv` 的输入输出和底层入口关系 |
| `piper_real/visualize_data.py` | 默认回合与参数构造说明 |
| `piper_real/train.py` | 说明该层只翻译参数、不实现训练算法 |
| `piper_real/deploy.py` | 说明检查点、动作执行和评估录制职责 |
| `src/lerobot/motors/piper/piper.py` | 模块边界、总线配置、硬件控制器、原始单位和安全断开说明 |
| `src/lerobot/robots/piper_follower/config_piper_follower.py` | 相机键、从臂和 EMA 配置关系 |
| `src/lerobot/robots/piper_follower/piper_follower.py` | 从臂 observation/action、EMA 与从臂回读说明 |
| `src/lerobot/teleoperators/piper_leader/config_piper_leader.py` | 主臂配置与 `can_master` 约定 |
| `src/lerobot/teleoperators/piper_leader/piper_leader.py` | 主臂作为专家动作来源的职责 |

盘点时还确认下列主流程已经有较完整中文注释，因此没有重复堆叠注释：

- `piper_real/_common.py`、`preflight.py`、`push_dataset.py`；
- `src/lerobot/scripts/lerobot_record.py`、`lerobot_train.py`、`lerobot_eval.py`、`lerobot_teleoperate.py`；
- `src/lerobot/policies/act/` 的 configuration/modeling/processor；
- `src/lerobot/policies/pi05/` 的关键配置与模型接口；
- `src/lerobot/policies/rtc/modeling_rtc.py`；
- `examples/rtc/eval_with_real_robot.py`。

## 3. README 整理

### 项目与操作层

- [`README.md`](README.md)：重排为项目定位、安全提示、结构、安装、硬件准备、快速开始、配置、数据流、排错和边界；
- [`README_zh.md`](README_zh.md)：中文入口索引，完整内容唯一维护在默认 README；
- [`piper_real/README.md`](piper_real/README.md)：增加就近操作手册；
- [`piper_real/README_zh.md`](piper_real/README_zh.md)：中文入口索引。

### 策略层中文 README

- `src/lerobot/policies/act/README_zh.md`
- `src/lerobot/policies/diffusion/README_zh.md`
- `src/lerobot/policies/groot/README_zh.md`
- `src/lerobot/policies/pi0/README_zh.md`
- `src/lerobot/policies/pi05/README_zh.md`
- `src/lerobot/policies/rtc/README_zh.md`
- `src/lerobot/policies/smolvla/README_zh.md`
- `src/lerobot/policies/tdmpc/README_zh.md`
- `src/lerobot/policies/vqbet/README_zh.md`

其中 ACT、Diffusion、GR00T、SmolVLA、TD-MPC 和 VQ-BeT 原英文 README 只有一行 `docs/source/...` 路径，但对应文档未包含在本仓库。本轮保留原路径作为来源说明，并将这些 README 改成不会误导读者的本地入口页。

## 4. 新增和修订的说明文档

- [`docs/PROJECT_STRUCTURE_zh.md`](docs/PROJECT_STRUCTURE_zh.md)：三层职责、修改边界、新文件放置和命名规范；
- [`CODE_LEARNING_PATH_zh.md`](CODE_LEARNING_PATH_zh.md)：具身智能概念、数据流、模型、训练、推理、阅读顺序和最小运行路径；
- [`docs/study/piper_lerobot_零基础学习导读.md`](docs/study/piper_lerobot_零基础学习导读.md)：保留原深入内容，修正旧路径与失效文档引用；
- 本文件：记录已处理范围、风险点和未处理原因。

## 5. 核心模块判断

| 模块 | 核心文件 | 在主流程中的位置 |
| --- | --- | --- |
| 配置/入口 | `piper_real/config/*.yaml`、`piper_real/*.py` | 把一次实验的采集、训练、部署参数统一起来 |
| 硬件总线 | `motors/piper/piper.py` | Piper SDK、CAN、使能和单位换算 |
| 机器人环境接口 | `robots/piper_follower/` | 采集观测、执行动作、连接相机 |
| 遥操作 | `teleoperators/piper_leader/` | 读取操作者示教动作 |
| 数据 | `scripts/lerobot_record.py`、`datasets/lerobot_dataset.py` | 组织 episode，保存/读取 parquet 与视频 |
| 模型 | `policies/act/`、`pi05/`、`smolvla/` | 从观测预测动作/动作块 |
| 训练 | `scripts/lerobot_train.py` | DataLoader、loss、反向传播、优化器与 checkpoint |
| 推理/评估 | `piper_real/deploy.py`、`lerobot_record.py` | 加载权重、执行动作并记录评估回合 |
| 高级实时推理 | `policies/rtc/`、`examples/rtc/` | 后台生成动作块并管理执行队列 |

## 6. 静态检查发现、但本轮未修改的代码风险

以下内容涉及运行逻辑或真机行为。根据“只补注释和文档、不擅自修复 bug”的约束，本轮只记录，不直接改动：

1. **总线状态属性不完整**：`PIPERFollower.is_connected/is_calibrated` 和 `PIPERLeader.is_connected` 会访问 `PiperMotorsBus.is_connected/is_calibrated`，但该总线类当前没有定义这两个属性。如果框架或新代码查询这些 property，可能触发 `AttributeError`。
2. **使能超时并非完全有界**：`PiperMotorsBus.connect(enable=True)` 外层记录 5 秒超时，但内部 `while not self.piper.EnablePiper()` 没有使用该超时，SDK 持续返回失败时可能一直等待。
3. **未定义的方法调用**：`safe_disconnect_master()` 调用 `write_master()`，当前类中没有该方法。现有主臂 `disconnect()` 使用的是 `safe_disconnect()`，所以该预留函数不在默认路径上，但直接调用会失败。
4. **相机通道属性需确认**：`PIPERFollower.camera_features` 使用 `cam.channels`，现有 Camera/OpenCVCamera 实现未找到该公开属性。默认数据特征主要走 `_cameras_ft`，但调用该 property 时存在风险。
5. **缺少自动化测试**：仓库没有 `tests/`，因此参数优先级、单位换算、EMA、状态属性和断开流程没有可重复回归测试。

建议后续单独开一次“Piper 适配可靠性修复”，先为上述行为添加不连接真机的 mock 测试，再修改实现；涉及使能、回零和失能的部分仍需现场验证。

## 7. 未逐文件处理的范围与原因

- `src/lerobot/` 中非 Piper 的上游策略、机器人和工具：体量大且与默认真机闭环无直接关系，保留上游结构以便升级；
- `transport/services_pb2*.py`：protobuf 自动生成文件，不应手工加注释；
- `policies/groot/eagle2_hg_model/`、`pi05/DOCUMENTATION.md` 等大型上游实现/文档：只在模块 README 中提供导航，避免复制或机械翻译；
- `datasets/`、`processor/` 的通用辅助函数：已有英文 docstring，学习路径只指向主数据流；
- shell 与 udev 文件：本轮未改运行内容，根 README 和 `piper_real/README.md` 已说明其用途；
- 可疑代码风险：没有擅自修复，原因见上一节。

## 8. 验证记录

已在无真机的 Windows 工作区执行：

- Python 3.12.7：`python -m compileall -q piper_real src/lerobot examples utils`，通过；
- ACT、pi05、SmolVLA 三份 YAML：分别对 `collect_data.py`、`visualize_data.py`、`train.py`、`deploy.py`、`push_dataset.py` 执行 `--dry-run`，共 15 项通过；
- README 配对检查：11 个 `README.md` 均存在同目录 `README_zh.md`；
- 全部 Markdown 的本地相对链接检查通过，未再发现旧的 `record.md` / `train_cmd.md` 引用；
- Ruff 未安装，因此没有把其作为本轮验证条件。

这些检查只证明 Python 语法和参数构造可执行，不证明模型能完成训练，也不证明 CAN、相机或机械臂动作安全。

## 9. 仍需人工/真机确认

- `can_master`、`can_follower` 的真实 USB 映射和主从臂接线；
- 三路相机序列号、方向、分辨率和实际帧率；
- 安全位形、关节限位、使能/失能和急停流程；
- 示例 `jokeru/...` 数据集/评估集名称是否要替换为你的 Hub 账号；
- pi05、SmolVLA 的显存、混合精度和训练步数是否适合当前 GPU；
- `record_action_from_follower=True` 是否符合你的数据时间语义；
- 上一节列出的 4 个 Piper 适配代码风险。

## 10. 给初学者的下一步

先执行 [`CODE_LEARNING_PATH_zh.md`](CODE_LEARNING_PATH_zh.md) 的最小运行路径，用 ACT 完成 `--dry-run → 少量数据可视化 → 小步训练 → checkpoint 检查`。在不接真机时弄清 7 维动作、单位、归一化和动作块，再进入真实采集/部署；最后再比较 pi05、SmolVLA 和 RTC。
