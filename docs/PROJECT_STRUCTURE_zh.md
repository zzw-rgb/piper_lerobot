# 项目结构与文件放置规范

本文解决两个问题：第一次进入仓库时应该从哪里开始，以及新增任务、脚本或文档时应该放到哪里。原则是保持现有 Python 包结构不变，通过清晰的职责边界降低阅读和维护成本。

## 1. 三层结构

### 第 1 层：项目操作层

位置：`piper_real/`

这一层面向“我要采数据、训练或部署”的使用者，负责把一份任务 YAML 翻译成原生 LeRobot 命令。它不重新实现数据集、训练循环或策略模型。

可以经常修改：

- `config/*.yaml`：新任务、新数据集和实验超参数；
- 少量封装脚本的参数映射；
- 相机 udev 规则模板；
- CAN 激活脚本中与现场设备相关的参数。

不应放在这里：

- 新的神经网络实现；
- LeRobot 通用数据集逻辑；
- 大型权重、数据集、视频和运行日志。

### 第 2 层：Piper 硬件适配层

位置：

- `src/lerobot/motors/piper/`
- `src/lerobot/robots/piper_follower/`
- `src/lerobot/teleoperators/piper_leader/`

这一层把 Piper 接入 LeRobot 的统一抽象：

```text
piper_sdk / SocketCAN
        │
        ▼
PiperMotorsBus          单位换算、读写与使能
        │
        ├── PIPERLeader   读取主臂，产生专家动作
        └── PIPERFollower 读取从臂/相机，执行动作
```

只有下列需求才应修改这一层：

- 改 CAN 接口、硬件读写或使能/失能流程；
- 改关节/夹爪单位、动作维度或电机顺序；
- 改相机默认配置；
- 改遥操作平滑、从臂回读或硬件安全流程。

任何动作维度、单位或顺序的变化都必须同步验证旧数据集、训练预处理、检查点和部署配置。

### 第 3 层：LeRobot 框架层

位置：`src/lerobot/` 中除 Piper 定制目录外的代码。

主要包括：

- `scripts/`：原生命令行入口；
- `datasets/`：数据格式、视频、采样与统计量；
- `processor/`：重命名、归一化、设备搬运等流水线；
- `policies/`：ACT、pi05、SmolVLA 等策略；
- `cameras/`、`robots/`、`teleoperators/`：通用硬件抽象；
- `configs/`、`optim/`、`utils/`：配置、优化器和公共工具。

这一层大部分来自上游 LeRobot。修改前应先判断：需求能否通过 YAML、命令行覆盖或项目层封装完成。直接改上游代码会增加以后升级和合并的成本。

## 2. 顶层目录职责

| 路径 | 所有权/来源 | 主要读者 | 修改频率 |
| --- | --- | --- | --- |
| `piper_real/` | 本项目封装 | 真机操作者、实验人员 | 高 |
| `src/lerobot/.../piper*` | 本项目定制 | 硬件与框架开发者 | 中 |
| `src/lerobot/` 其他目录 | 上游为主 | 算法与框架开发者 | 低 |
| `examples/` | 上游示例 | 需要高级推理/RTC 的开发者 | 低 |
| `docs/` | 本项目学习资料 | 初学者与维护者 | 中 |
| `utils/` | 独立辅助工具 | 明确知道用途的操作者 | 低 |

## 3. 新文件放在哪里

| 新需求 | 推荐位置 | 命名示例 |
| --- | --- | --- |
| 新抓放任务配置 | `piper_real/config/` | `act_orange_pnp.yaml` |
| 新的项目级运行步骤 | `piper_real/` | `export_metrics.py` |
| 新硬件自检项 | `piper_real/preflight.py` | 在现有检查流程中补充 |
| Piper 底层读写变化 | `src/lerobot/motors/piper/` | 保持硬件细节集中 |
| 从臂观测/动作变化 | `src/lerobot/robots/piper_follower/` | 同步更新 config 与实现 |
| 主臂遥操作变化 | `src/lerobot/teleoperators/piper_leader/` | 同步更新 config 与实现 |
| 深入教程 | `docs/study/` | `piper_dataset_debug_zh.md` |
| 结构/维护规范 | `docs/` | `PROJECT_STRUCTURE_zh.md` |
| 训练产物 | YAML 指定的 `outputs/` | 不提交 Git |

不要把一次性实验命令散落成多个顶层 `*_cmd.md`。可复现参数应进入独立 YAML，操作说明应进入 `piper_real/README.md`，长期学习材料应进入 `docs/`。

## 4. 配置文件布局

每份任务 YAML 应保持相同顺序：

```yaml
task: "..."
fps: 30

collect:
  # 数据集、回合与上传设置

train:
  # 策略、数据、输出与训练超参数
  policy_overrides:
    # 仅当前策略支持的字段

deploy:
  # 检查点、评估数据集与回合设置
```

建议“一项策略 × 一个任务 × 一份 YAML”。不要在同一文件里用大量注释保留多组互斥参数；需要对比实验时复制文件并使用能表达差异的名字。

## 5. README 和学习文档层次

```text
README.md
├── piper_real/README.md                 操作速查
├── docs/PROJECT_STRUCTURE_zh.md         维护与文件放置规范
├── CODE_LEARNING_PATH_zh.md             推荐阅读顺序
├── docs/study/piper_lerobot_零基础学习导读.md  深入原理
└── ANNOTATION_REPORT_zh.md               本轮处理范围与待确认项
```

策略目录中的 `README_zh.md` 只解释该策略模块，不重复根目录的完整真机安装说明。

## 6. 命名与注释建议

- Python 文件、配置键继续使用英文和 `snake_case`，中文负责解释概念与原因；
- 新手第一次会遇到的 observation、action、policy、episode、checkpoint 等术语，使用“英文 + 中文解释”；
- 模块/类 docstring 解释职责和输入输出，行内注释解释关键原因；
- 不给普通赋值、循环和显而易见的语句逐行加注释；
- 命令、配置键、数据特征名和路径必须原样保留，避免翻译后无法搜索源码；
- 对真机安全、单位、维度和未验证行为明确标注“需要真机确认”。

## 7. 不建议本轮移动源码的原因

`pyproject.toml` 使用 `src` layout，LeRobot 的命令行入口、相对导入、注册机制和本地 editable 安装都依赖现有包路径。把 `src/lerobot` 改名或把 Piper 代码搬出包，会同时影响：

- `pip install -e .` 的包发现；
- `lerobot-record` / `lerobot-train` 等入口；
- RobotConfig、TeleoperatorConfig 和 PolicyConfig 的子类注册；
- 上游 LeRobot 的后续差异比较。

因此本轮保留物理目录，通过入口集中、文档导航和职责矩阵改善结构。若未来要把 Piper 扩展独立成插件或单独 Python 包，应作为一次有测试覆盖的重构处理。
