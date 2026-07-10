"""
piper 真机流水线的公共工具模块（供 collect_data / train / deploy / visualize / push 复用）。

【它负责三件事】
1. 环境自举：把中文终端切成 UTF-8；把同级 `piper_lerobot/src` 加入模块搜索路径，
   使 `import lerobot` 解析到本仓库定制过的那份 LeRobot（含 piper_follower / piper_leader）。
2. 读取统一任务配置 YAML（一个文件同时描述 采集 / 训练 / 部署 三步的参数）。
3. 把统一配置翻译成原生 lerobot 命令行参数并执行；执行前会打印“等价的 lerobot 命令”，
   便于核对与手动复现；加 `--dry-run` 时只打印不执行。

【为什么要指向 piper_lerobot/src】
   piper 的机械臂/遥操作/电机代码（piper_follower、piper_leader、motors/piper）是写在
   `piper_lerobot/src/lerobot` 里的定制实现，不是 pip 上游版本。本文件夹作为它的“瘦封装”，
   通过把该 src 目录插到 sys.path 最前面来使用这份定制 LeRobot；无需额外 pip 安装。
   也可用环境变量 PIPER_LEROBOT_SRC 指定 src 目录位置。
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml  # PyYAML：LeRobot 已依赖，无需额外安装

# 本文件所在目录即 piper_real 根目录
ROOT = Path(__file__).resolve().parent


def _enable_utf8() -> None:
    """Windows 中文终端默认 GBK，lerobot 日志里含数学符号时会编码报错，统一切 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _locate_lerobot_src() -> Path | None:
    """定位定制版 LeRobot 的 src 目录（内含 lerobot 包）。

    兼容两种布局：piper_real 在 piper_lerobot 内部（../src），或与 piper_lerobot 同级（../piper_lerobot/src）。
    也可用环境变量 PIPER_LEROBOT_SRC 直接指定 src 目录。
    """
    env = os.environ.get("PIPER_LEROBOT_SRC")
    if env and (Path(env) / "lerobot").is_dir():
        return Path(env)
    candidates = [
        ROOT.parent / "src",                    # piper_real 位于 piper_lerobot 内部
        ROOT.parent / "piper_lerobot" / "src",  # piper_real 与 piper_lerobot 同级
    ]
    for candidate in candidates:
        if (candidate / "lerobot").is_dir():
            return candidate
    return None


def bootstrap() -> None:
    """环境自举：UTF-8 + 把定制 LeRobot 的 src 插入 sys.path。须在 import lerobot 之前调用。"""
    _enable_utf8()
    src = _locate_lerobot_src()
    if src is None:
        print(
            "警告：未找到定制版 LeRobot 的 src 目录（piper_lerobot/src）。\n"
            "      若已通过 pip 安装 lerobot 可忽略；否则请设置环境变量 PIPER_LEROBOT_SRC 指向 src 目录。"
        )
    elif str(src) not in sys.path:
        sys.path.insert(0, str(src))


def enter_workdir() -> None:
    """切换到 piper_real 根目录，使 ./outputs、config/ 等相对路径稳定、结果自包含。"""
    os.chdir(ROOT)


def load_config(description: str) -> tuple[dict, list[str], bool, bool]:
    """解析本封装脚本自己的命令行：--config_path 指向统一任务 YAML。

    返回 (配置字典, 透传的额外覆盖参数, 是否 dry-run, 是否跳过 preflight)。
    任何未被识别的 `--k=v` 会原样收集到“额外覆盖参数”里，最终追加到 lerobot 命令末尾，
    作为不改 YAML 也能临时改参数的“逃生舱”。
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config_path",
        required=True,
        help="统一任务配置 YAML，如 config/pi05_pnp.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印等价的 lerobot 命令，不真正执行",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="跳过真机前置自检(CAN/相机/piper_sdk)，仅在自行确保环境就绪时使用",
    )
    args, extra = parser.parse_known_args()

    # 先按当前工作目录解析；找不到再回退到 piper_real 根目录（config/ 就在这里）
    cfg_path = Path(args.config_path)
    if not cfg_path.is_file():
        alt = ROOT / args.config_path
        if alt.is_file():
            cfg_path = alt
    if not cfg_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{args.config_path}")

    with cfg_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file) or {}
    return cfg, extra, args.dry_run, args.skip_preflight


def add(argv: list[str], flag: str, value, *, is_bool: bool = False) -> None:
    """把一个 lerobot 参数追加到 argv；value 为 None 时跳过（表示“用 lerobot 默认值”）。"""
    if value is None:
        return
    if is_bool:
        value = "true" if value else "false"
    argv.append(f"{flag}={value}")


def run(prog: str, argv: list[str], dry_run: bool, entry_loader) -> None:
    """打印等价的 lerobot 命令，然后（非 dry-run 时）设置 sys.argv 并调用其入口函数。

    entry_loader 是一个零参回调，返回底层 lerobot 的入口函数（如 lerobot-record 的 main）。
    仅在“真正执行”时才调用它，从而让 --dry-run 无需 import lerobot（可在无 torch 的机器上预览命令）。
    """
    pretty = " \\\n    ".join(shlex.quote(a) for a in argv)
    print(f"\n等价的 lerobot 命令：\n  {prog} \\\n    {pretty}\n")
    if dry_run:
        print("(--dry-run：仅打印，不执行)")
        return
    enter_workdir()
    sys.argv = [prog, *argv]
    entry = entry_loader()
    entry()
