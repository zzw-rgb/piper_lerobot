"""
真机前置自检:在采集/部署真正连硬件之前,检查三件必备条件,不满足就早失败并给出可执行的修复命令,
避免底层抛出晦涩的 OSError / ModuleNotFoundError。

检查项:
1. piper_sdk 是否已安装(采集/部署会 import piper_sdk 连 CAN)。
2. CAN 接口:can_follower(从臂,必查);can_master(主臂,仅遥操作采集时查)。要求接口存在、状态 UP、比特率 1Mbps。
3. 相机 udev 别名:/dev/video_top、/dev/video_wrist、/dev/video_down 是否存在。

只在 Linux 上执行实质检查;其它平台(如在 Windows 上 --dry-run 预览)直接跳过。
CAN 接口的命名/激活需要 sudo,本脚本只“校验并提示”,不代替执行(自动 sudo 在非交互环境会卡住)。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from importlib import util as _importlib_util

CAN_BITRATE = 1000000
CAMERA_ALIASES = ["/dev/video_top", "/dev/video_wrist", "/dev/video_down"]


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _check_can(iface: str) -> tuple[bool, str]:
    """检查一个 CAN 接口:存在 + UP + 比特率==1Mbps。返回 (是否 OK, 问题描述)。"""
    try:
        result = subprocess.run(
            ["ip", "-details", "link", "show", iface],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return False, "找不到 `ip` 命令,无法校验 CAN(请确认在 Linux 真机上运行)。"
    except Exception as error:  # noqa: BLE001
        return False, f"校验 CAN 时出错:{error}"

    if result.returncode != 0:
        return False, f"接口 {iface} 不存在(未激活/未命名)。"

    text = result.stdout
    is_up = "state UP" in text or re.search(r"<[^>]*\bUP\b[^>]*>", text) is not None
    if not is_up:
        return False, f"接口 {iface} 存在但未 UP。"

    match = re.search(r"bitrate (\d+)", text)
    if match and int(match.group(1)) != CAN_BITRATE:
        return False, f"接口 {iface} 比特率为 {match.group(1)},应为 {CAN_BITRATE}。"
    return True, ""


def preflight(need_master: bool = True) -> None:
    """真机前置自检。need_master=True 时同时检查主臂 CAN(遥操作采集需要)。

    在 collect_data.py/deploy.py 真正执行前调用(非 --dry-run 分支)。
    """
    if not _is_linux():
        print("[preflight] 非 Linux,跳过真机前置自检(仅 Linux 真机需要)。")
        return

    problems: list[tuple[str, str]] = []

    # 1) piper_sdk
    if _importlib_util.find_spec("piper_sdk") is None:
        problems.append(("缺少 piper_sdk", "pip install piper_sdk    # AgileX Piper SDK,采集/部署必需"))

    # 2) CAN 接口
    ifaces = ["can_follower"] + (["can_master"] if need_master else [])
    for iface in ifaces:
        ok, msg = _check_can(iface)
        if not ok:
            problems.append((f"CAN 接口 {iface} 未就绪", msg))

    # 3) 相机 udev 别名
    for alias in CAMERA_ALIASES:
        if not os.path.exists(alias):
            problems.append((f"相机别名 {alias} 不存在", "配置 udev 相机别名(见 udev/99-piper-cameras.rules 与 README)"))

    if not problems:
        print("[preflight] 真机前置自检通过。")
        return

    print("\n[preflight] 真机前置检查未通过:\n")
    for title, fix in problems:
        print(f"  ✗ {title}")
        print(f"      → {fix}")
    print(
        "\nCAN 激活参考(需 sudo;脚本就在本目录 piper_real,USB 地址用 find_all_can_port.sh 实测值替换):\n"
        "  bash find_all_can_port.sh\n"
        '  sudo bash can_activate.sh can_master   1000000 "<主臂USB地址>"\n'
        '  sudo bash can_activate.sh can_follower 1000000 "<从臂USB地址>"\n'
        "  # 同一开机会话内接口已命名过,可直接:sudo bash can_up.sh\n"
        "\n修复上述问题后重试。若要跳过本自检(自行确保环境就绪),给命令加 --skip-preflight。"
    )
    sys.exit(1)


if __name__ == "__main__":
    # 也可单独运行:python preflight.py  (默认检查主+从两路 CAN)
    preflight(need_master="--follower-only" not in sys.argv)
