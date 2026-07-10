"""
步骤 1：piper 真机遥操作采集示教数据。

底层复用定制版 LeRobot 的 `lerobot-record`：用 piper_leader 主臂遥操作 piper_follower 从臂，
把每帧“相机图像 + 从臂关节/夹爪 + 动作”写成 LeRobotDataset。相机（top/wrist/down）默认值
已写在 PIPERFollowerConfig 里，本脚本无需再传一大段相机 JSON。

【运行方式】（在 Linux 真机上）
    先决条件(见 README「真机接口准备」)：已装 piper_sdk/python-can；已激活两路 CAN(can_master 主臂、
    can_follower 从臂，1Mbps)；已配好相机 udev 别名 /dev/video_top|wrist|down。脚本启动会先跑 preflight 自检，
    不满足会打印修复命令并退出；确认环境无误想跳过自检可加 --skip-preflight。

    conda activate lerobot
    cd /path/to/piper_real
    python collect_data.py --config_path=config/pi05_pnp.yaml

    # 只想预览将要执行的 lerobot 命令、不真正采集：
    python collect_data.py --config_path=config/pi05_pnp.yaml --dry-run

    # 不改 YAML，临时改某个参数（逃生舱，原样透传给 lerobot）：
    python collect_data.py --config_path=config/pi05_pnp.yaml --dataset.num_episodes=5

配置读取 YAML 的 `task`、`fps`、`collect:`（repo_id / num_episodes / reset_time_s / ...）
与可选的 `robot:` 覆盖段。采集完成后按 `collect.push_to_hub` 决定是否上传 Hub。
"""

from _common import add, bootstrap, load_config, run

bootstrap()  # 须在 import lerobot 之前


def build_argv(cfg: dict, extra: list[str]) -> list[str]:
    """把统一 YAML 的采集段翻译成原生 ``lerobot-record`` 参数列表。"""
    task = cfg.get("task")
    if not task:
        raise ValueError("配置缺少 `task`（single_task 语言指令）。")
    fps = cfg.get("fps")
    collect = cfg.get("collect", {})
    if "repo_id" not in collect:
        raise ValueError("配置缺少 `collect.repo_id`（数据集仓库名）。")

    argv: list[str] = ["--robot.type=piper_follower", "--teleop.type=piper_leader"]

    # 可选：机器人字段覆盖（相机默认已就位，一般留空）。例如 {teleop_joint_alpha: 0.25}
    for key, value in (cfg.get("robot") or {}).items():
        add(argv, f"--robot.{key}", value)

    add(argv, "--dataset.repo_id", collect["repo_id"])
    add(argv, "--dataset.single_task", task)
    add(argv, "--dataset.fps", fps)
    add(argv, "--dataset.num_episodes", collect.get("num_episodes"))
    add(argv, "--dataset.episode_time_s", collect.get("episode_time_s"))
    add(argv, "--dataset.reset_time_s", collect.get("reset_time_s"))
    add(argv, "--dataset.push_to_hub", collect.get("push_to_hub"), is_bool=True)
    add(argv, "--dataset.private", collect.get("private"), is_bool=True)
    add(argv, "--resume", collect.get("resume"), is_bool=True)
    add(argv, "--display_data", collect.get("display_data", True), is_bool=True)

    argv.extend(extra)  # 追加逃生舱里的临时覆盖
    return argv


def main() -> None:
    cfg, extra, dry_run, skip_preflight = load_config("piper 真机遥操作采集示教数据")
    argv = build_argv(cfg, extra)

    # 采集要遥操作,主+从两路 CAN 都需就绪
    if not dry_run and not skip_preflight:
        from preflight import preflight

        preflight(need_master=True)

    def load_entry():
        from lerobot.scripts.lerobot_record import main as record_main

        return record_main

    run("lerobot-record", argv, dry_run, load_entry)


if __name__ == "__main__":
    main()
