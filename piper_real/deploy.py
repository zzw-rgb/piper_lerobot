"""
步骤 4：把训练好的策略部署到 piper 真机执行。

在 LeRobot 里，真机“部署/评估”就是带策略运行 `lerobot-record`：用 `--policy.path` 指定检查点，
策略据当前观测推理动作并下发从臂，同时把评估回合录成数据集（默认不上传 Hub）。本脚本读取
YAML 的 `deploy:` 段构造该命令；相机默认值仍由 PIPERFollowerConfig 提供，无需重复填写。

【运行方式】（Linux 真机）
    先决条件(见 README「真机接口准备」)：已装 piper_sdk/python-can；已激活从臂 CAN(can_follower，1Mbps)；
    已配好相机 udev 别名。脚本启动会先跑 preflight 自检(部署只需从臂 CAN)；想跳过加 --skip-preflight。

    conda activate lerobot
    cd /path/to/piper_real
    CUDA_VISIBLE_DEVICES=0 python deploy.py --config_path=config/pi05_pnp.yaml

    # 只预览等价的 lerobot 命令：
    python deploy.py --config_path=config/pi05_pnp.yaml --dry-run

    # 临时改检查点/回合数（逃生舱，原样透传）：
    python deploy.py --config_path=config/pi05_pnp.yaml --policy.path=./outputs/xxx/checkpoints/100000/pretrained_model

`deploy.policy_path` 指向 `pretrained_model` 目录；`deploy.eval_repo_id` 为评估录制写入的数据集名。
部署阶段无遥操作设备，回合间的复位需人工摆放物体。
"""

from _common import add, bootstrap, load_config, run

bootstrap()  # 须在 import lerobot 之前


def build_argv(cfg: dict, extra: list[str]) -> list[str]:
    """生成真机策略评估参数：加载检查点、执行动作并录制评估回合。"""
    task = cfg.get("task")
    if not task:
        raise ValueError("配置缺少 `task`（single_task 语言指令）。")
    fps = cfg.get("fps")
    deploy = cfg.get("deploy", {})
    if "policy_path" not in deploy:
        raise ValueError("配置缺少 `deploy.policy_path`（策略检查点 pretrained_model 目录）。")
    if "eval_repo_id" not in deploy:
        raise ValueError("配置缺少 `deploy.eval_repo_id`（评估录制写入的数据集名）。")

    argv: list[str] = ["--robot.type=piper_follower"]

    # 可选：机器人字段覆盖（相机默认已就位，一般留空）
    for key, value in (cfg.get("robot") or {}).items():
        add(argv, f"--robot.{key}", value)

    # 策略：--policy.path 由 RecordConfig.__post_init__ 用 get_path_arg 解析,且取“第一个”出现的值。
    # 因此若用户在命令行透传了 --policy.path(逃生舱覆盖),就不能再从 yaml 追加,否则 yaml 的值排在前面会赢。
    if not any(a.split("=", 1)[0] == "--policy.path" for a in extra):
        add(argv, "--policy.path", deploy["policy_path"])
    add(argv, "--policy.device", deploy.get("device"))

    add(argv, "--dataset.repo_id", deploy["eval_repo_id"])
    add(argv, "--dataset.single_task", task)
    add(argv, "--dataset.fps", fps)
    add(argv, "--dataset.num_episodes", deploy.get("num_episodes", 10))
    add(argv, "--dataset.episode_time_s", deploy.get("episode_time_s"))
    add(argv, "--dataset.reset_time_s", deploy.get("reset_time_s"))
    # 评估录制默认不上传 Hub
    add(argv, "--dataset.push_to_hub", deploy.get("push_to_hub", False), is_bool=True)
    add(argv, "--display_data", deploy.get("display_data", True), is_bool=True)

    argv.extend(extra)  # 追加逃生舱里的临时覆盖
    return argv


def main() -> None:
    cfg, extra, dry_run, skip_preflight = load_config("把 piper 策略部署到真机执行")
    argv = build_argv(cfg, extra)

    # 部署无遥操作,只用从臂,故只需从臂 CAN(can_follower)+相机就绪
    if not dry_run and not skip_preflight:
        from preflight import preflight

        preflight(need_master=False)

    def load_entry():
        from lerobot.scripts.lerobot_record import main as record_main

        return record_main

    run("lerobot-record", argv, dry_run, load_entry)


if __name__ == "__main__":
    main()
