"""
步骤 2：回放/可视化已采集的 piper 数据集（用 rerun 查看图像与关节曲线，核对采集质量）。

底层复用定制版 LeRobot 的 `lerobot-dataset-viz`。真机数据无法像仿真那样重放到物理场景，
因此这里是把数据集里记录的多路相机图像、observation.state 与 action 逐帧在 rerun 里展示。

【运行方式】（需要图形界面/rerun；数据默认从 HuggingFace 缓存或 Hub 读取）
    conda activate lerobot
    cd /path/to/piper_real
    python visualize_data.py --config_path=config/pi05_pnp.yaml                 # 看第 0 回合
    python visualize_data.py --config_path=config/pi05_pnp.yaml --episode-index=3
    python visualize_data.py --config_path=config/pi05_pnp.yaml --root=/data/xxx # 指定本地数据目录

    # 无桌面服务器：存成 .rrd 文件，之后用本地 rerun 打开
    python visualize_data.py --config_path=config/pi05_pnp.yaml --save=1 --output-dir=./output/rrd

要看哪个数据集由 YAML 的 `collect.repo_id` 决定（部署评估集可用 --root/--config 再指定）。
`--episode-index` 等未识别参数会原样透传给 lerobot-dataset-viz。
"""

from _common import bootstrap, load_config, run

bootstrap()  # 须在 import lerobot 之前


def build_argv(cfg: dict, extra: list[str]) -> list[str]:
    """生成数据集回放命令，并在未指定时默认查看第 0 个回合。"""
    collect = cfg.get("collect", {})
    repo_id = collect.get("repo_id")
    if not repo_id:
        raise ValueError("配置缺少 `collect.repo_id`（要可视化的数据集仓库名）。")

    # dataset-viz 用 argparse（参数是 --repo-id 这种连字符风格，且 --episode-index 必填）。
    # 若用户没在命令行给 --episode-index，就默认看第 0 回合。
    passthrough = list(extra)
    if not any(a.split("=", 1)[0] == "--episode-index" for a in passthrough):
        passthrough += ["--episode-index", "0"]

    return ["--repo-id", repo_id, *passthrough]


def main() -> None:
    cfg, extra, dry_run, _skip = load_config("回放/可视化 piper 数据集")
    argv = build_argv(cfg, extra)

    def load_entry():
        from lerobot.scripts.lerobot_dataset_viz import main as viz_main

        return viz_main

    run("lerobot-dataset-viz", argv, dry_run, load_entry)


if __name__ == "__main__":
    main()
