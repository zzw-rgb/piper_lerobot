"""
步骤 3：训练策略（pi05 / ACT / SmolVLA）。

底层复用定制版 LeRobot 的 `lerobot-train`。策略类型与超参全部来自 YAML 的 `train:` 段，
数据集来自 `train.dataset_repo_id`（不填则回退到 `collect.repo_id`）。检查点默认存到
`train.output_dir`（相对 piper_real，即 ./outputs/...）。

【运行方式】（Linux GPU 机）
    conda activate lerobot
    cd /path/to/piper_real

    # 单卡
    CUDA_VISIBLE_DEVICES=0 python train.py --config_path=config/pi05_pnp.yaml

    # 多卡（accelerate 启动本封装脚本即可，等价于官方多卡命令）
    CUDA_VISIBLE_DEVICES=3,4,5,6,7 accelerate launch --num_processes=5 \
        train.py --config_path=config/pi05_pnp.yaml

    # 只预览等价的 lerobot 命令：
    python train.py --config_path=config/pi05_pnp.yaml --dry-run

    # 临时改参数（逃生舱，原样透传，例如换更少步数快速验证）：
    python train.py --config_path=config/pi05_pnp.yaml --steps=1000
"""

from _common import add, bootstrap, load_config, run

bootstrap()  # 须在 import lerobot 之前


def build_argv(cfg: dict, extra: list[str]) -> list[str]:
    """把 YAML 的训练段转换为 ``lerobot-train`` 参数，不在此实现训练算法。"""
    train = cfg.get("train", {})
    if "policy_type" not in train:
        raise ValueError("配置缺少 `train.policy_type`（如 pi05 / act / smolvla）。")

    # 数据集：优先 train.dataset_repo_id，否则用采集段的 repo_id
    dataset_repo_id = train.get("dataset_repo_id") or cfg.get("collect", {}).get("repo_id")
    if not dataset_repo_id:
        raise ValueError("配置缺少数据集仓库名（train.dataset_repo_id 或 collect.repo_id）。")

    argv: list[str] = []
    add(argv, "--dataset.repo_id", dataset_repo_id)
    add(argv, "--policy.type", train["policy_type"])
    add(argv, "--policy.pretrained_path", train.get("pretrained_path"))
    add(argv, "--policy.repo_id", train.get("policy_repo_id"))
    add(argv, "--policy.device", train.get("device", "cuda"))
    add(argv, "--policy.dtype", train.get("dtype"))
    add(argv, "--policy.compile_model", train.get("compile_model"), is_bool=True)
    add(argv, "--policy.gradient_checkpointing", train.get("gradient_checkpointing"), is_bool=True)
    # push_to_hub 默认 False:LeRobot 里 policy.push_to_hub 默认 True 且要求 policy.repo_id 非空,
    # 否则 cfg.validate() 直接抛错(ACT 这类没填 repo_id 的会崩);且默认 True 会在训练结束自动推 Hub(需登录)。
    # 真机训练默认离线,不写就不推;需要推送时在 yaml 里显式 push_to_hub: true 并给 policy_repo_id。
    add(argv, "--policy.push_to_hub", train.get("push_to_hub", False), is_bool=True)
    add(argv, "--output_dir", train.get("output_dir"))
    add(argv, "--job_name", train.get("job_name"))
    add(argv, "--batch_size", train.get("batch_size"))
    add(argv, "--steps", train.get("steps"))
    add(argv, "--num_workers", train.get("num_workers"))
    add(argv, "--save_freq", train.get("save_freq"))
    add(argv, "--log_freq", train.get("log_freq"))
    add(argv, "--seed", train.get("seed"))
    add(argv, "--resume", train.get("resume"), is_bool=True)
    add(argv, "--wandb.enable", train.get("wandb_enable"), is_bool=True)
    add(argv, "--wandb.project", train.get("wandb_project"))

    # 策略专属超参透传：train.policy_overrides 下的每个 k: v -> --policy.k=v
    # （例如 ACT 的 chunk_size / n_action_steps，SmolVLA 的 chunk_size 等）
    for key, value in (train.get("policy_overrides") or {}).items():
        add(argv, f"--policy.{key}", value)

    argv.extend(extra)  # 追加逃生舱里的临时覆盖
    return argv


def main() -> None:
    cfg, extra, dry_run, _skip = load_config("训练 piper 策略（pi05 / ACT / SmolVLA）")
    argv = build_argv(cfg, extra)

    def load_entry():
        from lerobot.scripts.lerobot_train import main as train_main

        return train_main

    run("lerobot-train", argv, dry_run, load_entry)


if __name__ == "__main__":
    main()
