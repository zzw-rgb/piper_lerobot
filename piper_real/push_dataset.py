"""
[可选] 把本地采集的 piper 数据集上传到 Hugging Face Hub。

采集脚本在 `collect.push_to_hub=true` 时会自动上传；本脚本用于事后单独/重新上传
（例如当时设了 false，或换机器补传）。

【运行方式】
    conda activate lerobot
    cd /path/to/piper_real
    hf auth login                                  # 需有写权限的 access token（旧版用 huggingface-cli login）
    python push_dataset.py --config_path=config/pi05_pnp.yaml

上传哪个数据集由 YAML 的 `collect.repo_id` 决定；本地目录由 `collect.root`（不填则用
HuggingFace 默认缓存目录）决定；是否私有由 `collect.private` 决定。
"""

from _common import bootstrap, load_config

bootstrap()  # 须在 import lerobot 之前


def main() -> None:
    cfg, _extra, dry_run, _skip = load_config("上传 piper 数据集到 Hugging Face Hub")
    collect = cfg.get("collect", {})
    repo_id = collect.get("repo_id")
    if not repo_id:
        raise ValueError("配置缺少 `collect.repo_id`（要上传的数据集仓库名）。")
    root = collect.get("root")  # None 表示用 HuggingFace 默认缓存目录
    private = bool(collect.get("private", False))

    print(f"准备上传数据集：repo_id={repo_id}  root={root or 'HF 默认缓存'}  private={private}")
    if dry_run:
        print("(--dry-run：仅打印，不执行)")
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=root)
    dataset.push_to_hub(private=private)
    print(f"上传完成：https://huggingface.co/datasets/{dataset.repo_id}")


if __name__ == "__main__":
    main()
