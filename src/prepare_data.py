"""下载 No Robots 数据集，并生成可复现的训练、验证和测试划分。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="创建固定且按类别分层的训练集、验证集和测试集划分。"
    )
    parser.add_argument(
        "--dataset-id",
        default="HuggingFaceH4/no_robots",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/no_robots",
    )
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_dataset(args.dataset_id)

    # 保留原始字符串类别，同时创建临时 ClassLabel 列；
    # 因为 datasets.train_test_split 只能按 ClassLabel 特征进行分层抽样。
    train = raw["train"].add_column("_stratify", raw["train"]["category"])
    train = train.class_encode_column("_stratify")
    split = train.train_test_split(
        test_size=args.validation_size,
        seed=args.seed,
        stratify_by_column="_stratify",
    )

    # 官方 test 集保持不变，只从官方 train 集中划出固定的验证集。
    processed = DatasetDict(
        {
            "train": split["train"].remove_columns("_stratify"),
            "validation": split["test"].remove_columns("_stratify"),
            "test": raw["test"],
        }
    )

    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    processed.save_to_disk(str(output_dir))

    print(processed)
    for split_name, dataset in processed.items():
        print(split_name, Counter(dataset["category"]))
    print(f"Saved deterministic split to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
