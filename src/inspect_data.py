"""训练前检查数据格式、类别分布和序列长度。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from common import DEFAULT_MODEL_ID, get_tokenizer, render_chat, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练前检查 No Robots 数据集。")
    parser.add_argument("--data-dir", default="data/processed/no_robots")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", default="results/data_report.json")
    return parser.parse_args()


def percentile_summary(lengths: list[int]) -> dict[str, float]:
    """汇总长度分布，并统计超过常用上下文长度的样本数。"""
    if not lengths:
        return {}
    return {
        "min": int(np.min(lengths)),
        "p50": float(np.percentile(lengths, 50)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(np.max(lengths)),
        "over_2048": int(sum(x > 2048 for x in lengths)),
        "over_4096": int(sum(x > 4096 for x in lengths)),
    }


def inspect_split(dataset, tokenizer) -> dict:
    """检查一个数据划分的消息结构，并用模型模板计算 token 长度。"""
    errors: list[dict] = []
    token_lengths: list[int] = []
    message_counts: list[int] = []
    prompt_ids: list[str] = []

    for index, row in enumerate(dataset):
        messages = row.get("messages") or []
        prompt_ids.append(row.get("prompt_id", ""))
        message_counts.append(len(messages))

        # SFT 样本必须包含消息，且最后一条消息必须是 assistant 的目标回复。
        if not messages:
            errors.append({"index": index, "error": "empty_messages"})
            continue
        if messages[-1].get("role") != "assistant":
            errors.append({"index": index, "error": "last_role_not_assistant"})
        if any(not str(message.get("content", "")).strip() for message in messages):
            errors.append({"index": index, "error": "empty_content"})
        if any(
            message.get("role") not in {"system", "user", "assistant"}
            for message in messages
        ):
            errors.append({"index": index, "error": "unknown_role"})

        # 必须使用实际训练模型的聊天模板，字符数不能替代 token 数。
        token_ids = render_chat(
            tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        token_lengths.append(len(token_ids))

    duplicate_prompt_ids = len(prompt_ids) - len(set(prompt_ids))
    return {
        "rows": len(dataset),
        "categories": dict(Counter(dataset["category"])),
        "token_lengths": percentile_summary(token_lengths),
        "message_counts": percentile_summary(message_counts),
        "duplicate_prompt_ids": duplicate_prompt_ids,
        "validation_errors": errors[:100],
        "validation_error_count": len(errors),
    }


def main() -> None:
    args = parse_args()
    data = load_from_disk(args.data_dir)
    tokenizer = get_tokenizer(args.model_id)

    report = {
        "dataset_path": str(Path(args.data_dir).resolve()),
        "model_id": args.model_id,
        "splits": {
            split_name: inspect_split(dataset, tokenizer)
            for split_name, dataset in data.items()
        },
    }
    write_json(args.output, report)
    print(f"Wrote data audit to {Path(args.output).resolve()}")
    for split_name, summary in report["splits"].items():
        print(split_name, summary["token_lengths"])


if __name__ == "__main__":
    main()
