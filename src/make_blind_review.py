"""将两组模型输出随机匿名化，生成 A/B 人工盲测表和解码密钥。"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from common import ensure_parent, read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="创建匿名的 A/B 人工评测表。")
    parser.add_argument("--system-a", required=True)
    parser.add_argument("--system-b", required=True)
    parser.add_argument("--name-a", default="baseline")
    parser.add_argument("--name-b", default="lora")
    parser.add_argument("--output-csv", default="results/blind_review.csv")
    parser.add_argument("--output-key", default="results/blind_review_key.json")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def display_prompt(messages: list[dict[str, str]]) -> str:
    """把多轮消息转换成适合在 CSV 中阅读的提示文本。"""
    return "\n\n".join(
        f"[{message.get('role', '').upper()}]\n{message.get('content', '')}"
        for message in messages
    )


def main() -> None:
    args = parse_args()
    rows_a = {row["prompt_id"]: row for row in read_jsonl(args.system_a)}
    rows_b = {row["prompt_id"]: row for row in read_jsonl(args.system_b)}
    shared_ids = sorted(set(rows_a) & set(rows_b))
    if not shared_ids:
        raise RuntimeError("The two files have no shared prompt_id values.")

    rng = random.Random(args.seed)
    review_rows: list[dict] = []
    # 密钥单独保存，评审者只能看到匿名的答案 A 和答案 B。
    key: dict[str, dict] = {}

    for index, prompt_id in enumerate(shared_ids, start=1):
        source_a = rows_a[prompt_id]
        source_b = rows_b[prompt_id]
        # 每道题独立随机交换左右位置，消除固定位置带来的评审偏差。
        swap = rng.choice([False, True])
        if swap:
            answer_a, answer_b = source_b["prediction"], source_a["prediction"]
            model_a, model_b = args.name_b, args.name_a
        else:
            answer_a, answer_b = source_a["prediction"], source_b["prediction"]
            model_a, model_b = args.name_a, args.name_b

        review_id = f"review-{index:04d}"
        review_rows.append(
            {
                "review_id": review_id,
                "category": source_a["category"],
                "prompt": display_prompt(source_a["prompt_messages"]),
                "reference_answer": source_a["reference"],
                "answer_a": answer_a,
                "answer_b": answer_b,
                "winner_A_B_Tie": "",
                "notes": "",
            }
        )
        key[review_id] = {
            "prompt_id": prompt_id,
            "answer_a_model": model_a,
            "answer_b_model": model_b,
        }

    rng.shuffle(review_rows)
    csv_path = ensure_parent(args.output_csv)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    write_json(args.output_key, key)
    print(f"Wrote blinded sheet to {Path(args.output_csv).resolve()}")
    print(f"Keep the key hidden from reviewers: {Path(args.output_key).resolve()}")


if __name__ == "__main__":
    main()
