"""使用隐藏密钥解码 A/B 盲测结果，并统计模型胜负。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="解码并统计 A/B 人工盲测结果。")
    parser.add_argument("--review-csv", default="results/blind_review.csv")
    parser.add_argument("--key", default="results/blind_review_key.json")
    parser.add_argument("--output", default="results/blind_review_score.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    overall: Counter = Counter()
    by_category: dict[str, Counter] = defaultdict(Counter)
    invalid: list[dict] = []

    with Path(args.review_csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = row["winner_A_B_Tie"].strip().lower()
            review_id = row["review_id"]
            # 兼容中英文平局写法；空白行表示尚未评审，不计入统计。
            if value in {"tie", "t", "平局"}:
                winner = "tie"
            elif value in {"a", "b"}:
                winner = key[review_id][f"answer_{value}_model"]
            elif not value:
                continue
            else:
                invalid.append({"review_id": review_id, "value": value})
                continue
            overall[winner] += 1
            by_category[row["category"]][winner] += 1

    total = sum(overall.values())
    report = {
        "reviewed": total,
        "overall_counts": dict(overall),
        "overall_rates": {
            key_name: count / total if total else 0.0
            for key_name, count in overall.items()
        },
        "by_category": {
            category: dict(counts)
            for category, counts in sorted(by_category.items())
        },
        "invalid_rows": invalid,
    }
    write_json(args.output, report)
    print(report)
    print(f"Wrote score to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
