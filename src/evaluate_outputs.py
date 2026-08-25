"""对生成结果计算轻量自动指标，并按任务类别汇总。"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import read_jsonl, write_json


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="计算生成结果的轻量代理指标。")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def normalize(text: str) -> str:
    """统一大小写并移除标点，供精确匹配和 token F1 使用。"""
    return " ".join(TOKEN_PATTERN.findall(text.lower()))


def token_f1(prediction: str, reference: str) -> float:
    """按词项重叠计算预测答案与参考答案之间的 F1。"""
    pred_tokens = normalize(prediction).split()
    ref_tokens = normalize(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def mean(values: list[float]) -> float:
    """计算均值；空列表返回 NaN。"""
    return sum(values) / len(values) if values else math.nan


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.predictions)
    # 先逐条计算，再分别汇总总体结果与各类别结果。
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        prediction = row["prediction"]
        reference = row["reference"]
        metrics = {
            "nonempty": float(bool(prediction.strip())),
            "exact_match": float(normalize(prediction) == normalize(reference)),
            "token_f1": token_f1(prediction, reference),
            "prediction_chars": float(len(prediction)),
            "reference_chars": float(len(reference)),
        }
        by_category[row["category"]].append(metrics)

    def aggregate(items: list[dict]) -> dict:
        return {
            key: mean([item[key] for item in items])
            for key in items[0]
        } if items else {}

    all_metrics = [item for items in by_category.values() for item in items]
    report = {
        "rows": len(rows),
        "overall": aggregate(all_metrics),
        "by_category": {
            category: {"count": len(items), **aggregate(items)}
            for category, items in sorted(by_category.items())
        },
        "warning": (
            "精确匹配和 token F1 只能粗略衡量开放式生成质量，"
            "应以人工盲测对比作为主要质量结论。"
        ),
    }
    write_json(args.output, report)
    print(report)
    print(f"Wrote report to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
