"""在固定测试子集上生成答案，供自动指标和人工盲测使用。"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_from_disk

from common import (
    DEFAULT_MODEL_ID,
    load_model,
    render_chat,
    set_seed,
    split_prompt_and_reference,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在固定测试子集上生成模型输出。")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--data-dir", default="data/processed/no_robots")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn-implementation", default="sdpa")
    return parser.parse_args()


def stratified_indices(dataset, count: int, seed: int) -> list[int]:
    """按类别轮流取样，尽量让小规模评测覆盖所有任务类别。"""
    if count >= len(dataset):
        return list(range(len(dataset)))

    rng = random.Random(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, category in enumerate(dataset["category"]):
        groups[category].append(index)
    for indices in groups.values():
        rng.shuffle(indices)

    selected: list[int] = []
    categories = sorted(groups)
    # 轮询每个类别各取一个样本，避免样本较多的类别主导评测集。
    while len(selected) < count:
        made_progress = False
        for category in categories:
            if groups[category] and len(selected) < count:
                selected.append(groups[category].pop())
                made_progress = True
        if not made_progress:
            break
    rng.shuffle(selected)
    return selected


def main() -> None:
    args = parse_args()
    set_seed(args.seed) 
    #选择测试数据：stratified_indices 按类别轮流取样，所以 100 条测试题尽量覆盖不同任务类别
    data = load_from_disk(args.data_dir)[args.split]  
    indices = stratified_indices(data, args.num_samples, args.seed)
    subset = data.select(indices)

    model, tokenizer = load_model(
        args.model_id,
        adapter_path=args.adapter_path,
        attn_implementation=args.attn_implementation,
    )
    tokenizer.padding_side = "left"

    rows: list[dict] = []
    for start in range(0, len(subset), args.batch_size):
        batch = subset[start : start + args.batch_size]
        prompts: list[list[dict[str, str]]] = []
        references: list[str] = []
        rendered: list[str] = []

        for messages in batch["messages"]:
            # 移除数据中的标准答案，只把历史消息交给模型生成。
            prompt_messages, reference = split_prompt_and_reference(messages)
            prompts.append(prompt_messages)
            references.append(reference)
            rendered.append( #应用对话模板
                render_chat(
                    tokenizer,
                    prompt_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        inputs = tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(model.device)
        # 左侧 padding 后，所有输入宽度一致；解码时只截取新生成部分。
        prompt_width = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                # 关闭采样，使 Base 与 LoRA 的对比更稳定、可复现。
                do_sample=False,#表示使用确定性的贪心解码，不随机抽样
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        decoded = tokenizer.batch_decode(
            generated[:, prompt_width:], #模型输出包含 原始输入+新生成的回答，只截取后者
            skip_special_tokens=True,
        )

        for offset, prediction in enumerate(decoded):
            rows.append(
                {
                    "prompt_id": batch["prompt_id"][offset],
                    "category": batch["category"][offset],
                    "prompt_messages": prompts[offset],
                    "reference": references[offset],
                    "prediction": prediction.strip(),
                    "model_id": args.model_id,
                    "adapter_path": args.adapter_path,
                }
            )
        print(f"Generated {len(rows)}/{len(subset)}")

    write_jsonl(args.output, rows)
    print(f"Wrote outputs to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
