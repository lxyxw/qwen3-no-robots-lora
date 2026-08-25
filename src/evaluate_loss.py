"""计算模型在指定数据划分上的 assistant-token loss 和困惑度。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_from_disk
from trl import SFTConfig, SFTTrainer

from common import DEFAULT_MODEL_ID, load_model, prepare_sft_split, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 assistant 回复 token 的损失。")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--data-dir", default="data/processed/no_robots")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = prepare_sft_split(load_from_disk(args.data_dir)[args.split], args.split)
    model, tokenizer = load_model(args.model_id, args.adapter_path)
    model.config.use_cache = False

    # 配置必须与训练阶段一致：不拼接样本，并且只评估 assistant token。
    config = SFTConfig(
        output_dir="results/_eval_cache",
        max_length=args.max_length,
        packing=False,
        assistant_only_loss=True,
        per_device_eval_batch_size=args.batch_size,
        bf16=True,
        report_to="none",
        dataset_num_proc=4,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        eval_dataset=dataset,
        processing_class=tokenizer,
    )
    metrics = trainer.evaluate()
    if "eval_loss" in metrics:
        # 困惑度是 loss 的指数形式，更直观，但开放式生成仍应结合人工评测。
        metrics["perplexity"] = float(torch.exp(torch.tensor(metrics["eval_loss"])))
    metrics["model_id"] = args.model_id
    metrics["adapter_path"] = args.adapter_path
    write_json(args.output, metrics)
    print(metrics)
    print(f"Wrote metrics to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
