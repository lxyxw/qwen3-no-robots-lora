"""使用 TRL 和 PEFT 对 Qwen3-4B-Base 进行 BF16 LoRA 指令微调。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from common import DEFAULT_MODEL_ID, get_tokenizer, prepare_sft_split, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 No Robots 上进行 BF16 LoRA 指令微调。")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-dir", default="data/processed/no_robots")
    parser.add_argument(
        "--output-dir",
        default="outputs/qwen3-4b-base-no-robots-lora",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--dataset-num-proc",
        type=int,
        default=4,
        help="Number of dataset tokenization processes.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=4,
        help="Number of DataLoader workers.",
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 这个配置按 NVIDIA GPU 的 BF16 训练设计，启动前先明确检查硬件能力。
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The detected GPU does not report BF16 support.")

    set_seed(args.seed)
    data = load_from_disk(args.data_dir) #加载数据
    train_dataset = prepare_sft_split(data["train"], "train")
    if args.train_limit is not None:
        # 小规模试跑时随机抽取固定数量样本，先验证完整训练链路。
        limit = min(args.train_limit, len(train_dataset))
        train_dataset = train_dataset.shuffle(seed=args.seed).select(range(limit))
    #加载 tokenizer 和基础模型
    tokenizer = get_tokenizer(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    model.config.use_cache = False #这一步得到 tokenizer：文字和 token ID 之间的转换器，model：Qwen3-4B-Base

    # all-linear 会把 LoRA 注入模型中的全部线性层，省去手动维护层名。 
    peft_config = LoraConfig(
        r=args.lora_r,   #32 r 是 LoRA 的秩
        lora_alpha=args.lora_alpha,  #64 lora_alpha 是 LoRA 更新的缩放系数 W_new = W + (alpha / r) × (B × A)
        lora_dropout=args.lora_dropout,  #0.05
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )#配置lora

    # 冒烟测试按 step 评估；正式多轮训练则在每个 epoch 结束时评估。
    interval_strategy = "steps" if args.max_steps > 0 else "epoch"
    interval_steps = max(10, args.max_steps // 2) if args.max_steps > 0 else None

    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        packing=args.packing,
        # 只在 assistant 回复 token 上计算损失，不让模型学习复述用户输入。
        assistant_only_loss=True, #模型学习的不是“复述用户问题”，而是“应该如何回答”
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,#几个batch累积的梯度才更新一次参数
        num_train_epochs=args.epochs,#看几轮 全部数据
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        bf16=True,
        tf32=True,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if args.gradient_checkpointing else None
        ),
        eval_strategy=interval_strategy,
        eval_steps=interval_steps,
        save_strategy=interval_strategy,
        save_steps=interval_steps,
        logging_steps=10,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_torch_fused",
        dataset_num_proc=args.dataset_num_proc,
        dataloader_num_workers=args.dataloader_num_workers,
        seed=args.seed,
        data_seed=args.seed,
        report_to="tensorboard",
        run_name=Path(args.output_dir).name,
    )

    trainer = SFTTrainer( #交给TRL进行监督式微调Supervised Fine-Tuning训练，内包含训练循环
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=prepare_sft_split(data["validation"], "validation"),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    # 打印可训练参数比例，便于确认当前确实是 LoRA 而不是全量微调。
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(args.output_dir) #保存模型
    tokenizer.save_pretrained(args.output_dir)
    # 训练完成后只使用一次保留的 test 集，给出最终损失指标。
    test_metrics = trainer.evaluate(
        prepare_sft_split(data["test"], "test"), metric_key_prefix="test"
    )
    trainer.log_metrics("test", test_metrics)
    trainer.save_metrics("test", test_metrics)
    print(f"Saved adapter and tokenizer to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
