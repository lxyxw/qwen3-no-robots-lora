# Qwen3-4B No Robots LoRA

这个项目使用 `HuggingFaceH4/no_robots` 对 `Qwen/Qwen3-4B-Base` 进行 BF16 LoRA 指令微调，并严格比较训练前后的指令遵循能力。

项目故意把流程拆开：先固定数据和基线，再训练，最后对同一批 prompt 做自动统计与人工盲测。这样得到的不只是一个 adapter，还能回答“LoRA 是否真的让模型变好了”。

> No Robots 使用 CC BY-NC 4.0。这个项目按学习和非商业研究设计；公开或商业使用前请自行核对数据集和模型许可证。

## 文件分别做什么

| 文件 | 作用 |
|---|---|
| `src/prepare_data.py` | 下载数据，并固定生成 9000/500/500 切分 |
| `src/inspect_data.py` | 检查 role、空内容、重复 ID、类别和 token 长度 |
| `src/generate_outputs.py` | 用 Base、官方 Instruct 或 LoRA 生成固定测试答案 |
| `src/train_lora.py` | 使用 TRL + PEFT 进行 BF16 LoRA SFT |
| `src/evaluate_loss.py` | 计算 assistant token 上的测试 loss/perplexity |
| `src/evaluate_outputs.py` | 计算非空率、长度和 token-F1 等辅助指标 |
| `src/make_blind_review.py` | 隐藏模型身份，生成 A/B 人工盲测表 |
| `src/score_blind_review.py` | 解码盲测结果，计算 Base/LoRA 胜率 |
| `src/app.py` | Gradio 页面中并排比较 Base 和 LoRA |

## 1. 创建环境

建议在装有 RTX PRO 6000 的 Linux 服务器上运行：

```bash
conda create -n qwen-norobots python=3.11 -y
conda activate qwen-norobots

pip install -r requirements.txt
```

检查 GPU 和 BF16：

```bash
nvidia-smi

python - <<'PY'
import torch
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("BF16:", torch.cuda.is_bf16_supported())
PY
```

如果下载 Hugging Face 模型需要认证：

```bash
huggingface-cli login
```

## 2. 固定数据切分

在项目根目录执行：

```bash
python src/prepare_data.py
```

输出：

```text
data/processed/no_robots/
  train       9000
  validation   500
  test         500
```

脚本按 `category` 分层抽取验证集，并保留官方 test 不变。只要 seed 不变，每次实验的数据切分就相同。

## 3. 数据审计

```bash
python src/inspect_data.py
```

查看：

```text
results/data_report.json
```

重点关注：

- `validation_error_count` 应为 0；
- `duplicate_prompt_ids` 应为 0；
- `over_2048` 和 `over_4096` 决定训练最大长度；
- 如果超过 2048 的数据很多，完整训练改成 `--max-length 4096`。

## 4. 训练前生成 Baseline

先固定 100 条分层测试样本，并生成 Base 模型答案：

```bash
python src/generate_outputs.py \
  --model-id Qwen/Qwen3-4B-Base \
  --num-samples 100 \
  --output results/baseline_base.jsonl
```

也可以生成官方 post-trained Qwen3-4B 的参考答案：

```bash
python src/generate_outputs.py \
  --model-id Qwen/Qwen3-4B \
  --num-samples 100 \
  --output results/reference_instruct.jsonl
```

这一步必须发生在训练之前，避免根据 LoRA 的输出反过来挑选测试问题。

## 5. 冒烟训练

先用 500 条数据跑 50 steps：

```bash
python src/train_lora.py \
  --train-limit 500 \
  --max-steps 50 \
  --batch-size 2 \
  --gradient-accumulation 2 \
  --eval-batch-size 1 \
  --dataset-num-proc 1 \
  --dataloader-num-workers 0 \
  --no-packing \
  --output-dir outputs/smoke-lora
```

`train_lora.py` 会在交给 TRL 前只保留 `messages` 列。这样可以兼容旧版
TRL：No Robots 的辅助 `prompt` 列不会被误判成 prompt-completion 数据，避免
`KeyError: 'completion'`。`--no-packing` 用于冒烟阶段，避免 `sdpa` attention
与 TRL 的 padding-free 兼容性警告；正式训练可以在确认环境稳定后再打开 packing。

检查：

1. `print_trainable_parameters()` 显示只有少量 LoRA 参数可训练；
2. loss 不是 NaN；
3. `outputs/smoke-lora/adapter_model.safetensors` 存在；
4. adapter 能通过 `generate_outputs.py` 重新加载；
5. 生成结果不为空且能够停止。

冒烟 adapter 推理：

```bash
python src/generate_outputs.py \
  --adapter-path outputs/smoke-lora \
  --num-samples 10 \
  --output results/smoke_outputs.jsonl
```

## 6. 完整 LoRA 训练

默认主实验：

```bash
python src/train_lora.py \
  --model-id Qwen/Qwen3-4B-Base \
  --max-length 2048 \
  --batch-size 8 \
  --gradient-accumulation 2 \
  --epochs 2 \
  --learning-rate 1e-4 \
  --lora-r 32 \
  --lora-alpha 64 \
  --output-dir outputs/qwen3-4b-base-no-robots-lora
```

有效 batch size 是 `8 × 2 = 16`。96GB 显存下先关闭 gradient checkpointing，可以获得更好的速度。如果显存不足：

```bash
--batch-size 4 --gradient-accumulation 4 --gradient-checkpointing
```

查看 TensorBoard：

```bash
tensorboard --logdir outputs/qwen3-4b-base-no-robots-lora/runs
```

## 7. 比较测试 loss

Base：

```bash
python src/evaluate_loss.py \
  --output results/base_loss.json
```

LoRA：

```bash
python src/evaluate_loss.py \
  --adapter-path outputs/qwen3-4b-base-no-robots-lora \
  --output results/lora_loss.json
```

如果 LoRA 的测试 loss 显著降低，说明它更接近人工参考回答。但开放式任务不能只依赖 loss 或 perplexity。

## 8. 生成 LoRA 测试答案

必须使用和 Baseline 相同的 `--seed`、`--num-samples` 和测试集：

```bash
python src/generate_outputs.py \
  --adapter-path outputs/qwen3-4b-base-no-robots-lora \
  --num-samples 100 \
  --output results/lora_outputs.jsonl
```

计算辅助指标：

```bash
python src/evaluate_outputs.py \
  --predictions results/lora_outputs.jsonl \
  --output results/lora_output_metrics.json
```

Exact Match 和 token-F1 对开放式生成意义有限，只能用来发现空答案、严重长度异常和极端偏离。

## 9. 人工盲测

生成随机 A/B 表：

```bash
python src/make_blind_review.py \
  --system-a results/baseline_base.jsonl \
  --system-b results/lora_outputs.jsonl \
  --name-a base \
  --name-b lora
```

把 `results/blind_review.csv` 发给评审者，但不要把 `blind_review_key.json` 发给他们。

评审者只填写：

```text
winner_A_B_Tie = A / B / Tie
notes = 判断理由
```

完成后计算结果：

```bash
python src/score_blind_review.py
```

主报告应给出：

- Base 胜率；
- LoRA 胜率；
- 平局率；
- 每个 category 的胜负数量；
- 典型成功与失败案例。

## 10. 启动对比 Demo

```bash
python src/app.py \
  --adapter-path outputs/qwen3-4b-base-no-robots-lora \
  --server-name 0.0.0.0 \
  --server-port 7860
```

页面只加载一份 Base 权重，通过临时启用/关闭 adapter 来并排显示 Base 和 LoRA，避免加载两份 4B 模型。

## 推荐验收标准

- 数据审计没有结构错误；
- 训练过程没有 NaN；
- adapter 能保存、重载和推理；
- LoRA 测试 loss 低于 Base；
- 盲测中 LoRA 胜率明显高于 Base；
- 至少 7/10 个类别没有退步；
- 不出现大规模空回答、无限重复或乱码；
- 所有实验命令、seed 和结果都记录在 README 或实验日志中。

## 重要解释

这个项目训练的是英文指令遵循能力。No Robots 不包含足够的中文数据，因此不能把中文提升作为目标。可以额外准备少量中文 prompt 做回归测试，检查模型是否退步，但不能据此声称它完成了中文微调。
