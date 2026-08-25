"""项目通用工具：文件读写、随机种子、聊天模板与模型加载。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Base"


def prepare_sft_split(dataset: Dataset, split_name: str) -> Dataset:
    """Keep only the conversational field before handing data to TRL.

    Some TRL versions select the prompt-completion path whenever a ``prompt``
    column is present, even when the actual examples are stored in
    ``messages``. No Robots can contain that metadata column, so explicitly
    select the schema used by this project.
    """
    if "messages" not in dataset.column_names:
        raise ValueError(
            f"{split_name} split must contain a 'messages' column; "
            f"found {dataset.column_names}. Re-run src/prepare_data.py."
        )
    return dataset.select_columns(["messages"])


def ensure_parent(path: str | Path) -> Path:
    """确保目标文件的父目录存在，并返回 Path 对象。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, payload: Any) -> None:
    """以 UTF-8 编码写入便于人工阅读的 JSON 文件。"""
    path = ensure_parent(path)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """将多条记录写成 JSONL，每行对应一条样本。"""
    path = ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件，并自动跳过空行。"""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def set_seed(seed: int) -> None:
    """固定 Python 与 PyTorch 的随机种子，方便复现实验。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_tokenizer(model_id: str = DEFAULT_MODEL_ID):
    """加载分词器；若没有 pad token，则复用 eos token。"""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def render_chat(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    tokenize: bool,
    add_generation_prompt: bool, #表示最后补上 assistant 的开头，告诉模型：现在轮到你回答了
): #训练时通常不加，因为完整 assistant 答案已经在数据里；推理时要加，因为模型要从这里开始生成
    """渲染 Qwen 对话，同时兼容不支持 enable_thinking 的旧版模板。"""
    kwargs = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        # Qwen3 支持关闭思考模式；旧版 transformers 可能没有这个参数。
        return tokenizer.apply_chat_template(
            messages,
            enable_thinking=False, #qwen3的设置：关闭思考模式
            **kwargs,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    adapter_path: str | None = None,
    attn_implementation: str = "sdpa",
):
    """以 BF16 加载基础模型，并按需挂载 LoRA 适配器。"""
    if not torch.cuda.is_available():
        raise RuntimeError("This project expects a CUDA GPU.")

    tokenizer = get_tokenizer(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    if adapter_path:
        # PeftModel 只加载较小的 LoRA 权重，基础模型参数保持不变。
        model = PeftModel.from_pretrained(model, adapter_path)
    model.to("cuda")
    model.eval()
    return model, tokenizer


def split_prompt_and_reference(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], str]:
    """把最后一条 assistant 回复拆成参考答案，其余消息作为输入。"""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Expected the final message to have role='assistant'.")
    return messages[:-1], messages[-1].get("content", "")
