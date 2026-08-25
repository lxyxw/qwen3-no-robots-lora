"""启动 Gradio 页面，并排比较基础模型和 LoRA 模型的回答。"""

from __future__ import annotations

import argparse

import gradio as gr
import torch

from common import DEFAULT_MODEL_ID, load_model, render_chat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 Gradio 中比较基础模型与 LoRA 模型。")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--adapter-path",
        default="outputs/qwen3-4b-base-no-robots-lora",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer = load_model(args.model_id, args.adapter_path)

    def generate(messages: list[dict[str, str]], use_adapter: bool) -> str:
        """根据开关启用或临时关闭 LoRA，并生成一条回复。"""
        text = render_chat(
            tokenizer,
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        def run_generation():
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            return tokenizer.decode(
                output[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).strip()

        if use_adapter:
            return run_generation()
        # 同一个 PeftModel 可以临时禁用适配器，因此无需重复加载 4B 基础模型。
        with model.disable_adapter():
            return run_generation()

    def compare(system_prompt: str, user_prompt: str):
        """用完全相同的提示词分别生成 Base 和 LoRA 答案。"""
        messages: list[dict[str, str]] = []
        if system_prompt.strip(): #每次点击比较都会重新建立一份消息列表，所以它不会自动记住上一次点击的内容
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt.strip()})
        base_answer = generate(messages, use_adapter=False)
        lora_answer = generate(messages, use_adapter=True)
        return base_answer, lora_answer

#若需要多轮推理：
# history = [
#     {"role": "system", "content": "..."}
# ]

# history.append({"role": "user", "content": user_text})
# # 生成 assistant_answer
# history.append({"role": "assistant", "content": assistant_answer})
#下一轮继续使用同一个history


    
    with gr.Blocks(title="Qwen3 No Robots LoRA Comparison") as demo:
        gr.Markdown("# Qwen3-4B-Base vs No Robots LoRA")
        system_prompt = gr.Textbox(
            label="System prompt",
            value="You are a helpful assistant.",
        )
        user_prompt = gr.Textbox(
            label="User prompt",
            lines=8,
            placeholder="Enter an instruction...",
        )
        button = gr.Button("Compare")
        with gr.Row():
            base_output = gr.Textbox(label="Base model", lines=16)
            lora_output = gr.Textbox(label="LoRA model", lines=16)
        button.click(
            compare,
            inputs=[system_prompt, user_prompt],
            outputs=[base_output, lora_output],
        )

    demo.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
