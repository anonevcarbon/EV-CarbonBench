"""
LoRA 微调启动器
============================================
基于 LLaMA-Factory (兼容 ShareGPT 多模态格式) 进行 LoRA 训练。
对每个被试 VLM 单独训练一个 LoRA adapter。

依赖:
  pip install llamafactory[torch,metrics] 或 ms-swift
  bitsandbytes accelerate peft

为每个模型生成一份 dataset_info 和一份 训练 YAML, 然后调用 llamafactory-cli。

输出:
  finetune/adapters/{model_id}/    # 训练好的 LoRA 权重
  finetune/yamls/{model_id}.yaml   # 训练配置
"""
import os, json, argparse, subprocess, sys


# ============================================================
# 模型 → LLaMA-Factory template 名映射
# ============================================================
LF_TEMPLATE = {
    "qwen2.5-vl-7b": "qwen2_vl",
    "qwen2.5-vl-32b": "qwen2_vl",
    "internvl2.5-8b": "intern_vl",
    "llava-onevision-7b": "llava_next",
    "gemma3-12b": "gemma",
    "qwen3-8b": "qwen",
    "llama3-8b": "llama3",
}

LF_MODEL_PATH = {
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl-32b": "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl2.5-8b": "OpenGVLab/InternVL2_5-8B",
    "llava-onevision-7b": "lmms-lab/llava-onevision-qwen2-7b-ov",
    "gemma3-12b": "google/gemma-3-12b-it",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
}


def build_dataset_info(train_jsonl: str, dataset_info_path: str,
                        dataset_name: str = "ev_carbonbench"):
    """LLaMA-Factory 需要 dataset_info.json 注册数据集"""
    info = {
        dataset_name: {
            "file_name": train_jsonl,
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "images": "images",
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
            }
        }
    }
    with open(dataset_info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def build_yaml(model_id: str, train_jsonl: str, output_dir: str,
                dataset_info_dir: str,
                lora_rank: int = 16, lora_alpha: int = 32,
                num_epochs: float = 3.0, batch_size: int = 1,
                grad_accum: int = 16, learning_rate: float = 1e-4):
    """生成 LLaMA-Factory 训练 YAML"""
    template = LF_TEMPLATE.get(model_id)
    model_path = LF_MODEL_PATH.get(model_id)
    if template is None or model_path is None:
        raise ValueError(f"未注册的模型: {model_id}")

    yaml_content = f"""# LLaMA-Factory LoRA 训练配置 - EV-CarbonBench
### model
model_name_or_path: {model_path}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: {lora_rank}
lora_alpha: {lora_alpha}
lora_dropout: 0.05

### dataset
dataset: ev_carbonbench
dataset_dir: {dataset_info_dir}
template: {template}
cutoff_len: 4096
max_samples: 100000
overwrite_cache: true
preprocessing_num_workers: 8

### output
output_dir: {output_dir}
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: {batch_size}
gradient_accumulation_steps: {grad_accum}
learning_rate: {learning_rate}
num_train_epochs: {num_epochs}
lr_scheduler_type: cosine
warmup_ratio: 0.03
bf16: true
ddp_timeout: 180000000

### vision specific (if VLM)
freeze_vision_tower: true
freeze_multi_modal_projector: false
image_resolution: 448
"""
    yaml_path = os.path.join(output_dir, f'{model_id}_train.yaml')
    os.makedirs(output_dir, exist_ok=True)
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    return yaml_path


def run_finetune(yaml_path: str):
    """调用 llamafactory-cli train"""
    cmd = ["llamafactory-cli", "train", yaml_path]
    print(f"[运行] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', required=True,
                        choices=list(LF_TEMPLATE.keys()))
    parser.add_argument('--train_jsonl', required=True,
                        help='build_train_data.py 产出的 jsonl')
    parser.add_argument('--output_root', default='./finetune/adapters')
    parser.add_argument('--lora_rank', type=int, default=16)
    parser.add_argument('--num_epochs', type=float, default=3.0)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--grad_accum', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--dry_run', action='store_true',
                        help='只生成 YAML 不实际训练')
    args = parser.parse_args()

    output_dir = os.path.join(args.output_root, args.model_id)
    os.makedirs(output_dir, exist_ok=True)

    # 1) 注册 dataset_info
    dataset_info_dir = os.path.join(args.output_root, 'dataset_info')
    os.makedirs(dataset_info_dir, exist_ok=True)
    abs_jsonl = os.path.abspath(args.train_jsonl)
    build_dataset_info(abs_jsonl,
                        os.path.join(dataset_info_dir, 'dataset_info.json'))

    # 2) 生成 YAML
    yaml_path = build_yaml(
        model_id=args.model_id, train_jsonl=abs_jsonl,
        output_dir=output_dir, dataset_info_dir=dataset_info_dir,
        lora_rank=args.lora_rank, num_epochs=args.num_epochs,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        learning_rate=args.learning_rate)
    print(f"[YAML] {yaml_path}")

    if args.dry_run:
        print("[Dry-run] 跳过实际训练")
        return

    # 3) 训练
    run_finetune(yaml_path)
    print(f"\n[完成] LoRA adapter → {output_dir}")


if __name__ == '__main__':
    main()
