"""
SupplyGuard QLoRA Specialist Fine-Tuning Pipeline (Ed Donner Week 7 Pattern)
--------------------------------------------------------------------------
Trains a domain-specialized 4-bit NF4 QLoRA adapter on Llama-3.2-3B-Instruct
(or Qwen2.5-3B-Instruct) using the human-approved MSME audit dataset continuously
curated by SupplyGuard's Human+AI Trust Gate (`training/msme_audit_feedback.jsonl`).

Run on a free Google Colab T4 GPU:
  pip install transformers datasets peft bitsandbytes trl accelerate
  python training/qlora_pipeline.py
"""

import os
import json

BASE_MODEL = os.getenv("QLORA_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
DATASET_FILE = "training/msme_audit_feedback.jsonl"
OUTPUT_ADAPTER_DIR = "training/supplyguard-qlora-adapter"


def get_qlora_config_summary() -> dict:
    return {
        "base_model": BASE_MODEL,
        "quantization": "4-bit NF4 + Double Quantization (bf16/fp16 compute)",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "dataset_path": DATASET_FILE,
        "output_dir": OUTPUT_ADAPTER_DIR,
    }


def train_qlora_adapter() -> None:
    import torch  # type: ignore[import-not-found]
    from datasets import load_dataset  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(
            f"{DATASET_FILE} not found. Approve at least one audit in SupplyGuard UI to generate training data."
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=lora_config,
        args=SFTConfig(
            output_dir=OUTPUT_ADAPTER_DIR,
            num_train_epochs=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            logging_steps=5,
            save_strategy="epoch",
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
        ),
    )
    trainer.train()
    trainer.model.save_pretrained(OUTPUT_ADAPTER_DIR)
    tokenizer.save_pretrained(OUTPUT_ADAPTER_DIR)
    print(f"QLoRA adapter saved to {OUTPUT_ADAPTER_DIR}")


if __name__ == "__main__":
    print(json.dumps(get_qlora_config_summary(), indent=2))
    if os.getenv("RUN_QLORA_TRAIN") == "1":
        train_qlora_adapter()