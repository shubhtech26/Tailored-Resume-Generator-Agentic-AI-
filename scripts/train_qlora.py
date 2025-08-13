from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Dict

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType


PROMPT_SYS = (
    "You are a professional resume writer. Given a base resume and a job description, "
    "produce a concise ATS-friendly resume in Markdown that uses STAR bullets and aligns to JD keywords."
)


def format_example(example: Dict[str, str], tokenizer) -> Dict[str, List[int]]:
    resume_text = example["resume_text"].strip()
    jd_text = example["jd_text"].strip()
    target_md = example["target_resume_md"].strip()

    user = (
        "Base Resume:\n---\n" + resume_text + "\n---\n\n" +
        "Job Description:\n---\n" + jd_text + "\n---\n\n"
        "Write the tailored resume now."
    )

    conversation = (
        f"<|system|>\n{PROMPT_SYS}\n<|end|>\n"
        f"<|user|>\n{user}\n<|end|>\n"
        f"<|assistant|>\n{target_md}\n<|end|>\n"
    )

    toks = tokenizer(
        conversation,
        truncation=True,
        max_length=int(os.getenv("MAX_SEQ_LEN", "4096")),
        padding=False,
    )
    toks["labels"] = toks["input_ids"].copy()
    return toks


def main():
    model_name = os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
    ds_path = os.getenv("DATASET", "jsonl::data/train.jsonl")
    out_dir = os.getenv("OUTPUT_DIR", "outputs/qlora")
    lr = float(os.getenv("LR", "1e-4"))
    epochs = int(os.getenv("EPOCHS", "2"))
    per_device = int(os.getenv("BATCH", "2"))

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_4bit=True,
        device_map="auto",
    )

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"
        ],
    )
    model = get_peft_model(base, peft_cfg)

    if ds_path.startswith("jsonl::"):
        jsonl_path = ds_path.split("::", 1)[1]
        dataset = load_dataset("json", data_files=jsonl_path, split="train")
    else:
        dataset = load_dataset(ds_path, split="train")

    def map_fn(ex):
        return format_example(ex, tokenizer)

    tokenized = dataset.map(map_fn, remove_columns=dataset.column_names)

    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=int(os.getenv("ACCUM", "16")),
        num_train_epochs=epochs,
        learning_rate=lr,
        logging_steps=20,
        save_steps=200,
        save_total_limit=2,
        optim="adamw_torch",
        bf16=True,
        report_to=[],
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=args, train_dataset=tokenized, data_collator=collator)
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    print(f"Saved LoRA adapter and tokenizer to {out_dir}")


if __name__ == "__main__":
    main()



