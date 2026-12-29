from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/content/lora_data"))
OUT_ADAPTER_DIR = Path(os.environ.get("OUT_ADAPTER_DIR", "/content/lora_adapter"))
OUT_GGUF = Path(os.environ.get("OUT_GGUF", "/content/qwen3-4b-meeting-facts-lora.gguf"))
METRICS_JSON = Path(os.environ.get("METRICS_JSON", "/content/train_metrics.json"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "1536"))
EPOCHS = float(os.environ.get("EPOCHS", "3.0"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class CompletionOnlyChatDataset(Dataset):
    """Formats Qwen3 conversations (enable_thinking=False) and masks prompt tokens (-100)."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> None:
        self.samples: list[dict[str, list[int]]] = []
        skipped = 0
        for row in rows:
            messages = row["messages"]
            if len(messages) < 2 or messages[-1]["role"] != "assistant":
                skipped += 1
                continue
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

            if len(full_ids) > max_seq_len:
                # Truncate from the middle of long prompt if needed, preserving assistant answer
                ans_ids = full_ids[len(prompt_ids) :]
                keep_prompt = max_seq_len - len(ans_ids)
                if keep_prompt < 128:
                    skipped += 1
                    continue
                prompt_ids = prompt_ids[:keep_prompt]
                full_ids = prompt_ids + ans_ids

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            if not any(lbl != -100 for lbl in labels):
                skipped += 1
                continue
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
        print(f"Prepared {len(self.samples)} tokenized samples (skipped={skipped})", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_pad_collator(pad_token_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def convert_adapter_to_gguf(adapter_dir: Path, out_gguf: Path, base_model_id: str) -> None:
    llama_dir = Path("/content/llama.cpp")
    if not (llama_dir / "convert_lora_to_gguf.py").exists():
        print("Cloning llama.cpp (shallow) for convert_lora_to_gguf.py...", flush=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ],
            check=True,
        )

    # Resolve local HF cache directory for base model metadata
    from huggingface_hub import snapshot_download

    base_meta_dir = snapshot_download(
        repo_id=base_model_id,
        allow_patterns=["*.json", "tokenizer*", "vocab*", "merges*"],
    )
    cmd = [
        "python3",
        str(llama_dir / "convert_lora_to_gguf.py"),
        "--base",
        base_meta_dir,
        "--outtype",
        "f16",
        "--outfile",
        str(out_gguf),
        str(adapter_dir),
    ]
    print("Running GGUF LoRA conversion:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    size_mb = out_gguf.stat().st_size / (1024 * 1024)
    print(f"Converted LoRA GGUF successfully: {out_gguf} ({size_mb:.1f} MB)", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        use_bf16 = major >= 8
        gpu_name = torch.cuda.get_device_name(0)
    else:
        use_bf16 = False
        gpu_name = "CPU"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {gpu_name} | bf16={use_bf16} | base={BASE_MODEL}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    train_ds = CompletionOnlyChatDataset(train_rows, tokenizer, MAX_SEQ_LEN)
    val_ds = CompletionOnlyChatDataset(val_rows, tokenizer, MAX_SEQ_LEN)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir="/content/lora_checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        weight_decay=0.01,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_pad_collator(tokenizer.pad_token_id),
    )

    print("Evaluating baseline (pre-LoRA) validation loss...", flush=True)
    pre_eval = trainer.evaluate()
    pre_loss = float(pre_eval["eval_loss"])
    print(f"Pre-LoRA eval_loss={pre_loss:.4f} (ppl={math.exp(pre_loss):.2f})", flush=True)

    train_res = trainer.train()
    post_eval = trainer.evaluate()
    post_loss = float(post_eval["eval_loss"])
    print(
        f"Post-LoRA eval_loss={post_loss:.4f} (ppl={math.exp(post_loss):.2f}) | "
        f"train_loss={train_res.training_loss:.4f}",
        flush=True,
    )

    OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_ADAPTER_DIR))
    tokenizer.save_pretrained(str(OUT_ADAPTER_DIR))

    # Free GPU memory before GGUF conversion
    del trainer
    del model
    torch.cuda.empty_cache()

    convert_adapter_to_gguf(OUT_ADAPTER_DIR, OUT_GGUF, BASE_MODEL)

    metrics = {
        "base_model": BASE_MODEL,
        "gpu": gpu_name,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": EPOCHS,
        "lora_r": 16,
        "lora_alpha": 32,
        "pre_eval_loss": round(pre_loss, 4),
        "pre_eval_ppl": round(math.exp(pre_loss), 3),
        "post_eval_loss": round(post_loss, 4),
        "post_eval_ppl": round(math.exp(post_loss), 3),
        "final_train_loss": round(float(train_res.training_loss), 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "gguf_size_mb": round(OUT_GGUF.stat().st_size / (1024 * 1024), 2),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAINING SUMMARY:\n" + json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
