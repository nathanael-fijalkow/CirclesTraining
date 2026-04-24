"""
Training Loop v5 — The Professional Stack
==========================================
This version delegates the training loop to SFTTrainer (TRL library).
The code is *shorter* than v4, yet does more: multi-GPU, mixed precision,
gradient accumulation, checkpointing, LR scheduling, logging.

Note on the handwritten model:
  v5 is intentionally HuggingFace-only.  SFTTrainer requires a model that
  conforms to the full HuggingFace PreTrainedModel interface (config, generation,
  save_pretrained …), which TinyTransformer does not implement.
  For rapid iteration, use v1–v4 with USE_HANDWRITTEN_MODEL = True.

The role of each package
─────────────────────────────────────────────────────────────────────────────
Package          
──────────────── ──────────────────────────────────────────────────────────
transformers     Model, tokenizer, TrainingArguments, schedulers
datasets         Structured, cached, streamable data loading from disk or Hub
trl              SFTTrainer — the standard fine-tuning loop for LLMs
peft             LoRA / QLoRA — fine-tune ~1 % of parameters (huge memory win)
bitsandbytes     4-bit / 8-bit quantisation (load a 7B model on a 16 GB GPU)
wandb            Experiment tracking, metric curves, artifact versioning

Note on model choice:
  Replace MODEL_NAME with any causal LM on the Hub, e.g.
    "meta-llama/Llama-3.2-1B"   (need access approval)
    "Qwen/Qwen2.5-0.5B"
    "HuggingFaceTB/SmolLM2-135M"
    "microsoft/phi-2"
"""

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from data import load_texts

# ── Optional: LoRA (Parameter-Efficient Fine-Tuning) ──────────────────────────
# Uncomment the block below to fine-tune only ~1 % of parameters.
# This cuts VRAM usage by 5–10× with almost no quality loss.
#
# from peft import LoraConfig
# peft_config = LoraConfig(
#     r=8,                           # rank of the low-rank update matrices
#     lora_alpha=16,                 # scaling factor (effective lr ∝ alpha/r)
#     target_modules="all-linear",   # apply LoRA to every linear layer
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
# )

# ── Optional: 4-bit quantisation (load large models on consumer GPUs) ─────────
# from transformers import BitsAndBytesConfig
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,
# )
# Then pass  quantization_config=bnb_config  to from_pretrained below.

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_NAME = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16 if (torch.cuda.is_available() or torch.backends.mps.is_available()) else torch.float32,
    # quantization_config=bnb_config,  # uncomment for 4-bit
)

# ── Data ───────────────────────────────────────────────────────────────────────
# In production you would load from the Hub, e.g.:
#   from datasets import load_dataset
#   dataset = load_dataset("HuggingFaceTB/smoltalk", "all", split="train")
#
# The dataset must have a column whose name matches dataset_text_field below.
# SFTTrainer will tokenise it automatically.

dataset = Dataset.from_dict({"text": load_texts(chunk_chars=512)})

# Optional: split into train / eval
splits  = dataset.train_test_split(test_size=0.1)
train_dataset = splits["train"]
eval_dataset  = splits["test"]

# ── Training configuration ────────────────────────────────────────────────────
# SFTConfig extends TrainingArguments with LLM-specific options.
training_args = SFTConfig(
    output_dir="./checkpoint_v5",

    # ── Schedule & optimiser ──────────────────────────────────────────────────
    num_train_epochs=3,
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=0.1,

    # ── Batching ──────────────────────────────────────────────────────────────
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # effective batch = 2 × 4 = 8

    # ── Precision & memory ────────────────────────────────────────────────────
    bf16=torch.cuda.is_available(),  # bfloat16 on CUDA; MPS uses bfloat16 via torch_dtype above
    gradient_checkpointing=False,    # set True to halve VRAM at ~20 % speed cost

    # ── SFT-specific ──────────────────────────────────────────────────────────
    max_length=128,
    dataset_text_field="text",       # column name in the dataset

    # ── Logging & saving ──────────────────────────────────────────────────────
    logging_steps=5,
    eval_strategy="no",
    # eval_strategy="epoch",           # run evaluation at the end of every epoch
    # save_strategy="epoch",           # must match eval_strategy when load_best_model_at_end=True
    # load_best_model_at_end=True,     # keep the checkpoint with lowest eval loss
    # metric_for_best_model="eval_loss",

    # report_to="wandb",               # log train + val loss curves to Weights & Biases
)

# ── Trainer ────────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    # eval_dataset=eval_dataset,     # uncomment if you did train_test_split
    # peft_config=peft_config,       # uncomment for LoRA
    processing_class=tokenizer,      # use  tokenizer=  for TRL < 0.12
)

# ── Go ─────────────────────────────────────────────────────────────────────────
trainer.train()
trainer.save_model("./final_model_v5")
print("\nDone. Model saved to './final_model_v5'")
