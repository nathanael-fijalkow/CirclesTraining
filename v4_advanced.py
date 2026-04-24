"""
Training Loop v4 — Advanced PyTorch
======================================
New in this version:
  - Automatic Mixed Precision (AMP)
      The model computes in float16/bfloat16 for speed and memory savings,
      but accumulates gradients in float32 to stay numerically stable.
      GradScaler prevents underflow by scaling the loss before backward().

  - Gradient accumulation
      We do N micro-batch forward/backward passes before one optimizer step.
      Effective batch size = BATCH_SIZE x GRAD_ACCUMULATION_STEPS, without
      needing N times more VRAM.

  - tqdm progress bar
      Displays live loss and learning rate inside the terminal.

  - Full checkpoint (model + optimizer + scheduler)
      Lets you resume training exactly where you left off.

  - Optional Weights & Biases logging
      Uncomment three lines to get curves, hyperparameter tables, and
      artifact versioning for free.
"""

import math
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm
from tiny_model import TinyTransformer, TinyConfig
from data import load_texts

# import wandb  # uncomment for experiment tracking

# ── Hyperparameters ────────────────────────────────────────────────────────────
USE_HANDWRITTEN_MODEL   = True   # ← set to False to use a HuggingFace model instead
MODEL_NAME              = "gpt2" # only used when USE_HANDWRITTEN_MODEL = False
LEARNING_RATE           = 5e-5
NUM_EPOCHS              = 5
BATCH_SIZE              = 4
GRAD_ACCUMULATION_STEPS = 4     # effective batch = BATCH_SIZE × this
MAX_LENGTH              = 128
WARMUP_RATIO            = 0.06
GRAD_CLIP               = 1.0
VAL_FRACTION            = 0.15
SAVE_PATH               = "./checkpoint_v4"

# ── Data ───────────────────────────────────────────────────────────────────────
texts = load_texts(chunk_chars=4 * MAX_LENGTH)  # ≈ MAX_LENGTH tokens per chunk

# ── Dataset ────────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, max_length: int):
        self.samples = []
        for text in texts:
            enc = tokenizer(text, max_length=max_length, truncation=True,
                            padding="max_length", return_tensors="pt")
            self.samples.append({
                "input_ids":      enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            })

    def __len__(self):          return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

# ── Setup ──────────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

if USE_HANDWRITTEN_MODEL:
    cfg   = TinyConfig(vocab_size=tokenizer.vocab_size, max_seq_len=MAX_LENGTH)
    model = TinyTransformer(cfg)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model = model.to(device)

# AMP (GradScaler) is CUDA-only; autocast alone works on MPS but we keep
# things simple and disable AMP on non-CUDA devices.
use_amp = device.type == "cuda"
# PyTorch >= 2.3: torch.amp.GradScaler("cuda")
# PyTorch <  2.3: torch.cuda.amp.GradScaler()
scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

full_dataset = TextDataset(texts, tokenizer, MAX_LENGTH)
val_size     = max(1, int(VAL_FRACTION * len(full_dataset)))
train_set, val_set = random_split(full_dataset, [len(full_dataset) - val_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)

optimizer    = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
# Use ceil so that a partial last micro-batch still counts as one optimiser step.
total_opt_steps  = math.ceil(len(train_loader) / GRAD_ACCUMULATION_STEPS) * NUM_EPOCHS
warmup_steps     = int(WARMUP_RATIO * total_opt_steps)
scheduler        = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate(loader: DataLoader) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = input_ids.clone()
            labels[attention_mask == 0] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
    return total_loss / len(loader)

# ── Training ───────────────────────────────────────────────────────────────────
# wandb.init(project="llm-training", config={...})  # uncomment for W&B

best_val_loss = float("inf")

for epoch in range(NUM_EPOCHS):
    model.train()
    optimizer.zero_grad()           # clear at the start of each epoch
    running_loss = 0.0

    pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}", leave=False)

    for step, batch in pbar:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = input_ids.clone()
        labels[attention_mask == 0] = -100

        # ── Forward with AMP ──────────────────────────────────────────────────
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            # Divide by N so that the accumulated gradient equals the mean
            # over the full effective batch, not N times too large.
            loss = outputs.loss / GRAD_ACCUMULATION_STEPS

        # scaler.scale() multiplies by a large factor before .backward() to
        # prevent float16 underflow in the gradients.
        scaler.scale(loss).backward()

        # ── Optimiser step every N micro-batches ──────────────────────────────
        if (step + 1) % GRAD_ACCUMULATION_STEPS == 0:
            # Unscale before clipping so the threshold is in the original scale.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)      # skips the step if gradients are inf/nan
            scaler.update()             # adjusts the scale factor for next time
            scheduler.step()
            optimizer.zero_grad()

        running_loss += loss.item() * GRAD_ACCUMULATION_STEPS   # undo the division
        pbar.set_postfix(
            loss=f"{running_loss / (step + 1):.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
        )

    # ── Flush remaining accumulated gradients at end of epoch ─────────────────
    # When len(train_loader) is not a multiple of GRAD_ACCUMULATION_STEPS, the
    # last few micro-batches would otherwise never trigger an optimiser step.
    if (step + 1) % GRAD_ACCUMULATION_STEPS != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

    val_loss = evaluate(val_loader)
    avg_train = running_loss / len(train_loader)
    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS}  |  "
        f"train = {avg_train:.4f}  val = {val_loss:.4f}  "
        f"lr = {scheduler.get_last_lr()[0]:.2e}"
    )
    # wandb.log({"train_loss": avg_train, "val_loss": val_loss})

    # ── Full checkpoint ────────────────────────────────────────────────────────
    # Saving optimizer + scheduler state lets you resume training exactly.
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            "epoch":     epoch + 1,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict(),
            "val_loss":  val_loss,
        }, f"{SAVE_PATH}.pt")
        print(f"    Checkpoint saved  (val = {val_loss:.4f})")

print("\nDone.")
