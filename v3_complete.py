"""
Training Loop v3 — Complete Loop
==================================
New in this version:
  - Train / validation split  : measure generalisation, not just training loss
  - LR scheduler (cosine)     : learning rate warms up then decays smoothly,
                                preventing late-training instability
  - Gradient clipping         : caps the gradient norm so a single bad batch
                                cannot cause an exploding update
  - Evaluation loop           : runs without gradient tracking (faster, no VRAM)
  - Best-model checkpointing  : saves only when validation loss improves

Why each addition matters:
  Without a val split you cannot detect overfitting.
  Without a scheduler the LR is either too high (diverges) or too low (slow).
  Without gradient clipping transformers can diverge on long sequences.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from tiny_model import TinyTransformer, TinyConfig
from data import load_texts

# ── Hyperparameters ────────────────────────────────────────────────────────────
USE_HANDWRITTEN_MODEL = True   # ← set to False to use a HuggingFace model instead
MODEL_NAME    = "gpt2"         # only used when USE_HANDWRITTEN_MODEL = False
LEARNING_RATE = 5e-5
NUM_EPOCHS    = 5
BATCH_SIZE    = 2
MAX_LENGTH    = 64
WARMUP_RATIO  = 0.1    # fraction of total training steps used for LR warmup
GRAD_CLIP     = 1.0    # maximum allowed gradient norm (L2)
VAL_FRACTION  = 0.2    # fraction of data held out for validation
SAVE_PATH     = "./checkpoint_v3"

# ── Data ───────────────────────────────────────────────────────────────────────
texts = load_texts()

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

# ── Tokenizer ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# ── Model ─────────────────────────────────────────────────────────────────────
if USE_HANDWRITTEN_MODEL:
    cfg   = TinyConfig(vocab_size=tokenizer.vocab_size, max_seq_len=MAX_LENGTH)
    model = TinyTransformer(cfg)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model = model.to(device)

# ── Data splits & loaders ──────────────────────────────────────────────────────
full_dataset = TextDataset(texts, tokenizer, MAX_LENGTH)
val_size     = max(1, int(VAL_FRACTION * len(full_dataset)))
train_size   = len(full_dataset) - val_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)

# ── Optimizer & LR scheduler ───────────────────────────────────────────────────
optimizer    = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps  = len(train_loader) * NUM_EPOCHS
warmup_steps = int(WARMUP_RATIO * total_steps)

# Cosine schedule: LR rises linearly during warmup, then decays like a cosine.
scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

# ── Helper: one pass over a DataLoader ────────────────────────────────────────
def run_epoch(loader: DataLoader, *, train: bool) -> float:
    """Run one epoch.  Returns the average loss over all batches."""
    model.train() if train else model.eval()
    total_loss = 0.0

    # torch.no_grad() skips gradient tracking → less VRAM, faster eval.
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = input_ids.clone()
            labels[attention_mask == 0] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss    = outputs.loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                # Clip gradients: if the norm exceeds GRAD_CLIP, scale them down.
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()

    return total_loss / len(loader)

# ── Training ───────────────────────────────────────────────────────────────────
best_val_loss = float("inf")

for epoch in range(NUM_EPOCHS):
    train_loss = run_epoch(train_loader, train=True)
    val_loss   = run_epoch(val_loader,   train=False)
    lr_now     = scheduler.get_last_lr()[0]

    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS}  |  "
        f"train = {train_loss:.4f}  val = {val_loss:.4f}  lr = {lr_now:.2e}"
    )

    # Save only when validation loss reaches a new minimum.
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        if USE_HANDWRITTEN_MODEL:
            # TinyTransformer is a plain nn.Module → use torch.save.
            torch.save(model.state_dict(), f"{SAVE_PATH}.pt")
        else:
            model.save_pretrained(SAVE_PATH)
            tokenizer.save_pretrained(SAVE_PATH)
        print(f"    New best  —  checkpoint saved to '{SAVE_PATH}'")

print("\nDone.")
