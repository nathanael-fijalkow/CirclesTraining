"""
Training Loop v2 — Dataset & DataLoader
========================================
New in this version:
  - A custom Dataset class  : encapsulates tokenisation and storage
  - DataLoader              : handles batching, shuffling, and (optionally)
                              parallel data loading with num_workers
  - Padding + label masking : sequences are padded to a fixed length so they
                              can be stacked into a batch; padding positions are
                              set to -100 in the labels so cross-entropy ignores
                              them (only real tokens contribute to the loss)

Why this matters:
  Processing one sentence at a time (v1) is slow and doesn't scale.
  Batching lets the GPU process many examples in parallel, dramatically
  improving throughput.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tiny_model import TinyTransformer, TinyConfig
from data import load_texts

# ── Hyperparameters ────────────────────────────────────────────────────────────
USE_HANDWRITTEN_MODEL = True   # ← set to False to use a HuggingFace model instead
MODEL_NAME    = "gpt2"         # only used when USE_HANDWRITTEN_MODEL = False
LEARNING_RATE = 5e-5
NUM_EPOCHS    = 3
BATCH_SIZE    = 2      # number of examples processed together
MAX_LENGTH    = 64     # truncate / pad all sequences to this many tokens

# ── Data ───────────────────────────────────────────────────────────────────────
texts = load_texts()

# ── Dataset ────────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    """Tokenises a list of strings and stores fixed-length tensors."""

    def __init__(self, texts: list[str], tokenizer, max_length: int):
        self.samples = []
        for text in texts:
            enc = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding="max_length",   # pad short sequences to max_length
                return_tensors="pt",
            )
            self.samples.append({
                "input_ids":      enc["input_ids"].squeeze(0),       # (max_length,)
                "attention_mask": enc["attention_mask"].squeeze(0),  # 1 = real, 0 = pad
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# ── Tokenizer ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no dedicated pad token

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

# ── DataLoader ─────────────────────────────────────────────────────────────────
dataset    = TextDataset(texts, tokenizer, MAX_LENGTH)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
# Add  num_workers=4  to load data in parallel when your dataset is large.

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ── Training loop ──────────────────────────────────────────────────────────────
model.train()

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0.0

    for batch in dataloader:
        input_ids      = batch["input_ids"].to(device)       # (B, L)
        attention_mask = batch["attention_mask"].to(device)  # (B, L)

        # Build labels: copy input_ids but replace every padding position with
        # -100.  PyTorch's cross-entropy loss skips index -100 by default, so
        # padding tokens never contribute to the gradient.
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}  |  loss = {avg_loss:.4f}")

print("\nDone.")
