"""
Training Loop v1 — Bare Minimum
================================
The simplest possible training loop for a causal language model.
No abstractions: every single step is written out explicitly.

What happens at each step:
  1. Tokenise one sentence into a tensor of token IDs
  2. Run the model forward  →  it returns a cross-entropy loss automatically
  3. Backpropagate the loss to get gradients
  4. Update the weights with AdamW

"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tiny_model import TinyTransformer, TinyConfig
from data import load_texts

# ── Hyperparameters ────────────────────────────────────────────────────────────
USE_HANDWRITTEN_MODEL = True   # ← set to False to use a HuggingFace model instead
MODEL_NAME    = "gpt2"         # only used when USE_HANDWRITTEN_MODEL = False
LEARNING_RATE = 5e-5
NUM_EPOCHS    = 3

# ── Data ───────────────────────────────────────────────────────────────────────
texts = load_texts()

# ── Tokenizer ─────────────────────────────────────────────────────────────────
# We always use the GPT-2 tokenizer so the data pipeline is identical
# regardless of which model we train.
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# ── Model ─────────────────────────────────────────────────────────────────────
if USE_HANDWRITTEN_MODEL:
    # Instantiates in milliseconds — no download required.
    cfg   = TinyConfig(vocab_size=tokenizer.vocab_size)
    model = TinyTransformer(cfg)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)   # ~500 MB download

model = model.to(device)

# ── Optimizer ──────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ── Training loop ──────────────────────────────────────────────────────────────
model.train()

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0.0

    for text in texts:
        # Tokenise one sentence → shape (1, seq_len)
        input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)

        # Forward pass.
        # Passing labels=input_ids tells GPT-2 to compute the causal LM loss:
        # it shifts the sequence by one internally and computes cross-entropy
        # between each token and the next one.
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss    = outputs.loss

        # Backward pass
        optimizer.zero_grad()   # clear gradients accumulated from the last step
        loss.backward()         # compute new gradients via backpropagation
        optimizer.step()        # update every weight: w ← w - lr * grad

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(texts)
    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}  |  loss = {avg_loss:.4f}")

print("\nDone.")
