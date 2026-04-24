# Training Loop

A sequence of five self-contained training scripts illustrating how a
professional PyTorch training loop is built up step by step, from the bare
minimum to the full production stack. All scripts train a causal language
model on the tiny-shakespeare dataset.

## Files

### Training scripts

| Script | What it introduces |
|---|---|
| `v1_bare.py` | Minimal loop: forward pass, loss, backward, optimizer step |
| `v2_dataloader.py` | `Dataset` and `DataLoader`, batching, padding, label masking |
| `v3_complete.py` | Train/val split, cosine LR scheduler, gradient clipping, checkpointing |
| `v4_advanced.py` | Automatic mixed precision, gradient accumulation, tqdm progress bar |
| `v5_ultimate.py` | HuggingFace `SFTTrainer` (TRL), LoRA and 4-bit stubs, wandb logging |

### Support modules

`tiny_model.py` — a handwritten causal transformer (~4 M parameters) that
can be used in place of a HuggingFace model in v1–v4 by setting
`USE_HANDWRITTEN_MODEL = True` at the top of each script. It starts up in
under a second with no download, which is useful for fast iteration.

`data.py` — downloads tiny-shakespeare on first run and returns it as a
list of fixed-size text chunks shared by all scripts.

## Setup

```
pip install -r requirements.txt
```

## Running

Each script is self-contained and can be run directly:

```
python v1_bare.py
python v2_dataloader.py
python v3_complete.py
python v4_advanced.py
python v5_ultimate.py
```

v5 requires a HuggingFace model (GPT-2 by default) and the TRL, datasets,
and peft packages. wandb logging is opt-in via `report_to="wandb"` in the
config.

## Model choice

Every script defaults to GPT-2 (124 M parameters, ~500 MB download on first
run). For faster iteration without any download, set
`USE_HANDWRITTEN_MODEL = True` in v1–v4. For v5 with a larger model, replace
`MODEL_NAME` with any causal LM available on the HuggingFace Hub, for
example `Qwen/Qwen2.5-0.5B` or `HuggingFaceTB/SmolLM2-135M`.
