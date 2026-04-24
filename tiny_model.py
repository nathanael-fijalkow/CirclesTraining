"""
tiny_model.py — A handwritten causal transformer
=================================================
A minimal but complete causal language model written in pure PyTorch.
No HuggingFace weights needed — it initialises from scratch in milliseconds,
making it ideal for rapid iteration and debugging training loops.

Architecture (Transformer decoder, causal):
  Token embedding  +  positional embedding
  → N × (Causal Self-Attention  +  Feed-Forward)
  → Layer-Norm
  → Linear head  (embed_dim → vocab_size)

The forward() signature and return type deliberately mirror HuggingFace's
AutoModelForCausalLM so you can swap this model in without touching any
training loop code.

Usage:
    from tiny_model import TinyTransformer, TinyConfig
    cfg   = TinyConfig(vocab_size=tokenizer.vocab_size)
    model = TinyTransformer(cfg)
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Config ─────────────────────────────────────────────────────────────────────
@dataclass
class TinyConfig:
    vocab_size:  int   = 50_257   # GPT-2 tokenizer default
    max_seq_len: int   = 128
    embed_dim:   int   = 128      # width of every embedding / hidden vector
    num_heads:   int   = 4        # number of attention heads
    num_layers:  int   = 2        # number of transformer blocks
    ff_mult:     int   = 4        # feed-forward hidden dim = embed_dim × ff_mult
    dropout:     float = 0.1


# ── Output container (matches HuggingFace's interface) ─────────────────────────
@dataclass
class CausalLMOutput:
    loss:   torch.Tensor | None
    logits: torch.Tensor


# ── Building blocks ────────────────────────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (look-ahead) mask."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        assert cfg.embed_dim % cfg.num_heads == 0, \
            "embed_dim must be divisible by num_heads"

        self.num_heads = cfg.num_heads
        self.head_dim  = cfg.embed_dim // cfg.num_heads

        # Project inputs to queries, keys, and values in one matrix multiply.
        self.qkv  = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=False)
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, sequence length, embed_dim

        # Compute Q, K, V and split into heads.
        q, k, v = self.qkv(x).split(C, dim=-1)
        def to_heads(t):
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        # Scaled dot-product attention with a causal mask.
        # PyTorch's built-in version fuses these operations efficiently.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.drop.p if self.training else 0.0)

        # Re-assemble heads and project back to embed_dim.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with GELU activation."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        hidden = cfg.embed_dim * cfg.ff_mult
        self.net = nn.Sequential(
            nn.Linear(cfg.embed_dim, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, cfg.embed_dim, bias=False),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One layer: pre-norm self-attention + pre-norm feed-forward."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.attn  = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.embed_dim)
        self.ff    = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))   # residual connection around attention
        x = x + self.ff(self.norm2(x))     # residual connection around feed-forward
        return x


# ── Full model ─────────────────────────────────────────────────────────────────
class TinyTransformer(nn.Module):
    """
    A small causal transformer language model.

    Parameters match HuggingFace's AutoModelForCausalLM forward() so it
    can be used as a drop-in replacement in any training loop.
    """

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_emb   = nn.Embedding(cfg.max_seq_len, cfg.embed_dim)
        self.drop      = nn.Dropout(cfg.dropout)
        self.blocks    = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm      = nn.LayerNorm(cfg.embed_dim)
        self.head      = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)

        # Weight tying: share the token embedding matrix with the output projection.
        # This is a standard trick that improves perplexity and reduces parameters.
        self.head.weight = self.token_emb.weight

        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"TinyTransformer  |  {n_params:,} parameters  |  config: {cfg}")

    def _init_weights(self):
        """Initialise weights following GPT-2's scheme."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels:         torch.Tensor | None = None,
    ) -> CausalLMOutput:
        """
        Args:
            input_ids:      (B, T) long tensor of token IDs
            attention_mask: (B, T) float tensor, 1 = real token, 0 = padding
                            Unused internally (causal mask handles causality;
                            padding is handled via labels=-100) — kept for
                            API compatibility with HuggingFace.
            labels:         (B, T) long tensor; positions with value -100 are
                            ignored in the loss, exactly like HuggingFace.
        Returns:
            CausalLMOutput with .loss (if labels given) and .logits
        """
        B, T = input_ids.shape
        assert T <= self.cfg.max_seq_len, \
            f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}"

        # Build position indices [0, 1, …, T-1] for every item in the batch.
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)

        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x)   # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Shift: predict token t+1 from position t (causal LM objective).
            # logits[:, :-1] = predictions for positions 0 … T-2
            # labels[:, 1:]  = targets       for positions 1 … T-1
            shift_logits = logits[:, :-1].contiguous().view(-1, self.cfg.vocab_size)
            shift_labels = labels[:, 1:].contiguous().view(-1)
            # ignore_index=-100 automatically skips padding positions.
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        return CausalLMOutput(loss=loss, logits=logits)
