"""PixelLLM — Model Architecture

~2.9M parameter autoregressive transformer for 32x32 pixel art sprite generation.
Generates sprites pixel-by-pixel conditioned on zone and category tokens.

Architecture:
  - Token embedding (80 vocab -> 192 dim)
  - 2D sinusoidal positional encoding (row + col)
  - Transformer decoder (6 layers, 6 heads, dim=192, FFN=768)
  - Causal attention mask
  - Output head -> softmax over 80 tokens
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    NUM_PALETTE_COLORS, VOCAB_SIZE, NUM_ZONES, NUM_CATEGORIES,
    SPRITE_SIZE, NUM_PIXELS, PREFIX_LEN, MAX_SEQ_LEN,
    D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT,
    TOK_PAD, TOK_BOS, TOK_EOS, TOK_MASK, TOK_ZONE_0, TOK_CAT_0,
)


def sinusoidal_encoding_2d(seq_len: int, d_model: int) -> torch.Tensor:
    """2D sinusoidal positional encoding for pixel positions.

    For the prefix tokens (positions 0..PREFIX_LEN-1), uses standard 1D encoding.
    For pixel tokens, splits encoding into row and col components.
    """
    pe = torch.zeros(seq_len, d_model)
    half_d = d_model // 2

    for pos in range(seq_len):
        if pos < PREFIX_LEN:
            # Standard 1D sinusoidal for prefix tokens
            for i in range(d_model):
                denom = 10000.0 ** (2 * (i // 2) / d_model)
                if i % 2 == 0:
                    pe[pos, i] = math.sin(pos / denom)
                else:
                    pe[pos, i] = math.cos(pos / denom)
        else:
            # 2D encoding for pixel positions
            pixel_idx = pos - PREFIX_LEN
            row = pixel_idx // SPRITE_SIZE
            col = pixel_idx % SPRITE_SIZE

            for i in range(half_d):
                denom = 10000.0 ** (2 * (i // 2) / half_d)
                if i % 2 == 0:
                    pe[pos, i] = math.sin(row / denom)
                else:
                    pe[pos, i] = math.cos(row / denom)

            for i in range(half_d):
                denom = 10000.0 ** (2 * (i // 2) / half_d)
                if i % 2 == 0:
                    pe[pos, half_d + i] = math.sin(col / denom)
                else:
                    pe[pos, half_d + i] = math.cos(col / denom)

    return pe


class PixelLLM(nn.Module):
    """Autoregressive transformer for pixel art sprite generation."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        d_ff: int = D_FF,
        max_seq_len: int = MAX_SEQ_LEN,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size

        # Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # 2D positional encoding (fixed sinusoidal)
        pe = sinusoidal_encoding_2d(max_seq_len, d_model)
        self.register_buffer('pos_encoding', pe.unsqueeze(0))  # (1, max_seq, d_model)

        # Transformer decoder layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share token embedding weights with output head
        self.head.weight = self.token_emb.weight

        self.drop = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        tokens: torch.Tensor,          # (batch, seq_len) int64
        kv_cache: list | None = None,   # list of (k, v) per layer, or None
    ) -> tuple[torch.Tensor, list | None]:
        """Forward pass.

        Args:
            tokens: Input token indices. Shape (B, T).
            kv_cache: Optional KV cache for autoregressive generation.
                      If provided, only the last token is processed.

        Returns:
            logits: Shape (B, T, vocab_size) or (B, 1, vocab_size) with cache.
            new_kv_cache: Updated cache, or None if not using cache.
        """
        B, T = tokens.shape

        if kv_cache is not None:
            # Incremental decoding: only process the last token
            assert T == 1, "With KV cache, pass one token at a time"
            cache_len = kv_cache[0][0].shape[2]  # cached sequence length
            pos_start = cache_len
            x = self.token_emb(tokens) * math.sqrt(self.d_model)
            x = x + self.pos_encoding[:, pos_start:pos_start + 1, :]
            x = self.drop(x)

            new_cache = []
            for i, layer in enumerate(self.layers):
                x, new_kv = layer(x, kv_cache=kv_cache[i])
                new_cache.append(new_kv)

            x = self.ln_f(x)
            logits = self.head(x)
            return logits, new_cache
        else:
            # Full sequence forward pass
            x = self.token_emb(tokens) * math.sqrt(self.d_model)
            x = x + self.pos_encoding[:, :T, :]
            x = self.drop(x)

            new_cache = []
            for layer in self.layers:
                x, new_kv = layer(x, kv_cache=None)
                new_cache.append(new_kv)

            x = self.ln_f(x)
            logits = self.head(x)
            return logits, new_cache

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, kv_cache=None):
        # Pre-norm architecture
        h, new_kv = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + h
        x = x + self.ff(self.ln2(x))
        return x, new_kv


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, kv_cache=None):
        B, T, C = x.shape

        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, nh, T, hd)
        q, k, v = qkv.unbind(0)  # each: (B, nh, T, hd)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)

        new_kv = (k, v)

        # Scaled dot-product attention with causal mask
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale

        # Causal mask: q can only attend to k positions <= its own
        K = k.shape[2]
        if T > 1:
            causal_mask = torch.triu(
                torch.ones(T, K, device=x.device, dtype=torch.bool), diagonal=K - T + 1
            )
            attn = attn.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        out = self.proj_drop(self.proj(out))
        return out, new_kv


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == '__main__':
    model = PixelLLM()
    print(f"PixelLLM parameters: {model.count_parameters():,}")
    print(f"  d_model={D_MODEL}, n_heads={N_HEADS}, n_layers={N_LAYERS}, d_ff={D_FF}")
    print(f"  vocab={VOCAB_SIZE}, max_seq={MAX_SEQ_LEN}")

    # Test forward pass
    batch = torch.randint(0, VOCAB_SIZE, (4, 20))
    logits, cache = model(batch)
    print(f"  Forward: input {batch.shape} -> logits {logits.shape}")

    # Test cached generation
    prefix = torch.randint(0, VOCAB_SIZE, (2, 3))
    logits, cache = model(prefix)
    next_tok = torch.randint(0, VOCAB_SIZE, (2, 1))
    logits2, cache2 = model(next_tok, kv_cache=cache)
    print(f"  Cached:  prefix {prefix.shape} -> cache, then {next_tok.shape} -> logits {logits2.shape}")
