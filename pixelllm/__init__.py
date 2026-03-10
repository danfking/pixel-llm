"""PixelLLM — Autoregressive transformer for pixel art sprite generation."""

from .config import (
    SPRITE_SIZE, NUM_PALETTE_COLORS, NUM_ZONES, NUM_CATEGORIES,
    NUM_PIXELS, PREFIX_LEN, MAX_SEQ_LEN, VOCAB_SIZE,
    TOK_PAD, TOK_BOS, TOK_EOS, TOK_MASK, TOK_ZONE_0, TOK_CAT_0,
    D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT,
)
from .model import PixelLLM
