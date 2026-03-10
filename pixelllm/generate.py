"""PixelLLM — Sprite Generation / Inference

Autoregressive sampling with temperature, top-k filtering, and KV-cache.
Supports:
  - Full generation from conditioning tokens
  - Partial completion (breeding / corruption)
  - Deterministic seeded generation
  - Batch generation
"""

import math
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from .config import (
    VOCAB_SIZE, NUM_PALETTE_COLORS, NUM_PIXELS, SPRITE_SIZE, PREFIX_LEN,
    TOK_BOS, TOK_EOS, TOK_MASK, TOK_ZONE_0, TOK_CAT_0,
)
from .model import PixelLLM


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out logits below the top-k values."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, k, dim=-1)
    min_val = values[:, -1].unsqueeze(-1)
    return torch.where(logits >= min_val, logits, torch.full_like(logits, float('-inf')))


@torch.no_grad()
def generate_sprite(
    model: PixelLLM,
    zone: int,
    category: int,
    temperature: float = 0.5,
    top_k: int = 16,
    seed: int | None = None,
    device: str = 'cpu',
    callback=None,
) -> np.ndarray:
    """Generate a single sprite.

    Args:
        model: Trained PixelLLM model.
        zone: Zone index (0-5).
        category: Category index (0-5).
        temperature: Sampling temperature. Higher = more random.
        top_k: Top-k filtering. 0 = disabled.
        seed: RNG seed for reproducibility. None = random.
        device: 'cpu' or 'cuda'.
        callback: Optional fn(pixel_index, color_index) called per pixel.

    Returns:
        SPRITE_SIZE x SPRITE_SIZE numpy array of color indices (0-63).
    """
    model.eval()

    if seed is not None:
        torch.manual_seed(seed)

    # Build prefix
    prefix = torch.tensor([[TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + category]],
                          dtype=torch.long, device=device)

    # Forward prefix to prime KV cache
    logits, kv_cache = model(prefix)

    pixels = []
    for i in range(NUM_PIXELS):
        # Get logits for next token
        next_logits = logits[:, -1, :]  # (1, vocab)

        # Mask special tokens — only allow palette colors
        mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device=device)
        mask[:NUM_PALETTE_COLORS] = False
        next_logits[:, mask] = float('-inf')

        # Temperature scaling
        if temperature > 0:
            next_logits = next_logits / temperature
        else:
            # Greedy
            pass

        # Top-k filtering
        next_logits = top_k_filter(next_logits, top_k)

        # Sample
        probs = F.softmax(next_logits, dim=-1)
        if temperature > 0:
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = next_logits.argmax(dim=-1, keepdim=True)

        color_idx = next_token.item()
        pixels.append(color_idx)

        if callback:
            callback(i, color_idx)

        # Feed token back with KV cache
        logits, kv_cache = model(next_token, kv_cache=kv_cache)

    grid = np.array(pixels, dtype=np.uint8).reshape(SPRITE_SIZE, SPRITE_SIZE)
    return grid


@torch.no_grad()
def generate_batch(
    model: PixelLLM,
    zones: list[int],
    categories: list[int],
    temperature: float = 0.5,
    top_k: int = 16,
    seeds: list[int] | None = None,
    device: str = 'cpu',
) -> list[np.ndarray]:
    """Generate a batch of sprites in parallel.

    Args:
        zones: List of zone indices, one per sprite.
        categories: List of category indices.
        temperature: Sampling temperature.
        top_k: Top-k filtering.
        seeds: Optional list of seeds (sets initial RNG state for batch).
        device: Device.

    Returns:
        List of SPRITE_SIZE x SPRITE_SIZE numpy arrays.
    """
    model.eval()
    B = len(zones)

    if seeds is not None and len(seeds) > 0:
        torch.manual_seed(seeds[0])

    # Build prefix batch
    prefix = torch.zeros(B, PREFIX_LEN, dtype=torch.long, device=device)
    for i in range(B):
        prefix[i, 0] = TOK_BOS
        prefix[i, 1] = TOK_ZONE_0 + zones[i]
        prefix[i, 2] = TOK_CAT_0 + categories[i]

    logits, kv_cache = model(prefix)

    all_pixels = torch.zeros(B, NUM_PIXELS, dtype=torch.long, device=device)

    for pixel_idx in range(NUM_PIXELS):
        next_logits = logits[:, -1, :]  # (B, vocab)

        # Mask special tokens
        mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device=device)
        mask[:NUM_PALETTE_COLORS] = False
        next_logits[:, mask] = float('-inf')

        if temperature > 0:
            next_logits = next_logits / temperature

        next_logits = top_k_filter(next_logits, top_k)
        probs = F.softmax(next_logits, dim=-1)

        if temperature > 0:
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = next_logits.argmax(dim=-1, keepdim=True)

        all_pixels[:, pixel_idx] = next_token.squeeze(-1)
        logits, kv_cache = model(next_token, kv_cache=kv_cache)

    grids = []
    for i in range(B):
        grid = all_pixels[i].cpu().numpy().astype(np.uint8).reshape(SPRITE_SIZE, SPRITE_SIZE)
        grids.append(grid)

    return grids


@torch.no_grad()
def partial_complete(
    model: PixelLLM,
    base_sprite: np.ndarray,
    mask_positions: list[int],
    zone: int,
    category: int,
    temperature: float = 0.5,
    top_k: int = 16,
    device: str = 'cpu',
) -> np.ndarray:
    """Complete a partially masked sprite (for breeding / corruption).

    Args:
        base_sprite: SPRITE_SIZE x SPRITE_SIZE array of color indices.
        mask_positions: List of flat pixel indices to regenerate.
        zone: Zone for conditioning.
        category: Category.
        temperature: Sampling temperature for masked positions.
        top_k: Top-k filtering.
        device: Device.

    Returns:
        Completed SPRITE_SIZE x SPRITE_SIZE array.
    """
    model.eval()
    mask_set = set(mask_positions)

    prefix = torch.tensor([[TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + category]],
                          dtype=torch.long, device=device)
    logits, kv_cache = model(prefix)

    result = base_sprite.flatten().copy()

    for i in range(NUM_PIXELS):
        if i in mask_set:
            # Sample from model
            next_logits = logits[:, -1, :]
            mask_tok = torch.ones(VOCAB_SIZE, dtype=torch.bool, device=device)
            mask_tok[:NUM_PALETTE_COLORS] = False
            next_logits[:, mask_tok] = float('-inf')

            if temperature > 0:
                next_logits = next_logits / temperature
            next_logits = top_k_filter(next_logits, top_k)
            probs = F.softmax(next_logits, dim=-1)

            if temperature > 0:
                token = torch.multinomial(probs, num_samples=1)
            else:
                token = next_logits.argmax(dim=-1, keepdim=True)

            result[i] = token.item()
        else:
            # Feed the known pixel
            token = torch.tensor([[result[i]]], dtype=torch.long, device=device)

        logits, kv_cache = model(token if i in mask_set else
                                  torch.tensor([[result[i]]], dtype=torch.long, device=device),
                                  kv_cache=kv_cache)

    return result.reshape(SPRITE_SIZE, SPRITE_SIZE)


def breed_sprites(
    model: PixelLLM,
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    zone: int,
    category: int,
    mask_fraction: float = 0.4,
    temperature: float = 0.5,
    seed: int | None = None,
    device: str = 'cpu',
) -> np.ndarray:
    """Breed two sprites by masking part of parent A and completing with B's palette influence.

    Args:
        parent_a: First parent sprite.
        parent_b: Second parent sprite — used for palette influence.
        zone: Zone.
        category: Category.
        mask_fraction: Fraction of pixels to mask (0.3-0.5 recommended).
        temperature: Sampling temperature.
        seed: RNG seed.
        device: Device.

    Returns:
        Offspring sprite.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    n_mask = int(NUM_PIXELS * mask_fraction)
    mask_positions = rng.choice(NUM_PIXELS, size=n_mask, replace=False).tolist()

    # Start from parent A, but swap palette at masked positions to bias toward B
    base = parent_a.flatten().copy()
    b_flat = parent_b.flatten()

    # At masked positions, seed with parent B's colors (model will refine)
    for pos in mask_positions:
        base[pos] = b_flat[pos]

    base = base.reshape(SPRITE_SIZE, SPRITE_SIZE)

    if seed is not None:
        torch.manual_seed(seed)

    return partial_complete(model, base, mask_positions, zone, category,
                           temperature=temperature, device=device)


@torch.no_grad()
def generate_composite_2x2(
    model: PixelLLM,
    zone: int,
    category: int,
    temperature: float = 0.5,
    top_k: int = 16,
    seed: int | None = None,
    device: str = 'cpu',
    edge_width: int = 2,
) -> list[np.ndarray]:
    """Generate a 2x2 composite (4 tiles) with edge-seeded coherence.

    Layout:  [0][1]
             [2][3]

    Tile 0 is generated freely. Tiles 1, 2, 3 have their shared edges
    seeded from neighbors, then completed via partial_complete().

    Returns:
        List of 4 numpy arrays (SPRITE_SIZE x SPRITE_SIZE each), in order [TL, TR, BL, BR].
    """
    S = SPRITE_SIZE

    # Tile 0: generate freely
    tile0 = generate_sprite(model, zone, category, temperature=temperature,
                            top_k=top_k, seed=seed, device=device)

    # Tile 1 (top-right): left edge_width cols seeded from tile 0's right edge_width cols
    base1 = np.zeros((S, S), dtype=np.uint8)
    base1[:, :edge_width] = tile0[:, -edge_width:]
    mask1 = []
    for r in range(S):
        for c in range(edge_width, S):
            mask1.append(r * S + c)
    seed1 = (seed + 1) if seed is not None else None
    if seed1 is not None:
        torch.manual_seed(seed1)
    tile1 = partial_complete(model, base1, mask1, zone, category,
                             temperature=temperature, top_k=top_k, device=device)

    # Tile 2 (bottom-left): top edge_width rows seeded from tile 0's bottom edge_width rows
    base2 = np.zeros((S, S), dtype=np.uint8)
    base2[:edge_width, :] = tile0[-edge_width:, :]
    mask2 = []
    for r in range(edge_width, S):
        for c in range(S):
            mask2.append(r * S + c)
    seed2 = (seed + 2) if seed is not None else None
    if seed2 is not None:
        torch.manual_seed(seed2)
    tile2 = partial_complete(model, base2, mask2, zone, category,
                             temperature=temperature, top_k=top_k, device=device)

    # Tile 3 (bottom-right): left cols from tile 2, top rows from tile 1
    base3 = np.zeros((S, S), dtype=np.uint8)
    base3[:, :edge_width] = tile2[:, -edge_width:]  # left edge from tile 2's right
    base3[:edge_width, :] = tile1[-edge_width:, :]  # top edge from tile 1's bottom
    mask3 = []
    for r in range(S):
        for c in range(S):
            is_seeded = (c < edge_width) or (r < edge_width)
            if not is_seeded:
                mask3.append(r * S + c)
    seed3 = (seed + 3) if seed is not None else None
    if seed3 is not None:
        torch.manual_seed(seed3)
    tile3 = partial_complete(model, base3, mask3, zone, category,
                             temperature=temperature, top_k=top_k, device=device)

    return [tile0, tile1, tile2, tile3]


def sprite_to_code(zone: int, category: int, temperature: float, seed: int) -> str:
    """Encode generation parameters as a shareable sprite code."""
    temp_int = int(temperature * 100)
    return f"Z{zone}-C{category}-T{temp_int:03d}-S{seed}"


def code_to_params(code: str) -> dict:
    """Decode a sprite code to generation parameters."""
    parts = code.split('-')
    return {
        'zone': int(parts[0][1:]),
        'category': int(parts[1][1:]),
        'temperature': int(parts[2][1:]) / 100.0,
        'seed': int(parts[3][1:]),
    }


if __name__ == '__main__':
    # Quick test with untrained model
    model = PixelLLM()
    print(f"Model params: {model.count_parameters():,}")

    # Generate single sprite
    print("\nGenerating sprite (untrained model — will be random)...")
    sprite = generate_sprite(model, zone=0, category=0, temperature=0.8, seed=42)
    print(f"Sprite shape: {sprite.shape}")
    print(f"Unique colors: {len(np.unique(sprite))}")
    print(f"Non-zero pixels: {np.count_nonzero(sprite)}/{NUM_PIXELS}")

    # Generate batch
    print("\nBatch generation...")
    zones_list = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    cats_list =  [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    sprites = generate_batch(model, zones=zones_list, categories=cats_list,
                            temperature=0.7, seeds=[100])
    print(f"Generated {len(sprites)} sprites")

    # Sprite code
    code = sprite_to_code(1, 2, 0.65, 48291)
    print(f"\nSprite code: {code}")
    params = code_to_params(code)
    print(f"Decoded: {params}")
