# PixelLLM Architecture

## Model Design

PixelLLM is an autoregressive transformer decoder that generates pixel art sprites token-by-token. Each token represents a palette color index (0-63), with special tokens for conditioning and control.

### Token Vocabulary (80 tokens)

| Range | Purpose |
|-------|---------|
| 0-63 | Palette color indices |
| 64 | PAD |
| 65 | BOS (beginning of sprite) |
| 66 | EOS (end of sprite) |
| 67 | MASK (for partial completion) |
| 68-73 | Zone conditioning tokens |
| 74-79 | Category conditioning tokens |

### Sequence Format

A sprite is encoded as a flat sequence:

```
[BOS] [ZONE_X] [CAT_Y] [pixel_0] [pixel_1] ... [pixel_1023] [EOS]
```

Pixels are serialized in row-major order (left-to-right, top-to-bottom).

### Positional Encoding

Uses 2D sinusoidal encoding:
- **Prefix tokens** (BOS, ZONE, CAT): Standard 1D sinusoidal
- **Pixel tokens**: Split into row and column components, each using half the embedding dimension

This lets the model learn spatial relationships (adjacent pixels, symmetry).

### Architecture Details

- **Embedding**: 80 × 192 (weight-tied with output head)
- **Transformer blocks**: 6 layers, pre-norm (LayerNorm → Attention → LayerNorm → FFN)
- **Attention**: 6 heads, 32 dim/head, causal mask
- **FFN**: 192 → 768 → 192 (GELU activation)
- **Output**: LayerNorm → Linear(192 → 80)
- **Parameters**: ~2.9M

### KV-Cache

For autoregressive generation, the model supports KV-cache:
1. Forward the prefix (3 tokens) → get initial cache
2. For each pixel, forward 1 token + cache → get logits + updated cache
3. Sample from logits (temperature + top-k), feed back

This is O(n) per sprite instead of O(n²).

## Training

- **Optimizer**: AdamW (β1=0.9, β2=0.95, weight_decay=0.1)
- **LR Schedule**: Linear warmup (1000 steps) → cosine decay to 10% of peak
- **Mixed precision**: FP16 on CUDA
- **Gradient accumulation**: Configurable (effective batch = physical × accum_steps)
- **Checkpointing**: Atomic saves, mid-epoch resume (checkpoint format v2), rolling cleanup
- **Best run settings**: batch_size=32, grad_accum=2, fp16, ~50 epochs on a single RTX 4080 SUPER (about 30 hours)

## Configuration constants

Centralised in `pixelllm/config.py`:

- `SPRITE_SIZE = 32`, `NUM_PIXELS = 1024`
- `VOCAB_SIZE = 80`, `MAX_SEQ_LEN = 1028`
- `D_MODEL = 192`, `N_HEADS = 6`, `N_LAYERS = 6`

## Generation

### Temperature Sampling
- **t < 0.3**: Near-deterministic, low variety
- **t = 0.5**: Good balance for trained models
- **t = 0.85-1.0**: Creative, higher variety (recommended for 32x32)
- **t > 1.5**: Chaotic, may lose coherence

### Top-k Filtering
Default k=16 restricts sampling to top 16 palette colors at each position.

### Sprite Breeding
Two sprites can be "bred" by:
1. Taking parent A as base
2. Masking a fraction of pixels (40%)
3. Seeding masked positions with parent B's colors
4. Completing via partial_complete() with the model

## Post-Process Shading

The shade module applies lighting without leaving the palette:
1. **Build luminance ramps** — for each of 64 colors, find darker/lighter variants
2. **Directional light** — position relative to sprite centroid
3. **Ambient occlusion** — neighbor density (isolated pixels darken)
4. **Edge darkening** — shadow-facing edges darken more
5. **Height highlight** — interior pixels (far from edges) brighten

All shading stays within the 64-color palette by mapping to ramp entries.
