# PixelLLM

## Overview

PixelLLM is a ~2.9M parameter autoregressive transformer that generates 32x32 palette-indexed pixel art sprites. It generates sprites pixel-by-pixel, conditioned on zone and category tokens.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Test imports
python -c "from pixelllm import PixelLLM, SPRITE_SIZE; print(f'OK: {SPRITE_SIZE}x{SPRITE_SIZE}')"

# Train on synthetic data (CPU, for testing)
python -m pixelllm.train --synthetic --epochs 5 --device cpu

# Generate sprites (needs a trained checkpoint)
python -m pixelllm.generate

# Run the web viewer
cd viewer && npm install && npx vite
```

## Architecture

- **Model**: `pixelllm/model.py` — Transformer decoder with 2D sinusoidal positional encoding
- **Config**: `pixelllm/config.py` — All constants centralized here
- **Dataset**: `pixelllm/dataset.py` — Loads .bin sprite files with augmentation
- **Training**: `pixelllm/train.py` — AdamW + cosine LR + resumable checkpoints
- **Generation**: `pixelllm/generate.py` — KV-cache inference, breeding, sprite codes
- **Shading**: `pixelllm/shade.py` — Post-process lighting (AO, directional, edge)
- **Export**: `pixelllm/export_onnx.py` — ONNX export for web deployment

## Token Vocabulary (80 tokens)

- 0-63: Palette color indices
- 64: PAD
- 65: BOS (start of sprite)
- 66: EOS (end of sprite)
- 67: MASK (for partial completion)
- 68-73: Zone tokens (ZONE_0 through ZONE_5)
- 74-79: Category tokens (CAT_0 through CAT_5)

## Sequence Format

```
Input:  [BOS, ZONE_X, CAT_Y, pixel_0, pixel_1, ..., pixel_1023]
Target: [-100, -100,  pixel_0, pixel_1, ..., pixel_1023, EOS]
```

## Data Pipeline

- `data/sources/synthetic.py` — Procedural sprite generator (30K+ sprites)
- `data/sources/source_images.py` — Wikimedia Commons downloader + palette quantizer
- `data/sources/collect_sprites.py` — Sprite sheet extraction from OpenGameArt
- `data/palettes/default.json` — 64-color master palette with zone assignments

## Key Constants (from config.py)

- SPRITE_SIZE = 32, NUM_PIXELS = 1024
- VOCAB_SIZE = 80, MAX_SEQ_LEN = 1028
- D_MODEL = 192, N_HEADS = 6, N_LAYERS = 6

## Training Notes

- Best results: batch_size=32, grad_accum=2, fp16, ~50 epochs
- Temperature sweet spot: 0.85-1.0 for generation
- Checkpoints saved atomically (latest.pt for resume, best_model.pt)
- Mid-epoch resume supported via checkpoint format v2
