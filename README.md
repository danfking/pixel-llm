# PixelLLM

A ~2.9M parameter autoregressive transformer that generates 32x32 pixel art sprites.

PixelLLM generates sprites pixel-by-pixel using a causal transformer decoder, conditioned on zone and category tokens. It works with a fixed 64-color palette and produces palette-indexed output — no RGB interpolation needed.

## Features

- **Autoregressive generation** with KV-cache for efficient inference
- **Conditional generation** via zone (0-5) and category (0-5) tokens
- **Sprite breeding** — crossover two parent sprites through partial completion
- **Post-process shading** — directional lighting, AO, edge darkening
- **ONNX export** for browser deployment via ONNX Runtime Web
- **Web viewer** — Three.js-based 3D sprite viewer with ONNX inference
- **Resumable training** with mid-epoch checkpointing

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Train on synthetic data (CPU)
python -m pixelllm.train --synthetic --epochs 10 --device cpu

# Train on real data (GPU recommended)
python -m pixelllm.train --data-dir data/processed --epochs 50 --fp16 --device cuda

# Generate sprites
python -m pixelllm.generate

# Export to ONNX
python -m pixelllm.export_onnx checkpoints/best_model.pt

# Evaluate quality
python eval/metrics.py checkpoints/best_model.pt
```

## Data Pipeline

### Synthetic Data
```bash
python data/sources/synthetic.py --count 30000
```

### Real Images (from Wikimedia Commons)
```bash
python data/sources/source_images.py --target 200 --preview
```

### Local Images
```bash
python data/sources/source_images.py --local-dir path/to/images --preview
```

### Sprite Sheets
```bash
python data/sources/collect_sprites.py
```

## Architecture

```
Token Embedding (80 → 192) → 2D Positional Encoding → 6× Transformer Blocks → LayerNorm → Output Head
```

Each transformer block: Pre-LayerNorm → Causal Self-Attention (6 heads) → Pre-LayerNorm → FFN (768)

Weight tying between token embedding and output head.

## Web Viewer

```bash
cd viewer
npm install
npx vite
```

## License

MIT
