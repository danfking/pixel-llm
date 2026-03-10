# Pixel LLM — Status

## Current State: 32x32 Training Complete

The 32x32 PixelLLM v2 model has completed 50 epochs of training on 50K synthetic
reef sprites. Ready for ONNX export and viewer integration.

## Model Versions

### v2 — 32x32 (Active, Training Complete)
- **Sprite size**: 32x32 (1024 pixels)
- **Checkpoints**: `model/checkpoints/`
- **Final results**:
  - val_loss: **0.0476**, val_acc: **98.37%**
  - train_loss: 0.0527, train_acc: 98.17%
  - Best model saved at epoch 49/50
- **Training config**: batch_size=32, grad_accum=2 (effective 64), fp16, RTX 4080 SUPER
- **Training time**: ~30 hours across multiple pause/resume sessions

### v1 — 16x16 (Archived)
- **Sprite size**: 16x16 (256 pixels)
- **Checkpoints**: `model/checkpoints-16x16/`
- **Best val_loss**: 0.055 at epoch 82/200
- **Dataset**: 30K synthetic sprites, batch_size=256
- **Known issue**: Coral (Cat 2) generates blank sprites

## Architecture (Both Versions)

- **Model**: 2.7M parameter autoregressive transformer decoder
- **Vocab**: 80 tokens (64 palette colors + 16 special: BOS, EOS, MASK, PAD, 3 zone, 4 category)
- **Config**: 6 layers, 6 heads, d_model=192, FFN=768
- **v1 max_seq_len**: 260 (16x16 + 4 prefix tokens)
- **v2 max_seq_len**: 1028 (32x32 + 4 prefix tokens)
- **Positional encoding**: 2D sinusoidal (row + col components for spatial awareness)
- **Weight tying**: Token embedding shared with output head
- **Generation**: KV-cache for O(n) autoregressive sampling, temperature + top-k

## v2 Training Config

- **Dataset**: 50K synthetic sprites (reef organisms: coral, fish, invertebrate, predator)
- **Batch size**: 32 physical, 2x grad accumulation (effective 64), 1406 batches/epoch
- **Epochs**: 50
- **LR**: 3e-4 -> 3e-5 (cosine decay, 1000 step warmup)
- **FP16**: Yes (mixed precision)
- **GPU memory**: 10.7 GB peak (batch_size=64 requires 21 GB, exceeds 16 GB VRAM)
- **Checkpointing**: Rolling `latest.pt` every 50 optimizer steps (~2.5 min), epoch checkpoints every epoch
- **Resumable**: Mid-epoch resume via `latest.pt` (checkpoint format v2)

## Resumable Training

Training is pausable/resumable at fine granularity:

```bash
# Start training
/train-start

# Check progress
/train-status

# Pause (graceful kill, at most ~2.5 min lost)
/train-pause

# Resume from where we left off
/train-resume
```

Checkpoint format v2 saves: model, optimizer, GradScaler, epoch, epoch_step (batch position),
global_step, best_val_loss. Mid-epoch resume skips already-processed batches using per-epoch
seeded DataLoaders for deterministic batch ordering.

## File Map

```
model/
  train/
    model.py        # PixelLLM architecture (transformer, KV-cache, weight tying)
    dataset.py       # SpriteDataset + SyntheticSpriteDataset
    train.py         # Training loop (resumable, grad accum, step checkpoints)
    generate.py      # Inference (KV-cache), breeding, creature codes
    export_onnx.py   # ONNX export for web deployment
    source_images.py # Source image processing utilities
  eval/
    visualize.py     # PIL image grid + ASCII display
    metrics.py       # Diversity, symmetry, novelty scoring
  data/
    palettes/
      palettes.json  # 64-color master palette, zone + category defs
    processed/       # (gitignored) synthetic_sprites.bin
  checkpoints/       # 32x32 model checkpoints (latest.pt, best_model.pt, epoch checkpoints)
  checkpoints-16x16/ # Archived 16x16 model (best_model.pt at epoch 82)
  post-train-32x32.sh # ONNX export + sample generation after training
requirements.txt     # torch, numpy, onnx, onnxruntime, Pillow
```

## Next Steps

1. **ONNX export** — `bash post-train-32x32.sh` (exports best_model.pt to ONNX + generates sample sprites)
2. **Verify in viewer** — sprite-sheet.html + main viewer + evolve mode
3. **Collect real sprite data** for higher quality training
4. **Evaluate sample quality** — check coral generation (was broken in v1), all 4 categories across 3 zones
