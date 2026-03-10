"""PixelLLM — Training Loop

Trains the PixelLLM autoregressive transformer on sprite data.

Features:
  - AdamW optimizer with cosine LR decay and warmup
  - Mixed precision (fp16) training
  - Periodic checkpoint saving
  - Validation loss tracking
  - Sample generation every N epochs for visual inspection
  - Resumable mid-epoch training via rolling latest.pt
  - Gradient accumulation for effective larger batch sizes
  - Rolling checkpoint cleanup
"""

import os
import sys
import time
import json
import math
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.amp import autocast, GradScaler

from .config import VOCAB_SIZE, MAX_SEQ_LEN, PREFIX_LEN, DEFAULT_DATA_DIR, DEFAULT_CHECKPOINT_DIR
from .model import PixelLLM
from .dataset import SpriteDataset, SyntheticSpriteDataset
from .generate import generate_sprite, generate_batch

import numpy as np


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def save_checkpoint_atomic(ckpt_dict, path):
    """Write checkpoint to a .tmp file then rename for atomic save."""
    path = Path(path)
    tmp_path = path.with_suffix('.tmp')
    torch.save(ckpt_dict, tmp_path)
    # On Windows, target must not exist for os.replace
    tmp_path.replace(path)


def cleanup_old_checkpoints(checkpoint_dir, max_checkpoints):
    """Delete oldest epoch checkpoints, keeping at most max_checkpoints.

    Never deletes best_model.pt or latest.pt.
    """
    if max_checkpoints <= 0:
        return
    checkpoint_dir = Path(checkpoint_dir)
    epoch_ckpts = sorted(checkpoint_dir.glob('checkpoint_epoch*.pt'))
    while len(epoch_ckpts) > max_checkpoints:
        old = epoch_ckpts.pop(0)
        old.unlink()
        print(f"  Cleaned up old checkpoint: {old.name}")


def train(args):
    device = torch.device(args.device)
    print(f"Device: {device}")

    # --- Data ---
    if args.synthetic:
        print(f"Using synthetic data ({args.synthetic_count} sprites)")
        dataset = SyntheticSpriteDataset(num_sprites=args.synthetic_count, seed=args.seed)
    else:
        print(f"Loading data from {args.data_dir}")
        dataset = SpriteDataset(args.data_dir, augment=True)

    if len(dataset) == 0:
        print("ERROR: No data loaded. Use --synthetic for testing, or provide .bin files in --data-dir.")
        sys.exit(1)

    # Train/val split
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size],
                                       generator=torch.Generator().manual_seed(args.seed))

    print(f"Train: {train_size}, Val: {val_size}")

    # --- Model ---
    model = PixelLLM(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    ).to(device)

    n_params = model.count_parameters()
    print(f"Model parameters: {n_params:,} ({n_params / 1e6:.2f}M)")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    scaler = GradScaler('cuda', enabled=(args.device == 'cuda' and args.fp16))

    # --- Training state ---
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = Path(args.sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Resume from checkpoint
    start_epoch = 0
    global_step = 0
    best_val_loss = float('inf')
    resume_epoch_step = 0  # batch index to skip to within the start epoch

    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            print(f"Resuming from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])

            # Restore scaler state (checkpoint format v2)
            if 'scaler' in ckpt and scaler.is_enabled():
                scaler.load_state_dict(ckpt['scaler'])

            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            global_step = ckpt.get('global_step', 0)

            # Mid-epoch resume support
            fmt_version = ckpt.get('format_version', 1)
            saved_epoch = ckpt.get('epoch', 0)
            saved_epoch_step = ckpt.get('epoch_step', None)

            if fmt_version >= 2 and saved_epoch_step is not None:
                start_epoch = saved_epoch
                resume_epoch_step = saved_epoch_step
                print(f"  Mid-epoch resume: epoch {start_epoch}, step {resume_epoch_step}")
            else:
                start_epoch = saved_epoch + 1
                print(f"  Resumed at epoch {start_epoch}, step {global_step}")

    # DataLoader creation deferred to loop for per-epoch seeding
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # Compute schedule parameters using optimizer steps (accounting for grad accum)
    steps_per_epoch_raw = len(DataLoader(train_set, batch_size=args.batch_size, drop_last=True))
    steps_per_epoch = steps_per_epoch_raw
    optim_steps_per_epoch = math.ceil(steps_per_epoch_raw / args.grad_accum_steps)
    total_optim_steps = args.epochs * optim_steps_per_epoch
    warmup_steps = args.warmup_steps

    log_data = []

    # --- Training loop ---
    print(f"\nStarting training: {args.epochs} epochs, {total_optim_steps} total optimizer steps")
    print(f"  LR: {args.lr} -> {args.lr * 0.1} (cosine), warmup: {warmup_steps} steps")
    print(f"  Grad accumulation: {args.grad_accum_steps} micro-batches per step")
    print(f"  Step checkpoints: every {args.save_every_steps} optimizer steps -> latest.pt")
    if resume_epoch_step > 0:
        print(f"  Skipping first {resume_epoch_step} batches of epoch {start_epoch}")

    step_ckpt_counter = 0
    accum_loss = 0.0

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        t0 = time.time()

        # Per-epoch seeded DataLoader for deterministic batch order on resume
        epoch_generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True,
                                  drop_last=True, generator=epoch_generator)
        steps_per_epoch = len(train_loader)

        skip_batches = resume_epoch_step if epoch == start_epoch else 0

        for batch_idx, (input_ids, target_ids) in enumerate(train_loader):
            if batch_idx < skip_batches:
                continue

            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            optim_step_count = global_step // args.grad_accum_steps
            lr = get_lr(optim_step_count, warmup_steps, total_optim_steps, args.lr, args.lr * 0.1)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            with autocast('cuda', enabled=(args.device == 'cuda' and args.fp16)):
                logits, _ = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE),
                    target_ids.reshape(-1),
                    ignore_index=-100,
                )
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            accum_loss += loss.item()

            global_step += 1

            is_accum_step = (global_step % args.grad_accum_steps == 0) or (batch_idx == steps_per_epoch - 1)

            if is_accum_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                step_ckpt_counter += 1
                accum_loss = 0.0

                if args.save_every_steps > 0 and step_ckpt_counter >= args.save_every_steps:
                    step_ckpt_counter = 0
                    ckpt = {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scaler': scaler.state_dict(),
                        'epoch': epoch,
                        'epoch_step': batch_idx + 1,
                        'global_step': global_step,
                        'best_val_loss': best_val_loss,
                        'args': vars(args),
                        'format_version': 2,
                    }
                    save_checkpoint_atomic(ckpt, checkpoint_dir / 'latest.pt')
                    print(f"  [step checkpoint] latest.pt saved at epoch {epoch}, batch {batch_idx + 1}/{steps_per_epoch}")

            # Stats
            epoch_loss += loss.item()
            preds = logits.argmax(dim=-1)
            pixel_preds = preds[:, PREFIX_LEN - 1:-1]
            pixel_targets = target_ids[:, PREFIX_LEN - 1:-1]
            valid = pixel_targets < 64
            epoch_correct += (pixel_preds[valid] == pixel_targets[valid]).sum().item()
            epoch_total += valid.sum().item()

            if batch_idx % args.log_every == 0:
                acc = epoch_correct / max(epoch_total, 1)
                print(f"  [{epoch}][{batch_idx}/{steps_per_epoch}] "
                      f"loss={loss.item():.4f} acc={acc:.4f} lr={lr:.6f}")

        # Epoch stats
        batches_run = steps_per_epoch - skip_batches
        avg_train_loss = epoch_loss / max(batches_run, 1)
        train_acc = epoch_correct / max(epoch_total, 1)
        epoch_time = time.time() - t0

        # Validation
        val_loss, val_acc = evaluate(model, val_loader, device, args.fp16)

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} time={epoch_time:.1f}s")

        log_entry = {
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': lr,
            'time': epoch_time,
        }
        log_data.append(log_entry)

        # Save epoch checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        if (epoch + 1) % args.save_every == 0 or is_best:
            ckpt = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'epoch': epoch,
                'epoch_step': None,
                'global_step': global_step,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
                'args': vars(args),
                'format_version': 2,
            }
            path = checkpoint_dir / f'checkpoint_epoch{epoch:04d}.pt'
            torch.save(ckpt, path)
            print(f"  Saved checkpoint: {path}")

            if is_best:
                best_path = checkpoint_dir / 'best_model.pt'
                torch.save(ckpt, best_path)
                print(f"  New best model! val_loss={val_loss:.4f}")

            cleanup_old_checkpoints(checkpoint_dir, args.max_checkpoints)

        # Also save latest.pt at end of each epoch
        ckpt = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
            'epoch': epoch,
            'epoch_step': None,
            'global_step': global_step,
            'best_val_loss': best_val_loss,
            'args': vars(args),
            'format_version': 2,
        }
        save_checkpoint_atomic(ckpt, checkpoint_dir / 'latest.pt')

        # Generate samples
        if (epoch + 1) % args.sample_every == 0:
            generate_samples(model, epoch, sample_dir, device)

    # Save training log
    log_path = checkpoint_dir / 'training_log.json'
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)
    print(f"\nTraining complete. Log saved to {log_path}")

    return model


@torch.no_grad()
def evaluate(model, dataloader, device, fp16=False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    n_batches = 0

    for input_ids, target_ids in dataloader:
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        with autocast('cuda', enabled=(device.type == 'cuda' and fp16)):
            logits, _ = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                target_ids.reshape(-1),
                ignore_index=-100,
            )

        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        pixel_preds = preds[:, PREFIX_LEN - 1:-1]
        pixel_targets = target_ids[:, PREFIX_LEN - 1:-1]
        valid = pixel_targets < 64
        total_correct += (pixel_preds[valid] == pixel_targets[valid]).sum().item()
        total_count += valid.sum().item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    accuracy = total_correct / max(total_count, 1)
    return avg_loss, accuracy


def generate_samples(model, epoch, sample_dir, device):
    """Generate a grid of sample sprites for visual inspection."""
    print(f"  Generating samples for epoch {epoch}...")
    zones = list(range(3))
    categories = list(range(4))

    all_sprites = []
    for z in zones:
        for c in categories:
            sprite = generate_sprite(model, zone=z, category=c,
                                    temperature=0.5, seed=epoch * 1000 + z * 10 + c,
                                    device=str(device))
            all_sprites.append(sprite)

    grid = np.array(all_sprites)
    np.save(sample_dir / f'samples_epoch{epoch:04d}.npy', grid)

    n_cats = len(categories)
    with open(sample_dir / f'samples_epoch{epoch:04d}.txt', 'w') as f:
        for idx, sprite in enumerate(all_sprites):
            z = idx // n_cats
            c = idx % n_cats
            f.write(f"--- Zone {z}, Category {c} ---\n")
            for row in sprite:
                f.write(' '.join(f'{p:2d}' for p in row) + '\n')
            f.write('\n')

    print(f"  Saved {len(all_sprites)} samples to {sample_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train PixelLLM')

    # Data
    parser.add_argument('--data-dir', type=str, default=str(DEFAULT_DATA_DIR),
                        help='Directory with .bin sprite files')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data for testing')
    parser.add_argument('--synthetic-count', type=int, default=10000,
                        help='Number of synthetic sprites')

    # Model
    parser.add_argument('--d-model', type=int, default=192)
    parser.add_argument('--n-heads', type=int, default=6)
    parser.add_argument('--n-layers', type=int, default=6)
    parser.add_argument('--d-ff', type=int, default=768)
    parser.add_argument('--dropout', type=float, default=0.1)

    # Training
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--grad-accum-steps', type=int, default=1,
                        help='Gradient accumulation steps (effective batch = batch_size * this)')
    parser.add_argument('--fp16', action='store_true', help='Mixed precision training')
    parser.add_argument('--device', type=str, default='auto',
                        help='cpu, cuda, or auto')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)

    # Checkpointing
    parser.add_argument('--checkpoint-dir', type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument('--sample-dir', type=str, default=str(DEFAULT_CHECKPOINT_DIR / 'samples'))
    parser.add_argument('--save-every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--save-every-steps', type=int, default=50,
                        help='Save rolling latest.pt every N optimizer steps (0 to disable)')
    parser.add_argument('--max-checkpoints', type=int, default=10,
                        help='Max epoch checkpoints on disk (rolling cleanup)')
    parser.add_argument('--sample-every', type=int, default=10,
                        help='Generate samples every N epochs')
    parser.add_argument('--log-every', type=int, default=50,
                        help='Log every N batches')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Auto device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 60)
    print("  PixelLLM Training")
    print("=" * 60)
    print(f"Config: {json.dumps(vars(args), indent=2)}")

    train(args)


if __name__ == '__main__':
    main()
