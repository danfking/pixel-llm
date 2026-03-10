"""PixelLLM — Sprite Dataset

Loads processed sprite data (.bin files) and applies augmentation.
Each .bin file: (3+SPRITE_SIZE*SPRITE_SIZE) uint8 values = [BOS, ZONE_X, CAT_Y, pixel_0, ..., pixel_N]

Augmentation:
  - Horizontal flip (mirror left/right)
  - Palette rotation (cyclic shift of non-zero color indices)
  - 90/180/270 rotation
  - Random pixel dropout + mask (teaches partial completion)
"""

import os
import struct
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from .config import (
    TOK_BOS, TOK_EOS, TOK_MASK, TOK_ZONE_0, TOK_CAT_0,
    NUM_PALETTE_COLORS, NUM_PIXELS, SPRITE_SIZE, PREFIX_LEN, MAX_SEQ_LEN,
)


class SpriteDataset(Dataset):
    """Dataset of SPRITE_SIZE x SPRITE_SIZE pixel art sprites stored as .bin files.

    Each .bin file contains concatenated sprites. Each sprite is (3+NUM_PIXELS) bytes:
      byte 0: BOS token (65)
      byte 1: zone token (68-73)
      byte 2: category token (74-79)
      bytes 3+: NUM_PIXELS pixel color indices (0-63)

    Alternatively, accepts a single .bin file with multiple sprites concatenated.
    """

    SPRITE_BYTES = PREFIX_LEN + NUM_PIXELS  # 1027

    def __init__(
        self,
        data_dir: str,
        augment: bool = True,
        flip_prob: float = 0.5,
        rotate_prob: float = 0.3,
        palette_rotate_prob: float = 0.3,
        mask_prob: float = 0.1,
        mask_fraction: float = 0.3,
    ):
        self.augment = augment
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
        self.palette_rotate_prob = palette_rotate_prob
        self.mask_prob = mask_prob
        self.mask_fraction = mask_fraction

        self.sprites = []
        self._load_data(data_dir)

    def _load_data(self, data_dir: str):
        """Load all .bin files from directory."""
        data_path = Path(data_dir)

        if data_path.is_file() and data_path.suffix == '.bin':
            self._load_bin_file(data_path)
        elif data_path.is_dir():
            for bin_file in sorted(data_path.glob('*.bin')):
                self._load_bin_file(bin_file)
        else:
            print(f"Warning: {data_dir} is not a valid data path")

    def _load_bin_file(self, path: Path):
        """Load sprites from a .bin file."""
        data = path.read_bytes()
        n_sprites = len(data) // self.SPRITE_BYTES

        if n_sprites == 0:
            print(f"Warning: {path} contains no valid sprites")
            return

        for i in range(n_sprites):
            offset = i * self.SPRITE_BYTES
            chunk = data[offset:offset + self.SPRITE_BYTES]

            if len(chunk) < self.SPRITE_BYTES:
                break

            bos = chunk[0]
            zone_tok = chunk[1]
            cat_tok = chunk[2]
            pixels = np.frombuffer(chunk[3:], dtype=np.uint8).copy()

            if bos != TOK_BOS:
                continue

            zone = zone_tok - TOK_ZONE_0
            cat = cat_tok - TOK_CAT_0

            if not (0 <= zone < 6 and 0 <= cat < 6):
                continue

            grid = pixels.reshape(SPRITE_SIZE, SPRITE_SIZE)
            self.sprites.append((zone, cat, grid))

        print(f"Loaded {n_sprites} sprites from {path.name}")

    def __len__(self):
        return len(self.sprites)

    def __getitem__(self, idx):
        zone, cat, grid = self.sprites[idx]
        grid = grid.copy()

        # Augmentation
        if self.augment:
            grid = self._augment(grid)

        # Build input/target sequences
        # Input:  [BOS, ZONE, CAT, p0, p1, ..., p_N-1]
        # Target: [-100, -100, p0, p1, ..., p_N-1, EOS]

        input_seq = np.zeros(PREFIX_LEN + NUM_PIXELS, dtype=np.int64)
        input_seq[0] = TOK_BOS
        input_seq[1] = TOK_ZONE_0 + zone
        input_seq[2] = TOK_CAT_0 + cat
        input_seq[PREFIX_LEN:] = grid.flatten()

        target_seq = np.full(PREFIX_LEN + NUM_PIXELS, -100, dtype=np.int64)
        target_seq[PREFIX_LEN - 1:PREFIX_LEN + NUM_PIXELS - 1] = grid.flatten()
        target_seq[PREFIX_LEN + NUM_PIXELS - 1] = TOK_EOS

        return torch.tensor(input_seq), torch.tensor(target_seq)

    def _augment(self, grid: np.ndarray) -> np.ndarray:
        """Apply random augmentations to a sprite grid."""
        # Horizontal flip
        if random.random() < self.flip_prob:
            grid = np.flip(grid, axis=1).copy()

        # Rotation (90/180/270)
        if random.random() < self.rotate_prob:
            k = random.choice([1, 2, 3])
            grid = np.rot90(grid, k=k).copy()

        # Palette rotation (cyclic shift of non-zero color indices)
        if random.random() < self.palette_rotate_prob:
            shift = random.randint(1, NUM_PALETTE_COLORS - 2)
            mask = grid > 0
            grid[mask] = ((grid[mask].astype(int) - 1 + shift) % (NUM_PALETTE_COLORS - 1)) + 1

        # Random pixel dropout + mask
        if random.random() < self.mask_prob:
            n_mask = int(NUM_PIXELS * self.mask_fraction * random.random())
            positions = random.sample(range(NUM_PIXELS), n_mask)
            flat = grid.flatten()
            for pos in positions:
                flat[pos] = TOK_MASK
            grid = flat.reshape(SPRITE_SIZE, SPRITE_SIZE)

        return grid


class SyntheticSpriteDataset(Dataset):
    """Generate simple synthetic sprites on-the-fly for testing.

    Creates basic geometric shapes with zone/category variation.
    """

    def __init__(self, num_sprites: int = 10000, seed: int = 42):
        self.num_sprites = num_sprites
        self.rng = np.random.RandomState(seed)
        self.sprites = self._generate_all()

    def _generate_all(self):
        sprites = []
        for i in range(self.num_sprites):
            zone = self.rng.randint(0, 3)
            cat = self.rng.randint(0, 4)
            grid = self._generate_sprite(zone, cat)
            sprites.append((zone, cat, grid))
        return sprites

    def _generate_sprite(self, zone: int, cat: int) -> np.ndarray:
        """Generate a simple synthetic sprite."""
        grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)

        # Base color from zone
        base_color = 1 + zone * 8 + self.rng.randint(0, 8)
        base_color = min(base_color, NUM_PALETTE_COLORS - 1)

        # Shape based on category
        cx = SPRITE_SIZE // 2 + self.rng.randint(-3, 4)
        cy = SPRITE_SIZE // 2 + self.rng.randint(-3, 4)

        if cat == 0:
            # Circular body
            r = self.rng.randint(3, SPRITE_SIZE // 2 - 1)
            for y in range(SPRITE_SIZE):
                for x in range(SPRITE_SIZE):
                    if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                        grid[y, x] = base_color
        elif cat == 1:
            # Horizontal ellipse
            rx = self.rng.randint(4, SPRITE_SIZE // 2)
            ry = self.rng.randint(2, SPRITE_SIZE // 3)
            for y in range(SPRITE_SIZE):
                for x in range(SPRITE_SIZE):
                    if ((x - cx) / max(rx, 1)) ** 2 + ((y - cy) / max(ry, 1)) ** 2 <= 1:
                        grid[y, x] = base_color
        elif cat == 2:
            # Vertical structure
            w = self.rng.randint(2, 6)
            h = self.rng.randint(6, SPRITE_SIZE - 2)
            for y in range(max(0, cy - h // 2), min(SPRITE_SIZE, cy + h // 2)):
                for x in range(max(0, cx - w // 2), min(SPRITE_SIZE, cx + w // 2)):
                    grid[y, x] = base_color
        else:
            # Random scatter
            n_pixels = self.rng.randint(20, NUM_PIXELS // 4)
            for _ in range(n_pixels):
                x = self.rng.randint(0, SPRITE_SIZE)
                y = self.rng.randint(0, SPRITE_SIZE)
                grid[y, x] = base_color

        # Add accent color
        accent = max(1, min(63, base_color + self.rng.randint(-5, 6)))
        n_accents = self.rng.randint(3, 15)
        for _ in range(n_accents):
            x = self.rng.randint(0, SPRITE_SIZE)
            y = self.rng.randint(0, SPRITE_SIZE)
            if grid[y, x] == base_color:
                grid[y, x] = accent

        return grid

    def __len__(self):
        return self.num_sprites

    def __getitem__(self, idx):
        zone, cat, grid = self.sprites[idx]

        input_seq = np.zeros(PREFIX_LEN + NUM_PIXELS, dtype=np.int64)
        input_seq[0] = TOK_BOS
        input_seq[1] = TOK_ZONE_0 + zone
        input_seq[2] = TOK_CAT_0 + cat
        input_seq[PREFIX_LEN:] = grid.flatten()

        target_seq = np.full(PREFIX_LEN + NUM_PIXELS, -100, dtype=np.int64)
        target_seq[PREFIX_LEN - 1:PREFIX_LEN + NUM_PIXELS - 1] = grid.flatten()
        target_seq[PREFIX_LEN + NUM_PIXELS - 1] = TOK_EOS

        return torch.tensor(input_seq), torch.tensor(target_seq)
