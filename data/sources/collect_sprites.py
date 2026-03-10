"""PixelLLM — Sprite Sheet Collection Pipeline

Downloads free CC0/CC-BY pixel art from OpenGameArt.org,
processes sprite sheets into palette-quantized training samples.

Pipeline:
  1. Download sprite sheets from curated free-asset URLs
  2. Detect individual sprites (connected-component extraction)
  3. Resize to SPRITE_SIZE x SPRITE_SIZE with nearest-neighbor
  4. Quantize to the 64-color master palette
  5. Auto-label zone (by color temperature) and category (by shape)
  6. Save as .bin for training

Usage:
  python collect_sprites.py                   # Full pipeline
  python collect_sprites.py --process-only    # Skip download, process existing PNGs
  python collect_sprites.py --preview         # Show samples without saving
"""

import os
import sys
import json
import struct
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from io import BytesIO

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("Pillow required: pip install Pillow")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from pixelllm.config import (
    TOK_BOS, TOK_ZONE_0, TOK_CAT_0,
    NUM_PALETTE_COLORS, NUM_PIXELS, SPRITE_SIZE, PREFIX_LEN,
    DEFAULT_PALETTE_PATH, PROJECT_ROOT,
)

ROOT = Path(__file__).parent
RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'

# Load master palette
with open(DEFAULT_PALETTE_PATH) as f:
    PALETTE_DATA = json.load(f)

MASTER_PALETTE = []
for h in PALETTE_DATA['master_palette']['colors']:
    h = h.lstrip('#')
    MASTER_PALETTE.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)))

ZONE_PALETTES = {}
for i, (key, zone) in enumerate(PALETTE_DATA['zones'].items()):
    ZONE_PALETTES[i] = set(zone['palette_indices'])


# --- Palette quantization ---

_palette_arr = np.array(MASTER_PALETTE, dtype=np.float32)


def quantize_image_fast(img: Image.Image) -> np.ndarray:
    """Vectorized palette quantization."""
    img = img.convert('RGBA')
    img = img.resize((SPRITE_SIZE, SPRITE_SIZE), Image.NEAREST)

    pixels = np.array(img, dtype=np.float32)
    rgb = pixels[:, :, :3]
    alpha = pixels[:, :, 3]

    flat_rgb = rgb.reshape(-1, 3)
    diffs = flat_rgb[:, None, :] - _palette_arr[None, :, :]
    dists = (diffs ** 2).sum(axis=2)
    indices = dists.argmin(axis=1).astype(np.uint8)

    flat_alpha = alpha.flatten()
    indices[flat_alpha < 128] = 0

    return indices.reshape(SPRITE_SIZE, SPRITE_SIZE)


# --- Sprite sheet extraction ---

def extract_sprites_grid(img: Image.Image, cell_size: int) -> list[Image.Image]:
    """Extract sprites from a regular grid sprite sheet."""
    img = img.convert('RGBA')
    w, h = img.size
    cols = w // cell_size
    rows = h // cell_size
    sprites = []

    for row in range(rows):
        for col in range(cols):
            x0 = col * cell_size
            y0 = row * cell_size
            cell = img.crop((x0, y0, x0 + cell_size, y0 + cell_size))

            arr = np.array(cell)
            if arr.shape[2] == 4:
                non_transparent = (arr[:, :, 3] > 128).sum()
            else:
                non_transparent = (arr.sum(axis=2) > 30).sum()

            if non_transparent > cell_size * cell_size * 0.05:
                sprites.append(cell)

    return sprites


def extract_sprites_connected(img: Image.Image, min_size: int = 4, max_size: int = 128) -> list[Image.Image]:
    """Extract individual sprites using connected-component analysis."""
    img = img.convert('RGBA')
    arr = np.array(img)
    alpha = arr[:, :, 3] > 128

    h, w = alpha.shape
    visited = np.zeros_like(alpha, dtype=bool)
    sprites = []

    for y in range(h):
        for x in range(w):
            if alpha[y, x] and not visited[y, x]:
                component = []
                queue = [(y, x)]
                visited[y, x] = True
                min_y, max_y = y, y
                min_x, max_x = x, x

                while queue:
                    cy, cx = queue.pop(0)
                    component.append((cy, cx))
                    min_y = min(min_y, cy)
                    max_y = max(max_y, cy)
                    min_x = min(min_x, cx)
                    max_x = max(max_x, cx)

                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and alpha[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

                cw = max_x - min_x + 1
                ch = max_y - min_y + 1

                if min_size <= cw <= max_size and min_size <= ch <= max_size:
                    pad = 1
                    crop_y0 = max(0, min_y - pad)
                    crop_y1 = min(h, max_y + pad + 1)
                    crop_x0 = max(0, min_x - pad)
                    crop_x1 = min(w, max_x + pad + 1)
                    sprite = img.crop((crop_x0, crop_y0, crop_x1, crop_y1))
                    sprites.append(sprite)

    return sprites


def auto_detect_grid_size(img: Image.Image) -> int | None:
    """Try to detect the grid cell size of a sprite sheet."""
    common_sizes = [8, 16, 24, 32, 48, 64]
    w, h = img.size
    for size in common_sizes:
        if w % size == 0 and h % size == 0:
            cols = w // size
            rows = h // size
            if cols >= 2 and rows >= 1:
                return size
    return None


# --- Auto-labeling ---

def classify_zone(sprite: np.ndarray) -> int:
    """Classify which zone a sprite belongs to based on palette usage."""
    used_colors = set(np.unique(sprite)) - {0}
    if not used_colors:
        return 0
    best_zone = 0
    best_overlap = 0
    for zone_id, zone_indices in ZONE_PALETTES.items():
        overlap = len(used_colors & zone_indices)
        if overlap > best_overlap:
            best_overlap = overlap
            best_zone = zone_id
    return best_zone


def classify_category(sprite: np.ndarray) -> int:
    """Classify category by shape analysis."""
    mask = sprite > 0
    if mask.sum() == 0:
        return 0
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h = rmax - rmin + 1
    w = cmax - cmin + 1
    aspect = w / max(h, 1)
    fill = mask[rmin:rmax+1, cmin:cmax+1].sum() / max(h * w, 1)
    ys = np.where(mask)[0]
    centroid_y = ys.mean() / SPRITE_SIZE

    if aspect > 1.5 and fill > 0.3:
        return 0
    elif centroid_y > 0.6 and fill < 0.4:
        return 2
    elif centroid_y < 0.4 and fill > 0.25:
        return 3
    elif fill > 0.35 and 0.7 < aspect < 1.4:
        return 4
    elif centroid_y > 0.5:
        return 1
    else:
        return 5


# --- Download & process ---

SPRITE_SOURCES = [
    {
        'url': 'https://opengameart.org/sites/default/files/fish_1.png',
        'name': 'oga_fish1',
        'license': 'CC0',
        'category_hint': 0,
    },
    {
        'url': 'https://opengameart.org/sites/default/files/fish_0.png',
        'name': 'oga_fish0',
        'license': 'CC0',
        'category_hint': 0,
    },
    {
        'url': 'https://opengameart.org/sites/default/files/roguelike_creatures_by_Joe_Williamson_-_Dungeon_Crawl_Stone_Soup.png',
        'name': 'dcss_creatures',
        'license': 'CC0',
        'category_hint': None,
    },
]


def download_file(url: str, dest: Path) -> bool:
    """Download a URL to a local file."""
    if dest.exists():
        print(f"  Already cached: {dest.name}")
        return True
    try:
        print(f"  Downloading: {url}")
        req = urllib.request.Request(url, headers={
            'User-Agent': 'PixelLLM-DataCollector/1.0 (ML training, respects licenses)'
        })
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
        dest.write_bytes(data)
        print(f"  Saved: {dest.name} ({len(data) // 1024}KB)")
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        print(f"  FAILED: {e}")
        return False


def process_sprite_sheet(path: Path, category_hint: int | None = None) -> list[tuple[int, int, np.ndarray]]:
    """Process a sprite sheet into labeled sprites."""
    try:
        img = Image.open(path)
    except Exception as e:
        print(f"  Cannot open {path}: {e}")
        return []

    cell_size = auto_detect_grid_size(img)
    if cell_size:
        raw_sprites = extract_sprites_grid(img, cell_size)
        method = f"grid ({cell_size}px)"
    else:
        raw_sprites = extract_sprites_connected(img)
        method = "connected-component"

    print(f"  Extracted {len(raw_sprites)} sprites via {method} from {path.name}")

    results = []
    for sprite_img in raw_sprites:
        grid = quantize_image_fast(sprite_img)
        non_zero = (grid > 0).sum()
        if non_zero < 8:
            continue
        zone = classify_zone(grid)
        category = category_hint if category_hint is not None else classify_category(grid)
        results.append((zone, category, grid))

    return results


def process_local_pngs(directory: Path, category_hint: int | None = None) -> list[tuple[int, int, np.ndarray]]:
    """Process all PNG files in a directory."""
    all_sprites = []
    png_files = sorted(directory.glob('*.png'))
    print(f"\nProcessing {len(png_files)} PNG files from {directory}")
    for png_path in png_files:
        sprites = process_sprite_sheet(png_path, category_hint)
        all_sprites.extend(sprites)
    return all_sprites


# --- Save ---

def save_bin(sprites: list[tuple[int, int, np.ndarray]], out_path: Path):
    """Save sprites as .bin file for SpriteDataset."""
    with open(out_path, 'wb') as f:
        for zone, cat, grid in sprites:
            chunk = bytes([TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + cat])
            chunk += np.clip(grid, 0, NUM_PALETTE_COLORS - 1).flatten().astype(np.uint8).tobytes()
            f.write(chunk)
    print(f"Saved {len(sprites)} sprites to {out_path} ({out_path.stat().st_size // 1024}KB)")


# --- Main ---

def main():
    parser = argparse.ArgumentParser(description='Collect and process sprite training data')
    parser.add_argument('--process-only', action='store_true', help='Skip download, process existing PNGs')
    parser.add_argument('--preview', action='store_true', help='Save preview without writing .bin')
    parser.add_argument('--no-augment', action='store_true', help='Skip augmentation')
    parser.add_argument('--raw-dir', type=str, default=str(RAW_DIR), help='Directory with raw PNGs')
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not args.process_only:
        print("=" * 60)
        print("  Step 1: Downloading free sprite assets")
        print("=" * 60)
        for source in SPRITE_SOURCES:
            ext = source['url'].split('.')[-1].split('?')[0]
            dest = RAW_DIR / f"{source['name']}.{ext}"
            download_file(source['url'], dest)

    print("\n" + "=" * 60)
    print("  Step 2: Extracting & quantizing sprites")
    print("=" * 60)

    all_sprites = process_local_pngs(Path(args.raw_dir))
    print(f"\nTotal extracted: {len(all_sprites)} sprites")

    if not all_sprites:
        print("\nNo sprites extracted! Add PNG sprite sheets to:", RAW_DIR)
        return

    if not args.preview:
        print("\n" + "=" * 60)
        print("  Step 3: Saving .bin training data")
        print("=" * 60)
        save_bin(all_sprites, PROCESSED_DIR / 'real_sprites.bin')

    print("\nDone!")


if __name__ == '__main__':
    main()
