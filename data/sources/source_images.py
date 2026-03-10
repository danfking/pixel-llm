"""PixelLLM — Real Image Sourcing & Processing

Downloads photos from Wikimedia Commons (public domain / CC),
processes them to 32x32 palette-indexed sprites for training.

Pipeline per image:
  1. Download from URL
  2. Center-crop to square
  3. Resize to 32x32 (LANCZOS)
  4. Remove background (water/white/black detection)
  5. Quantize to nearest palette color (64-color palette)
  6. Output: 32x32 numpy array of palette indices
"""

import os
import json
import time
import struct
import numpy as np
import requests
from pathlib import Path
from io import BytesIO
from PIL import Image, ImageFilter

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pixelllm.config import (
    TOK_BOS, TOK_ZONE_0, TOK_CAT_0,
    NUM_PALETTE_COLORS, NUM_PIXELS, SPRITE_SIZE, PREFIX_LEN,
    DEFAULT_PALETTE_PATH, PROJECT_ROOT,
)


# --- Palette ---

def load_palette(palette_path=None):
    """Load the 64-color palette."""
    if palette_path is None:
        palette_path = DEFAULT_PALETTE_PATH
    with open(palette_path) as f:
        data = json.load(f)
    palette_hex = data['master_palette']['colors']
    palette_rgb = []
    for h in palette_hex:
        h = h.lstrip('#')
        palette_rgb.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)))
    return palette_rgb


def nearest_palette_index(r, g, b, palette_rgb):
    """Find the closest palette color by Euclidean distance in RGB."""
    best_idx = 0
    best_dist = float('inf')
    for i, (pr, pg, pb) in enumerate(palette_rgb):
        dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


def build_palette_lut(palette_rgb):
    """Build a 32x32x32 lookup table for fast RGB->palette mapping (5-bit quantized)."""
    lut = np.zeros((32, 32, 32), dtype=np.uint8)
    palette_arr = np.array(palette_rgb, dtype=np.float32)

    for ri in range(32):
        for gi in range(32):
            for bi in range(32):
                r, g, b = ri * 8 + 4, gi * 8 + 4, bi * 8 + 4
                dists = ((palette_arr[:, 0] - r) ** 2 +
                         (palette_arr[:, 1] - g) ** 2 +
                         (palette_arr[:, 2] - b) ** 2)
                lut[ri, gi, bi] = np.argmin(dists)
    return lut


def quantize_image_fast(img_arr, palette_lut, bg_threshold=60):
    """Quantize an RGB image to palette indices using precomputed LUT."""
    h, w = img_arr.shape[:2]
    result = np.zeros((h, w), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            r, g, b = img_arr[y, x]

            # Background detection
            if r < 15 and g < 15 and b < 15:
                result[y, x] = 0
                continue
            if r > 240 and g > 240 and b > 240:
                result[y, x] = 0
                continue

            # Map to palette via LUT
            ri = min(31, r >> 3)
            gi = min(31, g >> 3)
            bi = min(31, b >> 3)
            idx = palette_lut[ri, gi, bi]

            if idx == 0:
                idx = 1
            result[y, x] = idx

    return result


# --- Image Processing ---

def process_image(img, palette_lut, target_size=32):
    """Process a PIL Image into a palette-indexed sprite."""
    img = img.convert('RGB')

    # Center-crop to square
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))

    # Resize to target
    img = img.resize((target_size, target_size), Image.LANCZOS)

    # Light sharpen to preserve edges at small size
    img = img.filter(ImageFilter.SHARPEN)

    # Quantize
    arr = np.array(img, dtype=np.uint8)
    grid = quantize_image_fast(arr, palette_lut)

    return grid


def process_local_directory(directory, palette_lut, target_size=32):
    """Process all images in a local directory into sprites.

    Args:
        directory: Path to directory of images (jpg, png, etc.)
        palette_lut: Precomputed palette lookup table.
        target_size: Output sprite size.

    Returns:
        List of (zone, category, grid) tuples.
    """
    directory = Path(directory)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    sprites = []

    image_files = [f for f in directory.iterdir()
                   if f.suffix.lower() in extensions]
    print(f"Found {len(image_files)} images in {directory}")

    for img_path in sorted(image_files):
        try:
            img = Image.open(img_path)
            grid = process_image(img, palette_lut, target_size)
        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")
            continue

        # Quality check
        density = np.count_nonzero(grid) / (target_size * target_size)
        unique_colors = len(np.unique(grid[grid > 0]))

        if density < 0.15 or unique_colors < 3:
            continue

        zone = len(sprites) % 3
        category = len(sprites) % 4
        sprites.append((zone, category, grid))

    print(f"  Processed {len(sprites)} sprites from {directory.name}")
    return sprites


# --- Wikimedia Commons API ---

COMMONS_API = 'https://commons.wikimedia.org/w/api.php'

def search_commons(query, limit=50):
    """Search Wikimedia Commons for images by query."""
    results = []

    params = {
        'action': 'query',
        'format': 'json',
        'generator': 'search',
        'gsrnamespace': 6,
        'gsrsearch': query,
        'gsrlimit': limit,
        'prop': 'imageinfo',
        'iiprop': 'url|size|mime',
        'iiurlwidth': 256,
    }

    headers = {'User-Agent': 'PixelLLM/1.0 (sprite training data)'}

    try:
        resp = requests.get(COMMONS_API, params=params, headers=headers, timeout=15)
        data = resp.json()
    except Exception as e:
        print(f'  API error for "{query}": {e}')
        return results

    pages = data.get('query', {}).get('pages', {})
    for page_id, page in pages.items():
        imageinfo = page.get('imageinfo', [{}])[0]
        url = imageinfo.get('url', '')
        thumb = imageinfo.get('thumburl', '')
        mime = imageinfo.get('mime', '')

        if not url or mime not in ('image/jpeg', 'image/png'):
            continue

        results.append({
            'title': page.get('title', ''),
            'url': url,
            'thumb_url': thumb or url,
        })

    return results


def download_image(url, timeout=10):
    """Download an image from URL, return PIL Image or None."""
    try:
        headers = {'User-Agent': 'PixelLLM/1.0 (sprite training data)'}
        resp = requests.get(url, timeout=timeout, headers=headers)
        if resp.status_code == 200:
            return Image.open(BytesIO(resp.content))
    except Exception as e:
        print(f'  Download error: {e}')
    return None


# --- Search Queries ---

# Default queries organized by category — customize for your domain
CATEGORY_QUERIES = {
    0: [
        'pixel art character sprite',
        'game sprite sheet',
        'retro game character',
    ],
    1: [
        'pixel art creature',
        'game monster sprite',
        'fantasy creature pixel',
    ],
    2: [
        'pixel art plant',
        'game item sprite',
        'pixel art object',
    ],
    3: [
        'pixel art enemy',
        'boss sprite game',
        'pixel art villain',
    ],
}


def source_real_images(target_per_category=200, output_dir=None, queries=None):
    """Download and process real images into sprites.

    Args:
        target_per_category: Target number of sprites per category.
        output_dir: Where to save the processed .bin file.
        queries: Custom category queries dict. Uses defaults if None.

    Returns:
        List of (zone, category, grid) tuples.
    """
    if output_dir is None:
        output_dir = PROJECT_ROOT / 'data' / 'processed'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if queries is None:
        queries = CATEGORY_QUERIES

    print('Building palette lookup table...')
    palette_rgb = load_palette()
    palette_lut = build_palette_lut(palette_rgb)

    all_sprites = []

    for cat_idx, cat_queries in queries.items():
        cat_sprites = []
        print(f'\n--- Category {cat_idx} (target: {target_per_category}) ---')

        for query in cat_queries:
            if len(cat_sprites) >= target_per_category:
                break

            print(f'  Searching: "{query}"...')
            results = search_commons(query, limit=30)
            print(f'    Found {len(results)} images')

            for item in results:
                if len(cat_sprites) >= target_per_category:
                    break

                img = download_image(item['thumb_url'])
                if img is None:
                    continue

                try:
                    grid = process_image(img, palette_lut, target_size=SPRITE_SIZE)
                except Exception as e:
                    print(f'    Process error: {e}')
                    continue

                density = np.count_nonzero(grid) / (SPRITE_SIZE * SPRITE_SIZE)
                unique_colors = len(np.unique(grid[grid > 0]))

                if density < 0.15 or unique_colors < 3:
                    continue

                zone = len(cat_sprites) % 3
                cat_sprites.append((zone, cat_idx, grid))

                if len(cat_sprites) % 20 == 0:
                    print(f'    Collected {len(cat_sprites)}/{target_per_category}')

            time.sleep(0.5)

        print(f'  Category {cat_idx}: got {len(cat_sprites)} sprites')
        all_sprites.extend(cat_sprites)

    print(f'\nTotal sprites: {len(all_sprites)}')

    # Save as .bin
    out_path = output_dir / 'real_sprites.bin'
    with open(out_path, 'wb') as f:
        for zone, cat, grid in all_sprites:
            chunk = bytes([TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + cat])
            chunk += grid.flatten().astype(np.uint8).tobytes()
            f.write(chunk)
    print(f'Saved {len(all_sprites)} sprites to {out_path}')

    return all_sprites


def preview_sprites(sprites, palette_rgb, out_path, cols=8, zoom=4):
    """Save a preview grid of sprites as PNG."""
    n = min(len(sprites), cols * 8)
    rows = (n + cols - 1) // cols
    cell = SPRITE_SIZE * zoom
    pad = 2
    w = cols * (cell + pad) + pad
    h = rows * (cell + pad) + pad
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = [10, 14, 20]

    for i in range(n):
        _, _, grid = sprites[i]
        row = i // cols
        col = i % cols
        x0 = pad + col * (cell + pad)
        y0 = pad + row * (cell + pad)
        for r in range(SPRITE_SIZE):
            for c in range(SPRITE_SIZE):
                idx = int(grid[r, c])
                if idx == 0:
                    continue
                rgb = palette_rgb[idx] if idx < len(palette_rgb) else (255, 0, 255)
                for dy in range(zoom):
                    for dx in range(zoom):
                        img[y0 + r * zoom + dy, x0 + c * zoom + dx] = rgb

    Image.fromarray(img).save(out_path)
    print(f'Preview saved to {out_path}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Source real images for training')
    parser.add_argument('--target', type=int, default=200,
                        help='Target images per category')
    parser.add_argument('--preview', action='store_true',
                        help='Save a preview grid PNG')
    parser.add_argument('--local-dir', type=str, default=None,
                        help='Process images from a local directory instead of downloading')
    args = parser.parse_args()

    if args.local_dir:
        palette_rgb = load_palette()
        palette_lut = build_palette_lut(palette_rgb)
        sprites = process_local_directory(args.local_dir, palette_lut)
        # Save as .bin
        out_dir = PROJECT_ROOT / 'data' / 'processed'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / 'local_sprites.bin'
        with open(out_path, 'wb') as f:
            for zone, cat, grid in sprites:
                chunk = bytes([TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + cat])
                chunk += grid.flatten().astype(np.uint8).tobytes()
                f.write(chunk)
        print(f'Saved {len(sprites)} sprites to {out_path}')
    else:
        sprites = source_real_images(target_per_category=args.target)

    if args.preview and sprites:
        palette_rgb = load_palette()
        out = PROJECT_ROOT / 'data' / 'processed' / 'preview.png'
        preview_sprites(sprites, palette_rgb, str(out))
