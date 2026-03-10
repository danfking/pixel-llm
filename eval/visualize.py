"""PixelLLM — Sprite Visualization

Generate sample grids, render sprites as images, and create visual reports.
"""

import json
import argparse
import numpy as np
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from pixelllm.config import SPRITE_SIZE, NUM_PIXELS, DEFAULT_PALETTE_PATH
from pixelllm.model import PixelLLM
from pixelllm.generate import generate_sprite, generate_batch


def load_palette(palette_path: str = None) -> list[tuple[int, int, int]]:
    """Load the master palette as RGB tuples."""
    if palette_path is None:
        palette_path = str(DEFAULT_PALETTE_PATH)

    with open(palette_path) as f:
        data = json.load(f)

    colors = []
    for hex_color in data['master_palette']['colors']:
        hex_color = hex_color.lstrip('#')
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        colors.append((r, g, b))

    return colors


def sprite_to_image(
    sprite: np.ndarray,
    palette: list[tuple[int, int, int]],
    scale: int = 8,
    bg_color: tuple[int, int, int] = (20, 20, 30),
) -> 'Image.Image':
    """Convert a sprite grid to a PIL Image."""
    if not HAS_PIL:
        raise ImportError("Pillow is required for visualization.")

    h, w = sprite.shape
    img = Image.new('RGB', (w * scale, h * scale), bg_color)

    for y in range(h):
        for x in range(w):
            idx = int(sprite[y, x])
            if idx == 0:
                color = bg_color
            elif idx < len(palette):
                color = palette[idx]
            else:
                color = (255, 0, 255)

            for sy in range(scale):
                for sx in range(scale):
                    img.putpixel((x * scale + sx, y * scale + sy), color)

    return img


def generate_sample_grid(
    model: PixelLLM,
    palette: list,
    zones: list[int] = None,
    categories: list[int] = None,
    temperature: float = 0.5,
    scale: int = 8,
    seed_base: int = 42,
    device: str = 'cpu',
) -> 'Image.Image':
    """Generate a grid of sprites across zones and categories."""
    if not HAS_PIL:
        raise ImportError("Pillow is required")

    if zones is None:
        zones = list(range(3))
    if categories is None:
        categories = list(range(4))

    n_rows = len(zones)
    n_cols = len(categories)
    sprite_px = SPRITE_SIZE * scale
    padding = 4
    label_height = 20

    total_w = n_cols * (sprite_px + padding) + padding
    total_h = n_rows * (sprite_px + padding + label_height) + padding + label_height

    bg_color = (15, 15, 25)
    grid_img = Image.new('RGB', (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(grid_img)

    for ci, c in enumerate(categories):
        x = padding + ci * (sprite_px + padding)
        draw.text((x + 2, 2), f'Cat {c}', fill=(180, 180, 200))

    for ri, z in enumerate(zones):
        for ci, c in enumerate(categories):
            seed = seed_base + z * 100 + c
            sprite = generate_sprite(model, zone=z, category=c,
                                    temperature=temperature, seed=seed, device=device)

            img = sprite_to_image(sprite, palette, scale=scale, bg_color=bg_color)

            x = padding + ci * (sprite_px + padding)
            y = label_height + padding + ri * (sprite_px + padding + label_height)

            grid_img.paste(img, (x, y))

            if ci == 0:
                draw.text((x - padding + 2, y - label_height + 2), f'Zone {z}', fill=(180, 200, 180))

    return grid_img


def sprite_to_ascii(sprite: np.ndarray) -> str:
    """Convert sprite to ASCII art for terminal display."""
    chars = ' .:-=+*#%@'
    lines = []
    for row in sprite:
        line = ''
        for val in row:
            brightness = min(9, val * 10 // 64) if val > 0 else 0
            line += chars[brightness] * 2
        lines.append(line)
    return '\n'.join(lines)


def visualize_samples_from_npy(npy_path: str, palette: list, scale: int = 8, output: str = None):
    """Visualize samples saved during training (.npy grid files)."""
    data = np.load(npy_path)
    n_sprites = data.shape[0]
    cols = min(4, n_sprites)
    rows = (n_sprites + cols - 1) // cols

    if HAS_PIL:
        sprite_px = SPRITE_SIZE * scale
        padding = 4
        total_w = cols * (sprite_px + padding) + padding
        total_h = rows * (sprite_px + padding) + padding
        bg = (15, 15, 25)
        grid_img = Image.new('RGB', (total_w, total_h), bg)

        for i in range(n_sprites):
            sprite = data[i]
            img = sprite_to_image(sprite, palette, scale=scale, bg_color=bg)
            r = i // cols
            c = i % cols
            x = padding + c * (sprite_px + padding)
            y = padding + r * (sprite_px + padding)
            grid_img.paste(img, (x, y))

        if output:
            grid_img.save(output)
            print(f"Saved grid to {output}")
        else:
            grid_img.show()
    else:
        for i in range(min(8, n_sprites)):
            print(f"\n--- Sprite {i} ---")
            print(sprite_to_ascii(data[i]))


def main():
    parser = argparse.ArgumentParser(description='Visualize PixelLLM sprites')
    sub = parser.add_subparsers(dest='command')

    gen = sub.add_parser('generate', help='Generate sample grid from checkpoint')
    gen.add_argument('checkpoint', type=str, help='Model checkpoint path')
    gen.add_argument('--output', type=str, default='sample_grid.png')
    gen.add_argument('--temperature', type=float, default=0.5)
    gen.add_argument('--scale', type=int, default=8)
    gen.add_argument('--seed', type=int, default=42)
    gen.add_argument('--device', type=str, default='cpu')

    viz = sub.add_parser('npy', help='Visualize .npy sample file')
    viz.add_argument('npy_path', type=str, help='.npy file path')
    viz.add_argument('--output', type=str, default=None)
    viz.add_argument('--scale', type=int, default=8)

    asc = sub.add_parser('ascii', help='ASCII preview from checkpoint')
    asc.add_argument('checkpoint', type=str, help='Model checkpoint path')
    asc.add_argument('--zone', type=int, default=0)
    asc.add_argument('--category', type=int, default=0)
    asc.add_argument('--temperature', type=float, default=0.5)
    asc.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    palette = load_palette()

    if args.command == 'generate':
        import torch
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model = PixelLLM()
        model.load_state_dict(ckpt['model'])
        model.eval()
        grid_img = generate_sample_grid(model, palette, temperature=args.temperature,
                                        scale=args.scale, seed_base=args.seed, device=args.device)
        grid_img.save(args.output)
        print(f"Saved grid to {args.output}")

    elif args.command == 'npy':
        visualize_samples_from_npy(args.npy_path, palette, scale=args.scale, output=args.output)

    elif args.command == 'ascii':
        import torch
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model = PixelLLM()
        model.load_state_dict(ckpt['model'])
        model.eval()
        sprite = generate_sprite(model, zone=args.zone, category=args.category,
                                temperature=args.temperature, seed=args.seed)
        print(sprite_to_ascii(sprite))

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
