"""PixelLLM — Normalise accepted sprites to a fixed 32x32 canvas.

The filtered corpus is RGBA at mixed native sizes (16, 24, 32, 48, 64, and a
tail of irregular sizes). The trainer wants a fixed SPRITE_SIZE grid, and the
CLIP pass downstream wants a consistent input, so everything funnels through
here first.

Rule per sprite:
  - tight-crop to the non-transparent bounding box
  - if it fits in SPRITE_SIZE x SPRITE_SIZE, centre it on a transparent canvas
  - if it's larger, scale down (nearest-neighbour, preserving aspect) until it
    fits, then centre it
Nearest-neighbour only — no blurring, the palette discipline matters more than
a few lost pixels.

Usage:
  python normalize_sprites.py --in data/corpus_build/accepted --out data/corpus_build/normalized
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("Pillow required: pip install Pillow")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from pixelllm.config import SPRITE_SIZE   # noqa: E402

IMAGE_EXTENSIONS = {'.png', '.gif', '.bmp', '.webp'}


def tight_crop(rgba: np.ndarray) -> np.ndarray | None:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha >= 128)
    if len(ys) == 0:
        return None
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()


def fit_to_canvas(rgba: np.ndarray, size: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    if max(h, w) > size:
        # Scale down by the smallest integer-ish factor that fits, nearest.
        scale = size / max(h, w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = Image.fromarray(rgba, 'RGBA').resize((new_w, new_h), Image.NEAREST)
        rgba = np.array(img, dtype=np.uint8)
        h, w = rgba.shape[:2]
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    y0 = (size - h) // 2
    x0 = (size - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = rgba
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description='Normalise sprites to a fixed square canvas')
    ap.add_argument('--in', dest='in_dir', required=True)
    ap.add_argument('--out', dest='out_dir', required=True)
    ap.add_argument('--size', type=int, default=SPRITE_SIZE)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_blank = 0
    for p in sorted(in_dir.rglob('*')):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        if p.name.startswith('._') or any(part in ('_report', 'report') for part in p.parts):
            continue
        n_in += 1
        try:
            rgba = np.array(Image.open(p).convert('RGBA'), dtype=np.uint8)
        except Exception:
            continue
        cropped = tight_crop(rgba)
        if cropped is None:
            n_blank += 1
            continue
        out = fit_to_canvas(cropped, args.size)
        Image.fromarray(out, 'RGBA').save(out_dir / f"{p.stem[:100]}.png")
        n_out += 1

    print(f"in            : {n_in}")
    print(f"normalised    : {n_out}  ({args.size}x{args.size}) -> {out_dir}")
    print(f"blank skipped : {n_blank}")


if __name__ == '__main__':
    main()
