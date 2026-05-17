"""PixelLLM — Sprite Sheet Splitter (pre-pass for the quality filter)

Most pixel-art assets on OpenGameArt are sprite *sheets*, not single sprites.
filter_sprites.py judges one sprite at a time, so feeding it whole sheets throws
away nearly all of them ("too large", "multiple disconnected pieces"). This
pre-pass cuts sheets into individual frames first.

Per image:
  - undo nearest-neighbour upscaling (shared with filter_sprites)
  - if it's already small enough to be one sprite, copy it through unchanged
  - else try regular-grid extraction (common cell sizes that divide the image)
  - else fall back to connected-component extraction
  - write each frame to the output directory

Run filter_sprites.py on the output. Junk frames (tiles, blank cells, fused
crops) are the filter's problem, not this script's; over-extraction here is
fine because the filter is the backstop.

Usage:
  python split_sheets.py --in data/corpus_build/raw --out data/corpus_build/frames
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from filter_sprites import (  # noqa: E402
    IMAGE_EXTENSIONS, load_rgba, _largest_constant_block_factor, downsample_blocks,
    background_color,
)

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

try:
    from PIL import Image
except ImportError:
    print("Pillow required: pip install Pillow")
    sys.exit(1)


GRID_CELL_SIZES = (16, 24, 32, 48, 64)
SINGLE_SPRITE_MAX = 64       # images this small (longest side) are passed through
MAX_FRAMES_PER_SHEET = 80    # a character sheet has tens of frames; more = a tileset
MAX_GRID_CELLS = 200         # if a grid layout has more cells than this it's a tileset, skip
CC_MIN_DIM = 6
CC_MAX_DIM = 96


def non_bg_mask(rgba: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels that are not the background.

    Uses transparency if present, otherwise distance from the dominant corner
    colour. (This is a simpler test than the filter's corner flood-fill — here
    we only need a rough subject mask to find frame boundaries.)"""
    bg_rgb, has_alpha = background_color(rgba)
    if has_alpha:
        return rgba[:, :, 3] >= 128
    diff = rgba[:, :, :3].astype(np.int16) - bg_rgb[None, None, :]
    return ~np.all(np.abs(diff) <= 12, axis=2)


def cell_is_used(cell_mask: np.ndarray, min_frac: float = 0.04) -> bool:
    return cell_mask.mean() >= min_frac


def best_grid(rgba: np.ndarray, mask: np.ndarray) -> int | None:
    """Pick a cell size that best explains the image as a grid of frames.
    Returns the cell size, or None if no grid layout looks plausible."""
    h, w = rgba.shape[:2]
    best_size = None
    best_score = 1   # need at least 2 used cells to bother
    for c in GRID_CELL_SIZES:
        if w % c or h % c:
            continue
        cols, rows = w // c, h // c
        if cols * rows < 2 or cols * rows > MAX_GRID_CELLS:
            continue
        used = 0
        for r in range(rows):
            for q in range(cols):
                if cell_is_used(mask[r * c:(r + 1) * c, q * c:(q + 1) * c]):
                    used += 1
        # Favour layouts that fill many cells; on a tie, the larger cell wins
        # (extract whole creatures rather than slicing them up).
        if used > best_score or (used == best_score and best_size is not None and c > best_size):
            best_score, best_size = used, c
    return best_size


def extract_grid(rgba: np.ndarray, mask: np.ndarray, c: int) -> list[np.ndarray]:
    h, w = rgba.shape[:2]
    out = []
    for r in range(h // c):
        for q in range(w // c):
            cm = mask[r * c:(r + 1) * c, q * c:(q + 1) * c]
            if cell_is_used(cm):
                out.append(rgba[r * c:(r + 1) * c, q * c:(q + 1) * c].copy())
    return out


def _components_bfs(mask: np.ndarray):
    """Yield (y0, y1, x0, x1) bounding boxes of 4-connected components.
    scipy fast path with a pure-Python fallback."""
    h, w = mask.shape
    if _ndi is not None:
        labels, n = _ndi.label(mask)
        for sl in _ndi.find_objects(labels):
            if sl is None:
                continue
            ys, xs = sl
            yield ys.start, ys.stop, xs.start, xs.stop
        return
    seen = np.zeros((h, w), dtype=bool)
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            ys_min = ys_max = sy
            xs_min = xs_max = sx
            q: deque[tuple[int, int]] = deque([(sy, sx)])
            seen[sy, sx] = True
            while q:
                cy, cx = q.popleft()
                ys_min, ys_max = min(ys_min, cy), max(ys_max, cy)
                xs_min, xs_max = min(xs_min, cx), max(xs_max, cx)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            yield ys_min, ys_max + 1, xs_min, xs_max + 1


def extract_components(rgba: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Extract components only if the image really looks like a sprite sheet:
    several similarly-sized, roughly-square islands. A lone irregular blob in a
    big image (a chunk of an illustration, a detached limb) is rejected — that
    was the main junk source in the first pass."""
    h, w = mask.shape
    boxes = []
    for y0, y1, x0, x1 in _components_bfs(mask):
        bh, bw = y1 - y0, x1 - x0
        if not (CC_MIN_DIM <= bh <= CC_MAX_DIM and CC_MIN_DIM <= bw <= CC_MAX_DIM):
            continue
        if max(bh, bw) / max(1, min(bh, bw)) > 2.5:   # too elongated to be a frame
            continue
        boxes.append((y0, y1, x0, x1, bh * bw))
    if len(boxes) < 3:
        return []
    areas = sorted(b[4] for b in boxes)
    med = areas[len(areas) // 2]
    keep = [b for b in boxes if 0.35 * med <= b[4] <= 3.0 * med]
    if len(keep) < 3:
        return []
    out = []
    for y0, y1, x0, x1, _ in keep:
        yy0, yy1 = max(0, y0 - 1), min(h, y1 + 1)
        xx0, xx1 = max(0, x0 - 1), min(w, x1 + 1)
        out.append(rgba[yy0:yy1, xx0:xx1].copy())
    return out


def save_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr, 'RGBA').save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description='Split sprite sheets into individual frames')
    ap.add_argument('--in', dest='in_dir', required=True)
    ap.add_argument('--out', dest='out_dir', required=True)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_in = n_passthrough = n_grid = n_cc = n_frames = n_skipped = 0
    for p in sorted(in_dir.rglob('*')):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        if any(part in ('_report', 'report') for part in p.parts):
            continue
        n_in += 1
        rgba = load_rgba(p)
        if rgba is None:
            n_skipped += 1
            continue
        rgba = downsample_blocks(rgba, _largest_constant_block_factor(rgba))
        h, w = rgba.shape[:2]
        stem = p.stem[:90]

        # Already sprite-sized: pass through unchanged.
        if max(h, w) <= SINGLE_SPRITE_MAX:
            save_png(rgba, out_dir / f"{stem}.png")
            n_passthrough += 1
            n_frames += 1
            continue

        mask = non_bg_mask(rgba)
        if mask.sum() == 0:
            n_skipped += 1
            continue

        c = best_grid(rgba, mask)
        if c is not None:
            frames = extract_grid(rgba, mask, c)
            tag = f"g{c}"
            n_grid += 1
        else:
            frames = extract_components(rgba, mask)
            tag = "c"
            n_cc += 1

        if not frames:
            n_skipped += 1
            continue
        if len(frames) > MAX_FRAMES_PER_SHEET:
            frames = frames[:MAX_FRAMES_PER_SHEET]
        for i, fr in enumerate(frames):
            save_png(fr, out_dir / f"{stem}__{tag}_{i:04d}.png")
            n_frames += 1

    print(f"images in       : {n_in}")
    print(f"  passed through : {n_passthrough}")
    print(f"  grid-split     : {n_grid}")
    print(f"  component-split: {n_cc}")
    print(f"  unreadable/blank skipped: {n_skipped}")
    print(f"frames written  : {n_frames}  -> {out_dir}")
    print()
    print("Next: python data/sources/filter_sprites.py --in", out_dir, "--calibrate")


if __name__ == '__main__':
    main()
