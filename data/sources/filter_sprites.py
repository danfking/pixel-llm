"""PixelLLM — Automated Sprite Quality Filter

The original data iterations failed because "is this a usable sprite?" was
checked with two trivial rules (>=15% filled, >=3 colours). That let through
downscaled photos, half-cropped characters, fused multi-subject crops and
texture tiles. This module replaces that gate with a battery of cheap, fully
automated tests so a large messy dump of candidate images can be reduced to a
corpus whose survivors are real pixel art — without a human reviewing every
image.

The human still calibrates the *filter*: run with --calibrate, look at the
contact sheets of accepted and rejected-by-reason samples, adjust thresholds,
repeat. One afternoon of that buys a trustworthy corpus.

Pipeline per image:
  1. Load as RGBA.
  2. Detect and undo nearest-neighbour upscaling (e.g. 32x32 art saved at 256x256).
  3. Establish the background (alpha, else dominant corner colour).
  4. Run quality tests:
       - native size and aspect sanity
       - colour-count gate (pixel art uses few colours; photos use hundreds)
       - rare-colour fraction (anti-aliasing halos -> many one-off colours)
       - flat-neighbour fraction (pixel art has hard 1px edges; photos are smooth)
       - background isolation by corner flood-fill (busy bg -> it's a scene, not a sprite)
       - single connected subject (fused/partial crops fail)
       - foreground fill ratio (too sparse -> noise; too full -> texture tile)
       - perceptual-hash de-duplication (drop near-identical frames)
  5. Write accepted images at native resolution + a JSON manifest + report PNGs.

Usage:
  python filter_sprites.py --in data/raw_candidates --out data/filtered
  python filter_sprites.py --in data/raw_candidates --calibrate   # report only, no output set
"""

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("Pillow required: pip install Pillow")
    sys.exit(1)

# Don't choke on (or warn about) huge tileset/background images — we want them
# to fail cleanly and be skipped, not raise DecompressionBombWarning spam.
Image.MAX_IMAGE_PIXELS = 64 * 1024 * 1024

try:
    from scipy import ndimage as _ndi   # fast connected components / labelling
except ImportError:
    _ndi = None


IMAGE_EXTENSIONS = {'.png', '.gif', '.bmp', '.webp', '.jpg', '.jpeg'}


# --------------------------------------------------------------------------
# Thresholds — these are the knobs you calibrate against the contact sheets.
# --------------------------------------------------------------------------

class Thresholds:
    # Native resolution after un-upscaling
    min_side = 8
    max_side = 128
    max_aspect = 3.0          # longest side / shortest side

    # Colour count among non-background pixels.
    # min_colors = 2 keeps 1-bit / two-tone pixel art (very common in CC0 packs)
    # and only drops pure single-colour silhouettes, which carry no internal detail.
    min_colors = 2
    max_colors = 96
    max_color_frac = 0.20     # unique colours / foreground pixel count

    # Anti-aliasing proxy: colours used by <= rare_count fg pixels
    rare_count = 2
    max_rare_color_frac = 0.45   # fraction of distinct fg colours that are "rare"

    # Gradient/3D-render proxy: a foreground colour is "blended" if some other
    # foreground colour sits within near_delta on every RGB channel. Hand-drawn
    # pixel art uses deliberately spaced ramps; gradients and renders are full
    # of near-twin colours. Only enforced once there are >= near_min_colors
    # colours, so small flat palettes are never flagged.
    near_delta = 10
    near_min_colors = 12
    max_near_color_frac = 0.80

    # Hard-edge proxy: of all 4-neighbour pairs that touch the foreground,
    # the fraction where both pixels are exactly equal.
    min_flat_neighbour_frac = 0.30

    # Background isolation: fraction of the image reachable as background by
    # flood-fill from the four corners.
    min_bg_frac = 0.08

    # Single subject: largest connected foreground component / all foreground.
    min_largest_component_frac = 0.55

    # Foreground fill: foreground pixels / total image pixels.
    min_fg_frac = 0.06
    max_fg_frac = 0.92
    # And within the subject's bounding box.
    min_bbox_fill = 0.18
    # Solid rectangular fill = a texture/tile, not a sprite: the subject fills
    # almost all of its bounding box AND covers most of the image.
    texture_bbox_fill = 0.88
    texture_fg_frac = 0.60

    # De-duplication: 64-bit average-hash Hamming distance considered a dup.
    dup_hamming = 4


# --------------------------------------------------------------------------
# Loading and un-upscaling
# --------------------------------------------------------------------------

def load_rgba(path: Path) -> np.ndarray | None:
    """Load an image as an (H, W, 4) uint8 array, or None on failure."""
    try:
        img = Image.open(path)
        # Animated GIF/WebP: take the first frame.
        if getattr(img, 'is_animated', False):
            img.seek(0)
        img = img.convert('RGBA')
    except Exception as e:
        print(f"  cannot open {path.name}: {e}")
        return None
    return np.array(img, dtype=np.uint8)


def _largest_constant_block_factor(arr: np.ndarray, max_factor: int = 32) -> int:
    """Largest f such that the image splits into f x f blocks of one colour.

    This detects nearest-neighbour upscaling (32x32 art saved at 256x256).
    Returns 1 if no such block structure exists.
    """
    h, w = arr.shape[:2]
    best = 1
    for f in range(2, max_factor + 1):
        if h % f != 0 or w % f != 0:
            continue
        # Reshape into blocks and check each block is constant.
        blocks = arr.reshape(h // f, f, w // f, f, arr.shape[2])
        # Compare every pixel in a block to that block's top-left pixel.
        ref = blocks[:, 0:1, :, 0:1, :]
        if np.all(blocks == ref):
            best = f
    return best


def downsample_blocks(arr: np.ndarray, f: int) -> np.ndarray:
    """Collapse each f x f block to its top-left pixel."""
    if f <= 1:
        return arr
    h, w = arr.shape[:2]
    return arr[: h - h % f : f, : w - w % f : f, :].copy()


# --------------------------------------------------------------------------
# Background and foreground
# --------------------------------------------------------------------------

def background_color(rgba: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (bg_rgb, has_alpha_bg).

    If the image has meaningful transparency, the background is "transparent"
    and we report has_alpha_bg=True (bg_rgb is then unused for matching).
    Otherwise the background is the most common colour among the four corners.
    """
    alpha = rgba[:, :, 3]
    if (alpha < 128).mean() > 0.05:
        return np.array([0, 0, 0], dtype=np.int16), True

    h, w = rgba.shape[:2]
    corners = [rgba[0, 0, :3], rgba[0, w - 1, :3],
               rgba[h - 1, 0, :3], rgba[h - 1, w - 1, :3]]
    # Pick the corner colour that appears most often across the four corners.
    corners = [tuple(int(c) for c in cc) for cc in corners]
    best = max(set(corners), key=corners.count)
    return np.array(best, dtype=np.int16), False


def background_mask_floodfill(rgba: np.ndarray, bg_rgb: np.ndarray,
                              has_alpha_bg: bool, tol: int = 12) -> np.ndarray:
    """Boolean mask of pixels reachable as background from the image corners.

    A clean sprite sits on a uniform/transparent field that floods from the
    edges. A busy scene does not.
    """
    h, w = rgba.shape[:2]
    if has_alpha_bg:
        bgish = rgba[:, :, 3] < 128
    else:
        diff = rgba[:, :, :3].astype(np.int16) - bg_rgb[None, None, :]
        bgish = np.all(np.abs(diff) <= tol, axis=2)

    if _ndi is not None:
        labels, n = _ndi.label(bgish)   # 4-connectivity by default
        if n == 0:
            return np.zeros((h, w), dtype=bool)
        border = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        keep = set(int(v) for v in np.unique(border) if v != 0)
        if not keep:
            return np.zeros((h, w), dtype=bool)
        return np.isin(labels, list(keep))

    # Fallback: BFS flood-fill from the four edges.
    reached = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for y in range(h):
        for x in (0, w - 1):
            if bgish[y, x] and not reached[y, x]:
                reached[y, x] = True
                q.append((y, x))
    for x in range(w):
        for y in (0, h - 1):
            if bgish[y, x] and not reached[y, x]:
                reached[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and bgish[ny, nx] and not reached[ny, nx]:
                reached[ny, nx] = True
                q.append((ny, nx))
    return reached


def connected_components(mask: np.ndarray) -> list[int]:
    """Sizes of 4-connected components of a boolean mask, largest first."""
    if mask.sum() == 0:
        return [0]
    if _ndi is not None:
        labels, n = _ndi.label(mask)
        if n == 0:
            return [0]
        sizes = np.bincount(labels.ravel())[1:]   # drop background label 0
        return sorted((int(s) for s in sizes), reverse=True)

    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    sizes: list[int] = []
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            size = 0
            q: deque[tuple[int, int]] = deque([(sy, sx)])
            seen[sy, sx] = True
            while q:
                cy, cx = q.popleft()
                size += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            sizes.append(size)
    sizes.sort(reverse=True)
    return sizes


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def average_hash(rgba: np.ndarray) -> int:
    """64-bit average hash of the image (for near-duplicate detection)."""
    img = Image.fromarray(rgba, mode='RGBA').convert('L').resize((8, 8), Image.BILINEAR)
    a = np.array(img, dtype=np.float32)
    bits = (a > a.mean()).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


def flat_neighbour_fraction(rgba: np.ndarray, fg: np.ndarray) -> float:
    """Of horizontal+vertical neighbour pairs that touch the foreground,
    the fraction where the two pixels are exactly equal in RGB.

    Pixel art: high (large flat regions, 1px hard transitions).
    Downscaled photo: low (everything is a gradient)."""
    rgb = rgba[:, :, :3].astype(np.int32)
    # Encode RGB into a single int per pixel for fast equality.
    code = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]

    total = 0
    equal = 0
    # Horizontal pairs
    a, b = code[:, :-1], code[:, 1:]
    touch = fg[:, :-1] | fg[:, 1:]
    total += int(touch.sum())
    equal += int(((a == b) & touch).sum())
    # Vertical pairs
    a, b = code[:-1, :], code[1:, :]
    touch = fg[:-1, :] | fg[1:, :]
    total += int(touch.sum())
    equal += int(((a == b) & touch).sum())
    if total == 0:
        return 0.0
    return equal / total


def near_color_fraction(uniq_codes: np.ndarray, delta: int) -> float:
    """Fraction of distinct colours that have another distinct colour within
    `delta` on every RGB channel. High for gradients / 3D renders; low for
    deliberately-spaced pixel-art ramps."""
    n = len(uniq_codes)
    if n < 2:
        return 0.0
    r = (uniq_codes >> 16) & 0xFF
    g = (uniq_codes >> 8) & 0xFF
    b = uniq_codes & 0xFF
    rgb = np.stack([r, g, b], axis=1).astype(np.int16)   # (n, 3)
    # Pairwise Chebyshev distance; n is small (<= a few hundred) so O(n^2) is fine.
    d = np.abs(rgb[:, None, :] - rgb[None, :, :]).max(axis=2)
    np.fill_diagonal(d, 999)
    has_near = (d <= delta).any(axis=1)
    return float(has_near.mean())


def analyse(path: Path, th: Thresholds) -> dict:
    """Run the full battery on one image. Returns a record with metrics,
    a verdict ('accept' / 'reject'), reasons, and the cleaned native-res array."""
    rec: dict = {'file': path.name, 'verdict': 'reject', 'reasons': []}

    rgba = load_rgba(path)
    if rgba is None:
        rec['reasons'].append('unreadable')
        return rec

    factor = _largest_constant_block_factor(rgba)
    rgba = downsample_blocks(rgba, factor)
    rec['upscale_factor'] = factor
    h, w = rgba.shape[:2]
    rec['native_size'] = [int(w), int(h)]

    # Size / aspect sanity
    if min(h, w) < th.min_side or max(h, w) > th.max_side:
        rec['reasons'].append(f'size {w}x{h} out of [{th.min_side},{th.max_side}]')
    aspect = max(h, w) / max(1, min(h, w))
    rec['aspect'] = round(aspect, 2)
    if aspect > th.max_aspect:
        rec['reasons'].append(f'aspect {aspect:.2f} > {th.max_aspect}')

    # Background / foreground
    bg_rgb, has_alpha_bg = background_color(rgba)
    rec['has_alpha_bg'] = has_alpha_bg
    bg_mask = background_mask_floodfill(rgba, bg_rgb, has_alpha_bg)
    bg_frac = float(bg_mask.mean())
    rec['bg_frac'] = round(bg_frac, 4)
    if bg_frac < th.min_bg_frac:
        rec['reasons'].append(f'bg_frac {bg_frac:.3f} < {th.min_bg_frac} (busy/edge-to-edge)')

    fg = ~bg_mask
    fg_frac = float(fg.mean())
    rec['fg_frac'] = round(fg_frac, 4)
    if fg_frac < th.min_fg_frac:
        rec['reasons'].append(f'fg_frac {fg_frac:.3f} < {th.min_fg_frac} (too sparse)')
    if fg_frac > th.max_fg_frac:
        rec['reasons'].append(f'fg_frac {fg_frac:.3f} > {th.max_fg_frac} (texture tile)')

    fg_pixels = int(fg.sum())

    # Connected-subject test
    if fg_pixels > 0:
        comps = connected_components(fg)
        largest_frac = comps[0] / fg_pixels
        rec['n_components'] = len(comps)
        rec['largest_component_frac'] = round(largest_frac, 4)
        if largest_frac < th.min_largest_component_frac:
            rec['reasons'].append(
                f'largest_component_frac {largest_frac:.3f} < {th.min_largest_component_frac} '
                f'(fused/partial/speckled)')

        # Bounding-box fill
        ys, xs = np.where(fg)
        bh = ys.max() - ys.min() + 1
        bw = xs.max() - xs.min() + 1
        bbox_fill = fg_pixels / (bh * bw)
        rec['bbox_fill'] = round(bbox_fill, 4)
        if bbox_fill < th.min_bbox_fill:
            rec['reasons'].append(f'bbox_fill {bbox_fill:.3f} < {th.min_bbox_fill}')
        if bbox_fill > th.texture_bbox_fill and fg_frac > th.texture_fg_frac:
            rec['reasons'].append(
                f'solid block: bbox_fill {bbox_fill:.3f} & fg_frac {fg_frac:.3f} (texture/tile)')

    # Colour stats on the foreground
    if fg_pixels > 0:
        fg_rgb = rgba[:, :, :3][fg]
        codes = (fg_rgb[:, 0].astype(np.int32) << 16) | (fg_rgb[:, 1].astype(np.int32) << 8) | fg_rgb[:, 2].astype(np.int32)
        uniq, counts = np.unique(codes, return_counts=True)
        n_colors = int(len(uniq))
        rec['n_colors'] = n_colors
        if n_colors < th.min_colors:
            rec['reasons'].append(f'n_colors {n_colors} < {th.min_colors}')
        if n_colors > th.max_colors:
            rec['reasons'].append(f'n_colors {n_colors} > {th.max_colors} (photo-like)')
        color_frac = n_colors / fg_pixels
        rec['color_frac'] = round(color_frac, 4)
        if color_frac > th.max_color_frac:
            rec['reasons'].append(f'color_frac {color_frac:.3f} > {th.max_color_frac} (photo-like)')

        rare = int((counts <= th.rare_count).sum())
        rare_frac = rare / n_colors
        rec['rare_color_frac'] = round(rare_frac, 4)
        if rare_frac > th.max_rare_color_frac:
            rec['reasons'].append(f'rare_color_frac {rare_frac:.3f} > {th.max_rare_color_frac} (anti-aliasing)')

        if n_colors >= th.near_min_colors:
            near_frac = near_color_fraction(uniq, th.near_delta)
            rec['near_color_frac'] = round(near_frac, 4)
            if near_frac > th.max_near_color_frac:
                rec['reasons'].append(
                    f'near_color_frac {near_frac:.3f} > {th.max_near_color_frac} (gradient/render)')
    else:
        rec['n_colors'] = 0

    # Hard-edge proxy
    flat = flat_neighbour_fraction(rgba, fg)
    rec['flat_neighbour_frac'] = round(flat, 4)
    if flat < th.min_flat_neighbour_frac:
        rec['reasons'].append(f'flat_neighbour_frac {flat:.3f} < {th.min_flat_neighbour_frac} (soft gradients)')

    rec['ahash'] = average_hash(rgba)
    rec['_array'] = rgba  # carried for output + contact sheets; stripped from JSON

    if not rec['reasons']:
        rec['verdict'] = 'accept'
    return rec


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def _checkerboard(size: int, square: int = 6,
                  a=(150, 150, 150), b=(110, 110, 110)) -> Image.Image:
    """A neutral checkerboard so transparent regions read as transparent."""
    arr = np.empty((size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    mask = ((yy // square) + (xx // square)) % 2 == 0
    arr[mask] = a
    arr[~mask] = b
    return Image.fromarray(arr, 'RGB')


def contact_sheet(records: list[dict], out_path: Path, cols: int = 12,
                  cell: int = 48, title: str = '') -> None:
    """Render a grid of sprites (nearest-neighbour upscale, composited over a
    checkerboard so transparency is visible) to a PNG."""
    if not records:
        return
    n = len(records)
    rows = (n + cols - 1) // cols
    pad = 3
    W = cols * (cell + pad) + pad
    H = rows * (cell + pad) + pad
    canvas = np.full((H, W, 3), (24, 26, 32), dtype=np.uint8)
    for i, rec in enumerate(records):
        arr = rec.get('_array')
        if arr is None:
            continue
        sprite = Image.fromarray(arr, 'RGBA').resize((cell, cell), Image.NEAREST)
        bg = _checkerboard(cell).convert('RGBA')
        composed = Image.alpha_composite(bg, sprite).convert('RGB')
        t = np.array(composed, dtype=np.uint8)
        r, c = divmod(i, cols)
        y0 = pad + r * (cell + pad)
        x0 = pad + c * (cell + pad)
        canvas[y0:y0 + cell, x0:x0 + cell] = t
    Image.fromarray(canvas).save(out_path)
    print(f"  wrote {out_path}  ({n} tiles{', ' + title if title else ''})")


def dedup(records: list[dict], th: Thresholds) -> tuple[list[dict], int]:
    """Drop accepted records whose average hash is within dup_hamming of a
    kept one. Returns (kept, n_dropped).

    Two-stage: exact-hash dedup first (catches repeated idle frames and tile
    cells cheaply via a set), then fuzzy dedup on the survivors. The fuzzy pass
    is O(n^2) in the worst case, so we bucket by the top 8 bits of the hash to
    cut the comparison set; near-dups within Hamming 4 usually share that prefix.
    """
    n0 = len(records)
    # Stage 1: exact.
    seen_exact: set[int] = set()
    stage1: list[dict] = []
    for rec in records:
        h = rec['ahash']
        if h in seen_exact:
            continue
        seen_exact.add(h)
        stage1.append(rec)

    # Stage 2: fuzzy, bucketed.
    kept: list[dict] = []
    buckets: dict[int, list[int]] = {}
    for rec in stage1:
        h = rec['ahash']
        cand_buckets = {h >> 56, (h >> 56) ^ 1}   # tolerate a 1-bit flip in the prefix
        is_dup = False
        for b in cand_buckets:
            for k in buckets.get(b, ()):  # noqa: SIM110
                if hamming(h, k) <= th.dup_hamming:
                    is_dup = True
                    break
            if is_dup:
                break
        if is_dup:
            continue
        buckets.setdefault(h >> 56, []).append(h)
        kept.append(rec)
    return kept, n0 - len(kept)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def iter_images(root: Path):
    for p in sorted(root.rglob('*')):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        if p.name.startswith('._'):           # macOS AppleDouble metadata, not images
            continue
        # Skip our own report/output directories if they sit under the input.
        if any(part in ('_report', 'report') for part in p.parts):
            continue
        yield p


def main() -> None:
    ap = argparse.ArgumentParser(description='Automated sprite quality filter')
    ap.add_argument('--in', dest='in_dir', required=True, help='Directory of candidate images (searched recursively)')
    ap.add_argument('--out', dest='out_dir', default=None, help='Where to write accepted PNGs + manifest')
    ap.add_argument('--calibrate', action='store_true', help='Report only: write contact sheets, no accepted set')
    ap.add_argument('--report-dir', default=None, help='Where to write contact sheets (default: <out>/report or <in>/_report)')
    ap.add_argument('--limit', type=int, default=0, help='Process at most N images (0 = all)')
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.is_dir():
        print(f"not a directory: {in_dir}")
        sys.exit(1)

    th = Thresholds()
    records: list[dict] = []
    for i, path in enumerate(iter_images(in_dir)):
        if args.limit and i >= args.limit:
            break
        records.append(analyse(path, th))

    accepted = [r for r in records if r['verdict'] == 'accept']
    rejected = [r for r in records if r['verdict'] == 'reject']

    # De-duplicate the accepted set.
    accepted, n_dup = dedup(accepted, th)

    def reason_key(rec: dict) -> str:
        """Stable bucket name for a record's primary failure (numbers masked)."""
        if not rec.get('reasons'):
            return 'unknown'
        return re.sub(r'[-\d.]+', '#', rec['reasons'][0]).strip()

    # --- Summary ---
    print()
    print(f"scanned   : {len(records)}")
    print(f"accepted  : {len(accepted)}  (after dropping {n_dup} near-duplicates)")
    print(f"rejected  : {len(rejected)}")
    reason_tally: dict[str, int] = {}
    for r in rejected:
        reason_tally[reason_key(r)] = reason_tally.get(reason_key(r), 0) + 1
    for key, cnt in sorted(reason_tally.items(), key=lambda kv: -kv[1]):
        print(f"  {cnt:>5}  reject: {key}")

    # --- Report ---
    if args.report_dir:
        report_dir = Path(args.report_dir)
    elif args.out_dir:
        report_dir = Path(args.out_dir) / 'report'
    else:
        report_dir = in_dir / '_report'
    report_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(0)

    def sample(recs: list[dict], k: int) -> list[dict]:
        if len(recs) <= k:
            return recs
        idx = rng.choice(len(recs), size=k, replace=False)
        return [recs[i] for i in sorted(idx)]

    contact_sheet(sample(accepted, 288), report_dir / 'accepted.png', title='random accepted')
    # Rejected, grouped by primary reason.
    by_reason: dict[str, list[dict]] = {}
    for r in rejected:
        by_reason.setdefault(reason_key(r), []).append(r)
    for i, (key, recs) in enumerate(sorted(by_reason.items(), key=lambda kv: -len(kv[1]))):
        safe = re.sub(r'[^a-z0-9]+', '_', key.lower()).strip('_')[:40] or f'r{i}'
        contact_sheet(sample(recs, 144), report_dir / f'rejected_{i:02d}_{safe}.png', title=key)

    # --- Manifest + accepted output ---
    def strip(r: dict) -> dict:
        return {k: v for k, v in r.items() if k != '_array'}

    manifest = {
        'thresholds': {k: getattr(th, k) for k in dir(th) if not k.startswith('_')},
        'scanned': len(records),
        'accepted': len(accepted),
        'rejected': len(rejected),
        'near_duplicates_dropped': n_dup,
        'records': [strip(r) for r in records],
    }
    manifest_path = report_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest  : {manifest_path}")

    if args.calibrate or not args.out_dir:
        print("\ncalibrate mode: no accepted set written. Inspect the contact sheets, "
              "tune Thresholds, re-run. Add --out <dir> to write the corpus.")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(accepted):
        arr = rec['_array']
        Image.fromarray(arr, 'RGBA').save(out_dir / f"{i:06d}.png")
    print(f"accepted set written to {out_dir}  ({len(accepted)} PNGs at native resolution)")


if __name__ == '__main__':
    main()
