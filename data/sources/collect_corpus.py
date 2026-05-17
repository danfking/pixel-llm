"""PixelLLM — CC0 Sprite Corpus Collector

Pulls CC0 2D-art assets from the nyuuzyou/OpenGameArt-CC0 dataset on Hugging
Face (metadata parquet + asset files hosted on opengameart.org), keeps the rows
that look like single-subject pixel-art sprites, downloads and unpacks them, and
drops every image into a raw candidates directory.

This is layer 1 of the data plan: trust by provenance (everything here is CC0,
hand-made game art). Layer 2 is filter_sprites.py, which decides which of these
images are actually clean sprites. Run that next on the output directory.

The metadata filter here is deliberately coarse. Its only job is to skip the
obvious non-sprites (fonts, tilesets, isometric terrain, UI/HUD, icons, cursors,
backgrounds, textures) so we don't waste bandwidth. Quality judgment is the
filter's job, not this script's.

Usage:
  python collect_corpus.py --out data/corpus_build/raw
  python collect_corpus.py --out data/corpus_build/raw --max-assets 40   # trial run
"""

import argparse
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ImportError:
    print("pandas + pyarrow required: pip install pandas pyarrow")
    sys.exit(1)

try:
    import requests
except ImportError:
    print("requests required: pip install requests")
    sys.exit(1)


PARQUET_URL = "https://huggingface.co/api/datasets/nyuuzyou/OpenGameArt-CC0/parquet/default/2d_art/0.parquet"

USER_AGENT = "PixelLLM-CorpusCollector/1.0 (ML training data; CC0 assets; respects opengameart.org)"

IMAGE_EXTS = {'.png', '.gif', '.bmp', '.webp'}
ARCHIVE_EXTS = {'.zip'}

# Words that, in tags / title / collections, mean "probably a sprite of a thing".
POSITIVE = {
    'sprite', 'sprites', 'spritesheet', 'sprite sheet', 'pixel art', 'pixelart',
    'character', 'characters', 'creature', 'creatures', 'monster', 'monsters',
    'enemy', 'enemies', 'animal', 'animals', 'hero', 'player', 'npc', 'rpg',
    'boss', 'critter', 'mob', '16x16', '24x24', '32x32', '48x48', 'lpc',
}

# Content we don't want to download or train on at all (CC0 includes some
# historical-flag and symbol assets). Any hit here disqualifies the asset.
BLOCKLIST = {
    'nazi', 'swastika', 'reich', 'wehrmacht', 'hitler', 'fascist',
    'world war', 'wwii', 'ww2', 'confederate',
    'flag', 'flags', 'banner of', 'coat of arms',
    'crucifix', 'religious', 'political', 'propaganda', 'gore', 'nsfw',
}

# Words that mean "skip this asset entirely".
NEGATIVE = {
    'font', 'fonts', 'typeface', 'letters', 'numbers', 'alphabet',
    'tileset', 'tilesets', 'tilemap', 'tiles', 'tile', 'terrain', 'autotile',
    'background', 'backgrounds', 'parallax', 'skybox', 'wallpaper',
    'gui', 'ui', 'hud', 'button', 'buttons', 'menu', 'panel', 'frame', 'skin',
    'icon', 'icons', 'cursor', 'cursors', 'logo', 'banner', 'emote', 'emoji',
    'isometric', 'hexagon', 'hex tiles',
    'texture', 'textures', 'pattern', 'patterns', 'seamless', 'material',
    'portrait', 'portraits', 'avatar', 'face', 'faces', 'smiley',
    'particle', 'particles', 'effect', 'effects', 'fx', 'shader',
    'normal map', 'normalmap', 'concept', 'mockup', 'screenshot',
}


def _norm_terms(row) -> set[str]:
    """Lowercase bag of words from tags, title and collections."""
    bits: list[str] = []
    for field in ('tags', 'collections'):
        v = row.get(field)
        if v is not None and len(v):
            bits.extend(str(x).lower() for x in v)
    title = str(row.get('title', '')).lower()
    bits.append(title)
    # Split everything into words too, so "32x32" / "pixel-art" match loosely.
    text = ' '.join(bits)
    words = set(re.findall(r"[a-z0-9]+x[a-z0-9]+|[a-z]+", text))
    # Keep multi-word phrases as-is, plus single words.
    return set(bits) | words | {title}


def is_candidate_row(row) -> bool:
    terms = _norm_terms(row)
    blob = ' '.join(terms)
    if any(bad in blob for bad in BLOCKLIST):
        return False
    if any(neg in blob for neg in NEGATIVE):
        # A negative term anywhere is disqualifying. Tilesets/fonts/UI are
        # never what we want and tend to dominate otherwise.
        return False
    return any(pos in blob for pos in POSITIVE)


def fetch_parquet(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"using cached {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading metadata parquet -> {dest}")
    r = requests.get(PARQUET_URL, headers={'User-Agent': USER_AGENT}, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def download(url: str, timeout: int = 30) -> bytes | None:
    try:
        r = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=timeout)
        if r.status_code == 200 and r.content:
            return r.content
        print(f"    HTTP {r.status_code} for {url}")
    except Exception as e:
        print(f"    download error {url}: {e}")
    return None


def safe_stem(s: str) -> str:
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', s).strip('_')
    return s[:80] or 'asset'


def save_images_from_archive(blob: bytes, out_dir: Path, prefix: str) -> int:
    n = 0
    try:
        zf = zipfile.ZipFile(io.BytesIO(blob))
    except Exception as e:
        print(f"    not a zip: {e}")
        return 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        ext = Path(info.filename).suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        try:
            data = zf.read(info)
        except Exception:
            continue
        name = f"{prefix}__{safe_stem(Path(info.filename).name)}"
        (out_dir / name).write_bytes(data)
        n += 1
    return n


def save_image_blob(blob: bytes, out_dir: Path, name: str) -> int:
    (out_dir / name).write_bytes(blob)
    return 1


def main() -> None:
    ap = argparse.ArgumentParser(description='Collect a CC0 sprite corpus from OpenGameArt-CC0')
    ap.add_argument('--out', required=True, help='Directory to drop raw candidate images into')
    ap.add_argument('--cache-dir', default='data/corpus_build', help='Where to cache the parquet')
    ap.add_argument('--max-assets', type=int, default=0, help='Stop after downloading N assets (0 = all)')
    ap.add_argument('--max-files-per-asset', type=int, default=12, help='Cap files downloaded per asset')
    ap.add_argument('--sleep', type=float, default=0.6, help='Seconds to wait between asset downloads')
    ap.add_argument('--max-file-mb', type=float, default=15.0, help='Skip individual files larger than this')
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    parquet = fetch_parquet(cache_dir / '2d_art.parquet')
    df = pd.read_parquet(parquet)
    print(f"loaded {len(df)} 2D-art rows")

    mask = df.apply(is_candidate_row, axis=1)
    cand = df[mask].reset_index(drop=True)
    print(f"{len(cand)} rows pass the coarse metadata filter")

    n_assets = 0
    n_images = 0
    n_skipped = 0
    for _, row in cand.iterrows():
        if args.max_assets and n_assets >= args.max_assets:
            break
        files = row.get('files')
        if files is None or len(files) == 0:
            continue
        title = safe_stem(str(row.get('title', 'asset')))
        got_any = False
        per_asset = 0
        for f in files:
            if per_asset >= args.max_files_per_asset:
                break
            url = f.get('url', '')
            fname = f.get('name', '') or url.rsplit('/', 1)[-1]
            ext = Path(fname).suffix.lower()
            if ext not in IMAGE_EXTS and ext not in ARCHIVE_EXTS:
                continue
            # Crude size guard from the "size" string when present (e.g. "30 Kb", "2 Mb").
            size_s = str(f.get('size', '') or '')
            m = re.match(r'\s*([\d.]+)\s*([KMG]?)b', size_s, re.I)
            if m:
                val = float(m.group(1))
                unit = m.group(2).upper()
                mb = val / 1024 if unit == 'K' or unit == '' else (val if unit == 'M' else val * 1024)
                if mb > args.max_file_mb:
                    n_skipped += 1
                    continue
            blob = download(url)
            if blob is None:
                continue
            if len(blob) > args.max_file_mb * 1024 * 1024:
                n_skipped += 1
                continue
            prefix = f"{n_assets:05d}_{title}"
            if ext in ARCHIVE_EXTS:
                added = save_images_from_archive(blob, out_dir, prefix)
            else:
                added = save_image_blob(blob, out_dir, f"{prefix}__{safe_stem(fname)}")
            if added:
                got_any = True
                per_asset += 1
                n_images += added
        if got_any:
            n_assets += 1
            if n_assets % 25 == 0:
                print(f"  {n_assets} assets, {n_images} images so far")
            time.sleep(args.sleep)

    print()
    print(f"assets downloaded : {n_assets}")
    print(f"images extracted  : {n_images}  -> {out_dir}")
    print(f"oversized skipped : {n_skipped}")
    print()
    print("Next: python data/sources/filter_sprites.py --in", out_dir, "--calibrate")


if __name__ == '__main__':
    main()
