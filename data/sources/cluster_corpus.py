"""PixelLLM — Cluster the corpus by CLIP embedding.

Reads clip.npz, keeps the quality-passed sprites, k-means clusters their CLIP
embeddings, and writes:
  - cluster_assignments.npz  (files, cluster)
  - clusters.json            (per-cluster size, dominant tags, medoid, members)
  - clusters_overview.png    (one row per cluster: id, size, top tag, sample members)

You then eyeball clusters_overview.png and decide which cluster ids are junk
(solid blocks, sword fragments, background streaks) to pass to build_bin.py's
droplist. The cluster ids also become the data-derived category tokens, and the
dominant tag per cluster gives each one a human-readable name.

Usage:
  python cluster_corpus.py --clip data/corpus_build/clip.npz --k 48 --out data/corpus_build
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw
    from sklearn.cluster import KMeans
except ImportError as e:
    print(f"needs scikit-learn + Pillow: {e}")
    sys.exit(1)


def _checker(s, sq=6, a=(150, 150, 150), b=(110, 110, 110)):
    yy, xx = np.mgrid[0:s, 0:s]
    m = ((yy // sq) + (xx // sq)) % 2 == 0
    arr = np.empty((s, s, 3), np.uint8)
    arr[m] = a
    arr[~m] = b
    return Image.fromarray(arr, 'RGB').convert('RGBA')


def overview_png(rows: list[dict], norm_dir: Path, out_dir: Path,
                 per_row: int = 16, cell: int = 56, rows_per_image: int = 12) -> None:
    """Write the cluster overview as several readable PNG sheets, each with up
    to rows_per_image cluster rows. Left column shows cluster id / name / size."""
    pad = 4
    label_w = 190
    chk = _checker(cell)
    n_sheets = (len(rows) + rows_per_image - 1) // rows_per_image
    for s in range(n_sheets):
        chunk = rows[s * rows_per_image:(s + 1) * rows_per_image]
        H = len(chunk) * (cell + pad) + pad
        W = label_w + per_row * (cell + pad) + pad
        canvas = Image.new('RGB', (W, H), (22, 24, 30))
        draw = ImageDraw.Draw(canvas)
        for r, row in enumerate(chunk):
            y0 = pad + r * (cell + pad)
            tags = ' '.join(f"{t}:{n}" for t, n in row['top_tags'][:3])
            draw.text((6, y0 + 4), f"#{row['cluster']}  {row['name']}", fill=(235, 235, 235))
            draw.text((6, y0 + 18), f"n={row['size']}", fill=(170, 200, 170))
            draw.text((6, y0 + 32), tags, fill=(150, 150, 165))
            for c, fname in enumerate(row['sample'][:per_row]):
                try:
                    im = Image.open(norm_dir / fname).convert('RGBA').resize((cell, cell), Image.NEAREST)
                except Exception:
                    continue
                comp = Image.alpha_composite(chk, im).convert('RGB')
                canvas.paste(comp, (label_w + pad + c * (cell + pad), y0))
        out_path = out_dir / f"clusters_overview_{s:02d}.png"
        canvas.save(out_path)
        print(f"wrote {out_path}  ({len(chunk)} clusters)")


def main() -> None:
    ap = argparse.ArgumentParser(description='K-means cluster the corpus by CLIP embedding')
    ap.add_argument('--clip', required=True, help='clip.npz from clip_analyze.py')
    ap.add_argument('--norm-dir', default='data/corpus_build/normalized')
    ap.add_argument('--k', type=int, default=48)
    ap.add_argument('--out', default='data/corpus_build')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    z = np.load(args.clip, allow_pickle=True)
    files = z['files']
    emb = z['emb'].astype(np.float32)
    keep = z['quality_keep']
    tag1 = z['tag1']

    kept_files = files[keep]
    kept_emb = emb[keep]
    kept_tag1 = tag1[keep]
    # Re-normalise (cosine k-means via L2-normalised vectors + euclidean).
    kept_emb = kept_emb / np.maximum(1e-8, np.linalg.norm(kept_emb, axis=1, keepdims=True))
    print(f"clustering {len(kept_files)} quality-kept sprites into k={args.k}")

    km = KMeans(n_clusters=args.k, random_state=args.seed, n_init=4)
    labels = km.fit_predict(kept_emb)

    rng = np.random.RandomState(args.seed)
    clusters = []
    for cid in range(args.k):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        # Medoid = member nearest the centroid.
        centroid = km.cluster_centers_[cid]
        d = np.linalg.norm(kept_emb[idx] - centroid, axis=1)
        medoid = kept_files[idx[d.argmin()]]
        tag_counts = Counter(kept_tag1[idx]).most_common(5)
        sample_idx = idx if len(idx) <= 14 else rng.choice(idx, 14, replace=False)
        clusters.append({
            'cluster': int(cid),
            'size': int(len(idx)),
            'top_tags': [[t, int(n)] for t, n in tag_counts],
            'name': tag_counts[0][0] if tag_counts else f'c{cid}',
            'medoid': str(medoid),
            'sample': [str(kept_files[i]) for i in sample_idx],
            'members': [str(kept_files[i]) for i in idx],
        })

    clusters.sort(key=lambda c: -c['size'])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Assignments (over the quality-kept set).
    np.savez_compressed(out_dir / 'cluster_assignments.npz',
                        files=kept_files, cluster=labels.astype(np.int32))
    # JSON (drop the bulky 'members' list into a separate field-trimmed copy for readability).
    with open(out_dir / 'clusters.json', 'w') as f:
        json.dump([{k: v for k, v in c.items() if k != 'members'} for c in clusters], f, indent=2)
    with open(out_dir / 'clusters_full.json', 'w') as f:
        json.dump(clusters, f)
    overview_png(clusters, Path(args.norm_dir), out_dir)

    print(f"\n{len(clusters)} non-empty clusters. Sizes: "
          f"{clusters[0]['size']} (largest) .. {clusters[-1]['size']} (smallest)")
    print("Largest 10:")
    for c in clusters[:10]:
        tags = ', '.join(f"{t}:{n}" for t, n in c['top_tags'])
        print(f"  cluster {c['cluster']:>3}  n={c['size']:>5}  [{tags}]")


if __name__ == '__main__':
    main()
