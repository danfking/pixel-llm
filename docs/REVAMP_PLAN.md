# PixelLLM Data Revamp — Resume Plan

This file captures everything needed to pick the project up from a fresh
session or a different machine. The original model was trained on synthetic
reef sprites and four iterations of "real" data that never converged on two of
six categories. The post-mortem identified the root cause as data quality
plus an arbitrary conditioning vocabulary, not the model. This branch of work
builds a clean data pipeline that:

1. Sources real CC0 pixel art (not downscaled photos).
2. Splits sprite sheets into individual frames.
3. Filters every candidate against a battery of automated tests calibrated
   against eyeballed contact sheets (the human checkpoint is the *thresholds*,
   not every image).
4. Embeds the survivors with CLIP, drops the non-sprites a second time, and
   tags each with a semantic noun.
5. Clusters the embeddings to find real visual modes in the data and uses
   those cluster IDs as the model's category conditioning, replacing the
   arbitrary 6 categories the original repo used.
6. Caps each surviving cluster for balance, quantises to the 64-colour
   palette, and writes the `.bin` the trainer wants.

The first five stages are built and have produced concrete artifacts. The
sixth (`build_bin.py`) and the model-vocab + retrain that follow are pending.

## Status snapshot

| Stage | Script | Status | Output |
|---|---|---|---|
| 1. CC0 corpus pull | `data/sources/collect_corpus.py` | ✅ done | `data/corpus_build/raw/` (30,393 images from 1,454 assets) |
| 2. Sheet splitter | `data/sources/split_sheets.py` | ✅ done | `data/corpus_build/frames/` (150,922 candidate frames) |
| 3. Quality filter | `data/sources/filter_sprites.py` | ✅ done | `data/corpus_build/accepted/` (13,525 sprites at native res) |
| 4. Normalise to 32×32 | `data/sources/normalize_sprites.py` | ✅ done | `data/corpus_build/normalized/` (13,525 PNGs at 32×32 RGBA) |
| 5. CLIP embed + tag + quality re-check | `data/sources/clip_analyze.py` | ✅ done | `data/corpus_build/clip.npz` (10,688 quality-kept) |
| 6. K-means cluster (k=48) | `data/sources/cluster_corpus.py` | ✅ done | `data/corpus_build/cluster_assignments.npz`, `clusters.json`, `clusters_overview_0[0-3].png` |
| 7. Drop junk clusters + cap + .bin | `data/sources/build_bin.py` | ⏳ pending | needs droplist + naming decision |
| 8. Expand model vocab + retrain | `pixelllm/config.py`, `pixelllm/train.py` | ⏳ pending | new checkpoint |
| 9. Follow-up blog post | `c:\Home\Projects\side-projects\blog\_posts\` | ⏳ pending | second post in series |

`data/corpus_build/` is gitignored. All artifacts are regeneratable from the
scripts.

## Pipeline

### Stage 1 — `collect_corpus.py`

Reads the `nyuuzyou/OpenGameArt-CC0` HuggingFace dataset metadata
(parquet, 7,302 2D-art rows), applies a coarse positive/negative term filter
on tags+title+collections, plus a content blocklist for historical-flag and
political-symbol assets. Downloads matching zips/PNGs from opengameart.org
with a polite User-Agent and ~0.6s sleep between assets.

Coarse filter results: **1,624 candidate rows / 7,302** pass on the current
keyword sets.

### Stage 2 — `split_sheets.py`

Per image: undo any nearest-neighbour upscaling, then:

- if max side ≤ 64 — pass through as one sprite
- else try regular grid extraction (cell sizes 16/24/32/48/64; only accept
  layouts of ≤200 cells, i.e. not tilesets)
- else fall back to connected-component extraction, but only if the image
  really looks like a sheet (≥3 similarly-sized, roughly-square islands;
  otherwise reject — this rejection rule was the key fix that killed the
  "chunk-of-a-larger-illustration" junk class)

Caps at 80 frames per source image. Skips `._*` AppleDouble files. Sets
`Image.MAX_IMAGE_PIXELS = 64 * 1024 * 1024` so huge tileset bombs error out
cleanly instead of warning.

### Stage 3 — `filter_sprites.py`

Battery of automated tests with a `Thresholds` class at the top of the file
collecting all knobs. Each test rejects or doesn't, and reasons accumulate
per record:

- Size/aspect sanity (`min_side=8`, `max_side=128`, `max_aspect=3.0`)
- Colour count, including a `solid_block` reject when bbox fills > 88% of
  its frame *and* foreground > 60% of the image (catches textures/tiles
  that the colour-count alone misses)
- Rare-colour fraction — anti-aliasing halos = many one-off colours
- Near-colour fraction — gradients/renders have many colour pairs within
  ≤10 RGB units on every channel; pixel art uses deliberately spaced ramps
- Hard-edge proxy — fraction of touching-neighbour pairs that are exactly
  equal in RGB (pixel art is high, gradients are low)
- Background isolation — corner flood-fill must reach ≥8% of pixels
- Single connected subject — largest component ≥55% of foreground
- Foreground fill and bbox fill bounds
- Average-hash de-duplication, two-stage (exact then fuzzy with a top-8-bit
  bucket)

Uses scipy for connected components / background labelling (massive speed
win on 100k+ candidates).

Reports: writes per-rejection-reason contact sheets composited over a
checkerboard so transparency reads correctly, plus a JSON manifest with every
metric for every image.

### Stage 4 — `normalize_sprites.py`

For each accepted PNG: tight-crop to the non-transparent bounding box,
nearest-downscale if it exceeds 32×32, centre on a 32×32 transparent canvas.
Nearest-neighbour only — palette discipline matters more than a couple of
lost pixels. Output is what CLIP and the eventual .bin both see.

### Stage 5 — `clip_analyze.py`

Loads `openai/clip-vit-base-patch32` (via `transformers`, ~600 MB download,
safetensors only — `use_safetensors=True` is required because transformers
5 refuses `torch.load` of `.bin` checkpoints on torch < 2.6).

For each sprite: composite on neutral grey, nearest-upscale 32→224
(integer factor, no blur), normalise with CLIP's mean/std, run through
`vision_model` + `visual_projection`.

Computes two zero-shot scores per sprite against pre-embedded text:

- **Quality classes** (one wins by softmax over CLIP logit scale 100):
  - keep: `sprite_creature`, `sprite_object`
  - drop: `fragment`, `texture_tile`, `ui_element`, `blank_block`,
    `text_logo`, `background_chunk`
  Also keep if combined keep-probability ≥ `KEEP_PROB_FLOOR=0.45`.
- **Tag vocabulary** of ~90 nouns; top-1 and top-3 stored per sprite. Note
  the auto-tags are noisy — "axe" and "tank" over-fire on amorphous shapes.
  Use them as weak hints, not ground truth.

Output `clip.npz` with: `files`, `emb` (N×512 float32), `quality_label`,
`quality_keep`, `quality_margin`, `tag1`, `tags3`.

Run on the trained corpus the CLIP gate dropped 2,837 of 13,525 (1,299
texture-tiles, 812 fragments, 682 blank blocks, 224 text/logos, 28 UI, 1
background-chunk), leaving 10,688.

### Stage 6 — `cluster_corpus.py`

L2-normalises the kept embeddings, runs sklearn KMeans at k=48 with
`n_init=4`. For each cluster:

- medoid (member nearest centroid)
- size
- top tag distribution (5 most common `tag1`s)
- random sample of 14 members for the overview sheet

Writes `cluster_assignments.npz`, `clusters.json`, `clusters_full.json` (with
full member lists), and `clusters_overview_0[0-3].png` (four readable sheets,
12 clusters each, with id/name/size/tags drawn in a label column).

## Open decisions (pick these up at resume)

### A. Droplist

After eyeballing the four overview sheets, the proposed droplist is:

- **Definite drop (≈3,100 sprites)**: clusters
  `{10, 35, 24, 21, 5, 34, 0, 20, 9, 40}`
  — the amorphous-blob clusters. CLIP's auto-tags here are random nouns
  (axe/tank/plane on grey blobs), which is itself the tell.
- **Borderline (≈1,560 sprites)**: clusters
  `{30, 23, 12, 18, 46, 29}`. Each is maybe 40–60% usable. Lean: also drop
  `{23, 29, 40}` (already-in-definite list — actually `{23, 29}` from this set),
  keep `{30, 12, 18, 46}`.

After definite drops + cap=300: **~6,000–6,500 sprites across ~32 clusters**.

The user (Dan) flagged at session end that the *intermediate* `accepted.png`
looked heterogeneous and only ~1/3 of it looked like training-ready output.
That's by design — the heterogeneity gets split into clusters and the
junk clusters get dropped. The thing to eyeball before committing is a
sample of the **post-CLIP, post-cluster-drop, post-cap** corpus, not the
13,525 filter output. To render that:

```bash
# from C:\Home\Projects\pixel-llm, with the artifacts in place
python -c "
import json, random, numpy as np
from pathlib import Path
from PIL import Image
DROP = {10,35,24,21,5,34,0,20,9,40}
CAP = 300
z = np.load('data/corpus_build/cluster_assignments.npz', allow_pickle=True)
files, cluster = z['files'], z['cluster']
norm = Path('data/corpus_build/normalized')
rng = random.Random(0)
kept = {}
for f, c in zip(files, cluster):
    c = int(c)
    if c in DROP: continue
    kept.setdefault(c, []).append(str(f))
for c in list(kept):
    if len(kept[c]) > CAP: kept[c] = rng.sample(kept[c], CAP)
flat = [(c,f) for c,fs in kept.items() for f in fs]
rng.shuffle(flat); sample = flat[:160]
cell=80; cols=16; pad=4
rows=(len(sample)+cols-1)//cols
W=cols*(cell+pad)+pad; H=rows*(cell+pad)+pad
def chk(s,sq=8,a=(150,150,150),b=(110,110,110)):
    yy,xx=np.mgrid[0:s,0:s]; m=((yy//sq)+(xx//sq))%2==0
    arr=np.empty((s,s,3),np.uint8); arr[m]=a; arr[~m]=b
    return Image.fromarray(arr,'RGB').convert('RGBA')
b=chk(cell); canvas=Image.new('RGB',(W,H),(30,30,36))
for i,(c,fn) in enumerate(sample):
    im=Image.open(norm/fn).convert('RGBA').resize((cell,cell),Image.NEAREST)
    comp=Image.alpha_composite(b,im).convert('RGB')
    r,cc=divmod(i,cols)
    canvas.paste(comp,(pad+cc*(cell+pad), pad+r*(cell+pad)))
canvas.save('data/corpus_build/final_sample.png')
print('wrote final_sample.png', canvas.size, '| corpus size:', sum(len(v) for v in kept.values()))
"
```

### B. Cluster naming

CLIP's auto-derived cluster names (`clusters.json` field `name`) are
unreliable — they're the most common tag, which for junk clusters is noise
and for good clusters is often dominated by a top-1 noun that doesn't
represent the cluster (e.g. cluster #43 is clearly "cars" but the top tags
were `car:122, truck:70, tank:5`, which is actually correct here, but
elsewhere "axe" dominates clusters that aren't axes).

Option (a) keep opaque cluster IDs as the category tokens — `CAT_0..CAT_31`,
no semantic names. Simpler; works fine.
Option (b) hand-name the surviving clusters from the overview sheets — 10
minutes of looking at the sheets and writing `cluster_id: name` pairs.
Gives the eventual prompt vocabulary real words like "knight", "car",
"skeleton" instead of `CAT_17`. Slightly more work, better for blog post
and for actually using the trained model.

## Pending work

### 7. `data/sources/build_bin.py` (not yet written)

Inputs:
- `data/corpus_build/normalized/` (the 32×32 RGBA PNGs)
- `data/corpus_build/cluster_assignments.npz`
- a droplist (decision A)
- a name map (decision B; optional)

Logic:
- Filter to `quality_keep` ∩ `cluster ∉ DROP`
- Cap each cluster at N (proposed N=300)
- Quantise each normalised sprite to the 64-colour palette
  (`data/palettes/default.json`) using nearest-RGB; transparent → index 0
- For each sprite emit `[BOS, ZONE_X, CAT_Y, p0, ..., p1023]` bytes
- Derive ZONE from a quick categorical of dominant-hue bucket (warm /
  cool / neutral / dark) — three or four buckets is enough; the original
  used six zones but the conditioning value isn't load-bearing here
- CAT_Y is the (remapped, contiguous) cluster id

Write `data/processed/corpus.bin`. Also write a small JSON manifest with
`{cluster_remap, cluster_names, n_per_cluster, total_sprites}`.

### 8. Model vocab expansion + retrain

Change `pixelllm/config.py`:
- `NUM_CATEGORIES` from 6 to whatever the surviving cluster count is (≈32)
- `NUM_ZONES` stays or drops to 4
- `VOCAB_SIZE` recomputes
- `MAX_SEQ_LEN` unchanged (prefix length is still 3)

The model loads token embeddings shaped against `VOCAB_SIZE`, so the
old checkpoint is incompatible — train from scratch. The proposal in the
plan was: pretrain on the existing synthetic data first, fine-tune on the
real corpus. Both are now available; the existing synthetic generator
lives in `data/sources/synthetic.py` (the reef-organism procedural gen) and
the new real corpus is the `.bin` from step 7.

### 9. Follow-up blog post

The original post is at:
`C:\Home\Projects\side-projects\blog\_posts\2026-05-06-data-was-the-bottleneck.md`

The follow-up theme: **the loop the agent couldn't close on its own was
data curation; here's what it looks like when you actually do build it.**
Concretely the post should walk:

- Why the filter is two layers: provenance (CC0 packs from a known-good
  source) and per-image automated tests. Trust by source AND trust by test.
- The calibration-on-the-filter pattern: the human reviews ~200 sample
  outputs, not every image. The contact-sheet workflow makes this take an
  afternoon.
- The CLIP gate as a second-stage quality re-check that catches what the
  geometric filter misses (fragments, textures, blanks) plus a tag/cluster
  signal that ends up being the conditioning vocabulary.
- Cluster-level junk dropping, not pixel-level: easier and more reliable
  than tighter filters.
- Heterogeneity-between-clusters is fine; heterogeneity-within-cluster is
  what kills small models, and that's what this whole pipeline avoids.
- Compare and contrast: original 4-iteration data approach vs. this one,
  and the loss / sample-quality numbers from a retrain.

## Resume from a fresh PC

```bash
# 1) Clone
git clone https://github.com/danfking/pixel-llm
cd pixel-llm

# 2) Install deps. requirements.txt covers torch/numpy/Pillow; the data
#    pipeline additionally needs:
pip install -r requirements.txt
pip install pandas pyarrow requests scipy scikit-learn transformers

# 3) Build the corpus end to end (everything is gitignored, so regenerate)
python data/sources/collect_corpus.py --out data/corpus_build/raw
python data/sources/split_sheets.py    --in  data/corpus_build/raw      --out data/corpus_build/frames
python data/sources/filter_sprites.py  --in  data/corpus_build/frames   --out data/corpus_build/accepted
python data/sources/normalize_sprites.py --in data/corpus_build/accepted --out data/corpus_build/normalized
python data/sources/clip_analyze.py    --in  data/corpus_build/normalized --out data/corpus_build/clip.npz
python data/sources/cluster_corpus.py  --clip data/corpus_build/clip.npz --k 48 --out data/corpus_build

# 4) Eyeball clusters_overview_0[0-3].png, refine the droplist if needed.

# 5) Pending: write and run build_bin.py, then train.
```

Total wall-clock for steps 3 on an RTX 4080-class GPU + decent internet:
≈40 min for the OpenGameArt pull (rate-limited), ≈3 min for splitting,
≈10–15 min for filtering, seconds for normalising, ≈1 min for CLIP
(after the first-run 600 MB model download), seconds for clustering.

## Calibration history (the thresholds that survived)

These are what eyeballing the contact sheets settled on. They're tracked
in `Thresholds` at the top of `filter_sprites.py`:

- `min_colors = 2` (1-bit packs are legitimate pixel art; only pure
  silhouettes get dropped)
- `max_colors = 96`, `max_color_frac = 0.20`
- `max_rare_color_frac = 0.45`
- `near_min_colors = 12`, `near_delta = 10`, `max_near_color_frac = 0.80`
- `min_flat_neighbour_frac = 0.30`
- `min_bg_frac = 0.08`
- `min_largest_component_frac = 0.55`
- `min_fg_frac = 0.06`, `max_fg_frac = 0.92`, `min_bbox_fill = 0.18`
- `texture_bbox_fill = 0.88`, `texture_fg_frac = 0.60`
- `dup_hamming = 4`

Splitter:
- `SINGLE_SPRITE_MAX = 64`
- `MAX_FRAMES_PER_SHEET = 80`
- `MAX_GRID_CELLS = 200`
- component extraction requires ≥3 similarly-sized, roughly-square islands
  (median-area window `[0.35×med, 3.0×med]`, aspect ≤ 2.5)

## Known issues / things to remember

- The OpenGameArt corpus contains some historical-flag assets (swastika
  flags, etc.). `collect_corpus.py`'s `BLOCKLIST` handles this on the way
  in, but if you re-run a pull and add new search terms, double-check that
  set still catches everything.
- macOS AppleDouble (`._*`) files inside CC0 zip archives masquerade as
  PNGs. Skipped by name prefix in both `split_sheets.py` and
  `filter_sprites.py`.
- transformers 5 + torch 2.5.x requires safetensors checkpoints. The CLIP
  loader already has `use_safetensors=True`.
- CLIP's text classification on tiny upscaled pixel art is decent at
  quality classes but noisy on tags. Don't trust the auto-derived cluster
  names; hand-naming or opaque IDs are both fine.
- The original repo's `data/sources/source_images.py` (Wikimedia photo
  download path) is deprecated in spirit by this pipeline. Task #1
  in the plan was to delete or stub it; not done yet because nothing
  depends on it and the README will simply be updated when the blog post
  ships. Safe to leave for now.

## Quick sanity commands

```bash
# How many sprites would survive the proposed drops + cap?
python -c "
import numpy as np
from collections import Counter
z = np.load('data/corpus_build/cluster_assignments.npz', allow_pickle=True)
DROP={10,35,24,21,5,34,0,20,9,40}; CAP=300
sizes = Counter(int(c) for c in z['cluster'] if int(c) not in DROP)
total = sum(min(s, CAP) for s in sizes.values())
print('clusters:', len(sizes), 'sprites after cap:', total)
"

# Quick cluster size table
python -c "
import json
data = json.load(open('data/corpus_build/clusters.json'))
for c in data:
    print(f\"#{c['cluster']:>2}  n={c['size']:>4}  {c['name']:<12}  tags={c['top_tags'][:3]}\")
"
```
