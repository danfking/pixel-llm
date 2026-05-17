"""PixelLLM — CLIP pass over the normalised corpus.

For every normalised 32x32 sprite this computes:
  - a CLIP image embedding (used downstream for clustering)
  - a zero-shot quality label: is this actually a clean sprite, or a sheet
    fragment / tile / UI element / blank block / text? (a second quality gate
    that catches the geometric filter's misses)
  - top semantic tags ("knight", "fish", "car", ...) for a richer conditioning
    vocabulary than opaque cluster ids

Output: data/corpus_build/clip.npz  (files, emb, quality_label, quality_keep,
quality_margin, tag1, tags3).

Needs `transformers` and a CLIP checkpoint (downloaded on first run, ~600 MB).
Runs on CUDA if available.

Usage:
  python clip_analyze.py --in data/corpus_build/normalized --out data/corpus_build/clip.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
except ImportError as e:
    print(f"needs torch + transformers + Pillow: {e}")
    sys.exit(1)

MODEL_NAME = "openai/clip-vit-base-patch32"

# Zero-shot quality classes. Keys are short labels; values are the natural-language
# descriptions CLIP scores against. Labels in KEEP_LABELS survive the gate.
QUALITY_CLASSES = {
    'sprite_creature': "a pixel art sprite of a single character, person, animal, or monster",
    'sprite_object':   "a pixel art sprite of a single vehicle, item, or object",
    'fragment':        "a cropped fragment or piece of a larger sprite sheet",
    'texture_tile':    "a pixel art tile, brick wall, or seamless repeating texture",
    'ui_element':      "a user interface icon, button, cursor, or HUD element",
    'blank_block':     "a blank image, an empty canvas, or a solid block of one colour",
    'text_logo':       "pixelated text, letters, numbers, or a logo",
    'background_chunk':"a piece of a scenery background, sky gradient, or landscape",
}
KEEP_LABELS = {'sprite_creature', 'sprite_object'}
KEEP_PROB_FLOOR = 0.45   # also keep if the combined keep-probability clears this

# Semantic tag vocabulary (nouns). Top match per sprite becomes tag1.
TAG_NOUNS = [
    'knight', 'soldier', 'wizard', 'archer', 'warrior', 'king', 'princess', 'villager',
    'ninja', 'pirate', 'robot', 'astronaut', 'zombie', 'skeleton', 'ghost', 'demon',
    'goblin', 'orc', 'slime', 'dragon', 'fish', 'shark', 'crab', 'octopus', 'jellyfish',
    'bird', 'bat', 'bee', 'spider', 'snake', 'frog', 'dog', 'cat', 'rat', 'rabbit', 'deer',
    'bear', 'wolf', 'pig', 'cow', 'horse', 'dinosaur', 'alien', 'monster', 'mushroom',
    'tree', 'bush', 'flower', 'plant', 'rock', 'crystal', 'coral', 'cloud',
    'sword', 'shield', 'axe', 'bow', 'gun', 'bomb', 'potion', 'coin', 'gem', 'key',
    'chest', 'barrel', 'crate', 'door', 'sign', 'torch', 'lantern', 'campfire',
    'car', 'truck', 'tank', 'ship', 'boat', 'spaceship', 'rocket', 'plane', 'helicopter',
    'house', 'castle', 'tower', 'food', 'fruit', 'bottle', 'book', 'skull', 'heart', 'star',
]


def load_model(device: str):
    # transformers 5 refuses torch.load of .bin checkpoints on torch < 2.6, so
    # insist on safetensors (openai/clip-vit-base-patch32 ships them).
    model = CLIPModel.from_pretrained(MODEL_NAME, use_safetensors=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    return model, processor


def _normed(e: torch.Tensor) -> torch.Tensor:
    return e / e.norm(dim=-1, keepdim=True)


@torch.no_grad()
def text_embeds(model, processor, texts: list[str], device: str) -> torch.Tensor:
    toks = processor(text=texts, return_tensors='pt', padding=True).to(device)
    out = model.text_model(input_ids=toks['input_ids'],
                           attention_mask=toks.get('attention_mask'))
    return _normed(model.text_projection(out.pooler_output))


def render_for_clip(rgba: np.ndarray, size: int = 224, bg=(127, 127, 127)) -> np.ndarray:
    """Composite the sprite on a neutral background and nearest-upscale to `size`."""
    bg_img = Image.new('RGBA', rgba.shape[1::-1], bg + (255,))
    composed = Image.alpha_composite(bg_img, Image.fromarray(rgba, 'RGBA')).convert('RGB')
    return np.array(composed.resize((size, size), Image.NEAREST), dtype=np.uint8)


@torch.no_grad()
def image_embeds(model, processor, imgs: list[np.ndarray], device: str,
                 mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    # Build pixel_values ourselves so the processor doesn't bicubic-resize (blur) our art.
    arr = np.stack(imgs).astype(np.float32) / 255.0           # (B, 224, 224, 3)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)  # (B, 3, 224, 224)
    t = (t - mean) / std
    out = model.vision_model(pixel_values=t)
    return _normed(model.visual_projection(out.pooler_output))


def main() -> None:
    ap = argparse.ArgumentParser(description='CLIP embedding + quality + tags over the normalised corpus')
    ap.add_argument('--in', dest='in_dir', required=True)
    ap.add_argument('--out', dest='out_path', required=True)
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device}")
    model, processor = load_model(device)
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)

    files = sorted(p for p in Path(args.in_dir).glob('*.png'))
    print(f"{len(files)} sprites")

    # Precompute text embeddings.
    q_labels = list(QUALITY_CLASSES.keys())
    q_emb = text_embeds(model, processor, [QUALITY_CLASSES[k] for k in q_labels], device)
    tag_prompts = [f"a pixel art sprite of a {n}" for n in TAG_NOUNS]
    tag_emb = text_embeds(model, processor, tag_prompts, device)
    keep_idx = torch.tensor([i for i, k in enumerate(q_labels) if k in KEEP_LABELS], device=device)

    all_emb = np.zeros((len(files), q_emb.shape[1]), dtype=np.float32)
    out_qlabel: list[str] = []
    out_qkeep: list[bool] = []
    out_qmargin: list[float] = []
    out_tag1: list[str] = []
    out_tags3: list[str] = []

    for start in range(0, len(files), args.batch):
        batch_files = files[start:start + args.batch]
        imgs = []
        for p in batch_files:
            rgba = np.array(Image.open(p).convert('RGBA'), dtype=np.uint8)
            imgs.append(render_for_clip(rgba))
        emb = image_embeds(model, processor, imgs, device, mean, std)  # (B, D)
        all_emb[start:start + len(batch_files)] = emb.cpu().numpy()

        # Quality: cosine sim -> softmax over classes (CLIP logit scale ~100).
        q_sim = (emb @ q_emb.T) * 100.0
        q_prob = q_sim.softmax(dim=-1)
        q_arg = q_prob.argmax(dim=-1)
        keep_prob = q_prob[:, keep_idx].sum(dim=-1)
        for b in range(len(batch_files)):
            lbl = q_labels[int(q_arg[b])]
            keep = (lbl in KEEP_LABELS) or (float(keep_prob[b]) >= KEEP_PROB_FLOOR)
            out_qlabel.append(lbl)
            out_qkeep.append(bool(keep))
            out_qmargin.append(float(keep_prob[b]))

        # Tags.
        t_sim = emb @ tag_emb.T
        top3 = t_sim.topk(3, dim=-1).indices
        for b in range(len(batch_files)):
            idxs = [int(i) for i in top3[b]]
            out_tag1.append(TAG_NOUNS[idxs[0]])
            out_tags3.append('|'.join(TAG_NOUNS[i] for i in idxs))

        print(f"  {start + len(batch_files)}/{len(files)}")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        files=np.array([p.name for p in files]),
        emb=all_emb,
        quality_label=np.array(out_qlabel),
        quality_keep=np.array(out_qkeep),
        quality_margin=np.array(out_qmargin, dtype=np.float32),
        tag1=np.array(out_tag1),
        tags3=np.array(out_tags3),
    )
    kept = int(np.sum(out_qkeep))
    print(f"\nwrote {out_path}")
    print(f"quality-kept: {kept} / {len(files)}  ({100 * kept / max(1, len(files)):.1f}%)")
    from collections import Counter
    print("quality labels:", Counter(out_qlabel).most_common())
    print("top tags     :", Counter(t for t, k in zip(out_tag1, out_qkeep) if k).most_common(20))


if __name__ == '__main__':
    main()
