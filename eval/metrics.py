"""PixelLLM — Generation Quality Metrics

Evaluation metrics for generated sprites:
  - Diversity: how different are generated sprites from each other?
  - Coverage: are all zones/categories producing distinct outputs?
  - Stat distributions: symmetry, density, color variance per zone
  - Novelty scoring: distance from mean for rare detection
"""

import numpy as np
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from pixelllm.config import SPRITE_SIZE, NUM_PIXELS, NUM_PALETTE_COLORS
from pixelllm.model import PixelLLM
from pixelllm.generate import generate_sprite


def pixel_density(sprite: np.ndarray) -> float:
    return np.count_nonzero(sprite) / NUM_PIXELS


def vertical_symmetry(sprite: np.ndarray) -> float:
    h, w = sprite.shape
    half = w // 2
    left = sprite[:, :half]
    right = sprite[:, half:][:, ::-1]
    if left.shape != right.shape:
        right = right[:, :left.shape[1]]
    return np.mean(left == right)


def edge_complexity(sprite: np.ndarray) -> float:
    filled = sprite > 0
    edges = np.zeros_like(filled)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
        edges |= (filled != shifted)
    edge_count = np.sum(edges & filled)
    area = np.sum(filled)
    if area == 0:
        return 0.0
    return edge_count / np.sqrt(area)


def color_variance(sprite: np.ndarray) -> float:
    nonzero = sprite[sprite > 0].astype(float)
    if len(nonzero) < 2:
        return 0.0
    return float(np.std(nonzero))


def brightness(sprite: np.ndarray) -> float:
    nonzero = sprite[sprite > 0].astype(float)
    if len(nonzero) == 0:
        return 0.0
    return float(np.mean(nonzero))


def unique_colors(sprite: np.ndarray) -> int:
    return len(np.unique(sprite[sprite > 0]))


def compute_sprite_stats(sprite: np.ndarray) -> dict:
    return {
        'density': pixel_density(sprite),
        'symmetry': vertical_symmetry(sprite),
        'edge_complexity': edge_complexity(sprite),
        'color_variance': color_variance(sprite),
        'brightness': brightness(sprite),
        'unique_colors': unique_colors(sprite),
    }


def pairwise_diversity(sprites: list[np.ndarray]) -> float:
    n = len(sprites)
    if n < 2:
        return 0.0
    total_diff = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff = np.mean(sprites[i] != sprites[j])
            total_diff += diff
            count += 1
    return total_diff / count


def intra_zone_diversity(
    model: PixelLLM,
    zone: int,
    n_samples: int = 20,
    temperature: float = 0.5,
    device: str = 'cpu',
) -> dict:
    sprites = []
    stats_list = []
    for i in range(n_samples):
        cat = i % 4
        sprite = generate_sprite(model, zone=zone, category=cat,
                                temperature=temperature, seed=zone * 10000 + i,
                                device=device)
        sprites.append(sprite)
        stats_list.append(compute_sprite_stats(sprite))

    diversity = pairwise_diversity(sprites)
    avg_stats = {}
    for key in stats_list[0]:
        values = [s[key] for s in stats_list]
        avg_stats[f'avg_{key}'] = float(np.mean(values))
        avg_stats[f'std_{key}'] = float(np.std(values))

    return {
        'zone': zone,
        'n_samples': n_samples,
        'pairwise_diversity': diversity,
        **avg_stats,
    }


def novelty_score(sprite: np.ndarray, reference_stats: dict) -> float:
    stats = compute_sprite_stats(sprite)
    total_z = 0.0
    n_dims = 0
    for key in ['density', 'symmetry', 'edge_complexity', 'color_variance', 'brightness']:
        mean_key = f'avg_{key}'
        std_key = f'std_{key}'
        if mean_key in reference_stats and std_key in reference_stats:
            std = reference_stats[std_key]
            if std > 0.001:
                z = abs(stats[key] - reference_stats[mean_key]) / std
                total_z += z
                n_dims += 1
    return total_z / max(n_dims, 1)


def full_evaluation(
    model: PixelLLM,
    n_per_zone: int = 20,
    temperature: float = 0.5,
    device: str = 'cpu',
) -> dict:
    results = {}
    for zone in range(3):
        zone_result = intra_zone_diversity(model, zone, n_per_zone, temperature, device)
        results[f'zone_{zone}'] = zone_result
        print(f"Zone {zone}: diversity={zone_result['pairwise_diversity']:.4f} "
              f"density={zone_result['avg_density']:.3f} "
              f"symmetry={zone_result['avg_symmetry']:.3f} "
              f"colors={zone_result['avg_unique_colors']:.1f}")

    cross_sprites = []
    for zone in range(3):
        for cat in range(4):
            sprite = generate_sprite(model, zone=zone, category=cat,
                                    temperature=temperature, seed=zone * 100 + cat,
                                    device=device)
            cross_sprites.append(sprite)

    results['cross_zone_diversity'] = pairwise_diversity(cross_sprites)
    print(f"\nCross-zone diversity: {results['cross_zone_diversity']:.4f}")
    return results


if __name__ == '__main__':
    import argparse
    import torch

    parser = argparse.ArgumentParser(description='Evaluate PixelLLM generation quality')
    parser.add_argument('checkpoint', type=str, help='Model checkpoint')
    parser.add_argument('--n-per-zone', type=int, default=20)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default=None, help='Save results to JSON')
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = PixelLLM()
    model.load_state_dict(ckpt['model'])
    model.eval()

    results = full_evaluation(model, args.n_per_zone, args.temperature, args.device)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.output}")
