"""PixelLLM — Synthetic Sprite Generator

Produces procedural pixel art sprites for training data.
Features:
  - Multi-part anatomy (body, appendages, eyes, markings)
  - Edge shading and highlights
  - Bilateral symmetry with controlled asymmetry
  - Diverse body plans per category
  - Zone-aware palette usage
  - Multiple body plan templates per category

Each category has multiple body plan templates that are randomized.
"""

import json
import sys
import math
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from pixelllm.config import (
    TOK_BOS, TOK_ZONE_0, TOK_CAT_0,
    NUM_PALETTE_COLORS, SPRITE_SIZE,
    DEFAULT_PALETTE_PATH, PROJECT_ROOT,
)

with open(DEFAULT_PALETTE_PATH) as f:
    PALETTE_DATA = json.load(f)

ZONE_NAMES = list(PALETTE_DATA['zones'].keys())
ZONE_INDICES = {i: PALETTE_DATA['zones'][name]['palette_indices']
                for i, name in enumerate(ZONE_NAMES)}


def zone_colors(zone: int, rng: np.random.RandomState) -> dict:
    """Get a set of colors for a zone, assigned to semantic roles."""
    indices = [x for x in ZONE_INDICES.get(zone, ZONE_INDICES[0]) if x > 0]
    rng.shuffle(indices)
    n = len(indices)
    return {
        'body': indices[0 % n],
        'body_dark': indices[1 % n],
        'accent': indices[2 % n],
        'highlight': indices[3 % n],
        'eye': 9,
        'glow': indices[4 % n] if n > 4 else indices[0 % n],
        'fin': indices[5 % n] if n > 5 else indices[2 % n],
        'tentacle': indices[6 % n] if n > 6 else indices[1 % n],
    }


# --- Drawing primitives ---

def draw_ellipse(grid, cx, cy, rx, ry, color, filled=True):
    for y in range(max(0, int(cy - ry - 1)), min(SPRITE_SIZE, int(cy + ry + 2))):
        for x in range(max(0, int(cx - rx - 1)), min(SPRITE_SIZE, int(cx + rx + 2))):
            dx = (x - cx) / max(rx, 0.5)
            dy = (y - cy) / max(ry, 0.5)
            if dx * dx + dy * dy <= 1.0:
                if filled or dx * dx + dy * dy > 0.6:
                    grid[y, x] = color


def draw_circle(grid, cx, cy, r, color):
    draw_ellipse(grid, cx, cy, r, r, color)


def draw_line(grid, x0, y0, x1, y1, color):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        if 0 <= y0 < SPRITE_SIZE and 0 <= x0 < SPRITE_SIZE:
            grid[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def shade_edges(grid, base_color, dark_color):
    mask = grid == base_color
    if not mask.any():
        return
    for y in range(SPRITE_SIZE):
        for x in range(SPRITE_SIZE):
            if not mask[y, x]:
                continue
            is_edge = False
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= SPRITE_SIZE or nx < 0 or nx >= SPRITE_SIZE:
                    is_edge = True
                    break
                if grid[ny, nx] == 0:
                    is_edge = True
                    break
            if is_edge:
                grid[y, x] = dark_color


def mirror_horizontal(grid):
    half = SPRITE_SIZE // 2
    for y in range(SPRITE_SIZE):
        for x in range(half):
            mirror_x = SPRITE_SIZE - 1 - x
            if grid[y, x] != 0 and grid[y, mirror_x] == 0:
                grid[y, mirror_x] = grid[y, x]
            elif grid[y, mirror_x] != 0 and grid[y, x] == 0:
                grid[y, x] = grid[y, mirror_x]


def add_glow_dots(grid, rng, color, count=3, zone=0):
    actual_count = count + zone
    for _ in range(actual_count):
        x = rng.randint(0, SPRITE_SIZE)
        y = rng.randint(0, SPRITE_SIZE)
        if grid[y, x] == 0:
            grid[y, x] = color


# --- Category 0: Elongated / horizontal sprites ---

def gen_torpedo(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx = SPRITE_SIZE // 2 - 1 + rng.randint(-1, 2)
    cy = SPRITE_SIZE // 2
    rx = rng.randint(4, 7)
    ry = rng.randint(2, 3)
    draw_ellipse(grid, cx, cy, rx, ry, c['body'])
    shade_edges(grid, c['body'], c['body_dark'])
    tail_x = cx + rx
    for dy in range(-ry - 1, ry + 2):
        tx = min(SPRITE_SIZE - 1, tail_x + abs(dy))
        ty = cy + dy
        if 0 <= ty < SPRITE_SIZE and 0 <= tx < SPRITE_SIZE:
            grid[ty, tx] = c['fin']
    ex = cx - rx // 2
    if 0 <= ex < SPRITE_SIZE:
        grid[cy - 1, ex] = c['eye']
    return grid


def gen_round(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx, cy = SPRITE_SIZE // 2 - 1, SPRITE_SIZE // 2
    r = rng.randint(3, 5)
    draw_circle(grid, cx, cy, r, c['body'])
    shade_edges(grid, c['body'], c['body_dark'])
    if rng.random() < 0.5:
        for angle_deg in range(0, 360, 30 + rng.randint(0, 20)):
            angle = math.radians(angle_deg)
            sx = int(cx + (r + 1) * math.cos(angle))
            sy = int(cy + (r + 1) * math.sin(angle))
            if 0 <= sy < SPRITE_SIZE and 0 <= sx < SPRITE_SIZE:
                grid[sy, sx] = c['accent']
    for ey_off in [-1, 1]:
        ex = cx - r // 3
        ey = cy + ey_off
        if 0 <= ex < SPRITE_SIZE and 0 <= ey < SPRITE_SIZE:
            grid[ey, ex] = c['eye']
    return grid


# --- Category 1: Bottom-heavy ---

def gen_crab(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx, cy = SPRITE_SIZE // 2 - 1, SPRITE_SIZE // 2 + 1
    rx = rng.randint(3, 5)
    ry = rng.randint(2, 3)
    draw_ellipse(grid, cx, cy, rx, ry, c['body'])
    shade_edges(grid, c['body'], c['body_dark'])
    n_legs = rng.randint(3, 5)
    for i in range(n_legs):
        for side in [-1, 1]:
            lx = cx + side * (rx - 1 + i)
            ly = cy + ry
            if 0 <= ly < SPRITE_SIZE and 0 <= lx < SPRITE_SIZE:
                grid[ly, lx] = c['accent']
    for side in [-1, 1]:
        ex = cx + side * 2
        ey = cy - ry - 1
        if 0 <= ey < SPRITE_SIZE and 0 <= ex < SPRITE_SIZE:
            grid[ey, ex] = c['eye']
    mirror_horizontal(grid)
    return grid


def gen_starfish(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx, cy = SPRITE_SIZE // 2 - 1, SPRITE_SIZE // 2 - 1
    n_arms = rng.choice([5, 6, 7])
    arm_len = rng.randint(3, 5)
    draw_circle(grid, cx, cy, 2, c['body'])
    for i in range(n_arms):
        angle = 2 * math.pi * i / n_arms + rng.uniform(-0.2, 0.2)
        for dist in range(1, arm_len + 1):
            ax = int(cx + dist * math.cos(angle))
            ay = int(cy + dist * math.sin(angle))
            if 0 <= ay < SPRITE_SIZE and 0 <= ax < SPRITE_SIZE:
                grid[ay, ax] = c['body']
    shade_edges(grid, c['body'], c['body_dark'])
    return grid


# --- Category 2: Vertical / tall ---

def gen_branching(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)

    def branch(x, y, angle, length, thickness, depth):
        if depth <= 0 or length <= 0:
            return
        for i in range(int(length)):
            nx = int(x + i * math.cos(angle))
            ny = int(y + i * math.sin(angle))
            for t in range(-thickness, thickness + 1):
                px = nx + int(t * math.cos(angle + math.pi / 2))
                py = ny + int(t * math.sin(angle + math.pi / 2))
                if 0 <= py < SPRITE_SIZE and 0 <= px < SPRITE_SIZE:
                    grid[py, px] = c['body'] if depth > 1 else c['accent']
        end_x = x + length * math.cos(angle)
        end_y = y + length * math.sin(angle)
        if rng.random() < 0.7:
            spread = rng.uniform(0.3, 0.8)
            branch(end_x, end_y, angle - spread, length * 0.7, max(0, thickness - 1), depth - 1)
            branch(end_x, end_y, angle + spread, length * 0.7, max(0, thickness - 1), depth - 1)

    base_x = SPRITE_SIZE // 2 - 1 + rng.randint(-2, 3)
    n_trunks = rng.randint(1, 3)
    for _ in range(n_trunks):
        bx = base_x + rng.randint(-2, 3)
        angle = -math.pi / 2 + rng.uniform(-0.3, 0.3)
        branch(bx, SPRITE_SIZE - 1, angle, rng.randint(4, 7), 1, rng.randint(2, 4))

    shade_edges(grid, c['body'], c['body_dark'])
    return grid


# --- Category 3: Top-heavy / bell-shaped ---

def gen_bell(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx = SPRITE_SIZE // 2 - 1 + rng.randint(-1, 2)
    bell_top = rng.randint(1, 4)
    bell_bottom = rng.randint(6, 9)
    rx = rng.randint(3, 6)
    cy_bell = (bell_top + bell_bottom) // 2
    ry_bell = (bell_bottom - bell_top) // 2

    for y in range(bell_top, bell_bottom + 1):
        for x in range(max(0, cx - rx), min(SPRITE_SIZE, cx + rx + 1)):
            dx = (x - cx) / max(rx, 0.5)
            dy = (y - cy_bell) / max(ry_bell, 0.5)
            if dx * dx + dy * dy <= 1.0:
                grid[y, x] = c['body']

    shade_edges(grid, c['body'], c['body_dark'])

    n_tentacles = rng.randint(3, 7)
    for i in range(n_tentacles):
        tx = cx - rx + 1 + i * (2 * rx) // max(n_tentacles - 1, 1)
        tx = max(1, min(SPRITE_SIZE - 2, tx))
        t_len = rng.randint(3, SPRITE_SIZE - bell_bottom - 1)
        for dy in range(t_len):
            ty = bell_bottom + 1 + dy
            wobble = int(math.sin(dy * 0.8 + i) * 1.5)
            fx = max(0, min(SPRITE_SIZE - 1, tx + wobble))
            if 0 <= ty < SPRITE_SIZE:
                grid[ty, fx] = c['tentacle']

    return grid


# --- Category 4: Bulbous ---

def gen_octopus(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx, cy = SPRITE_SIZE // 2 - 1, 4
    r = rng.randint(3, 4)
    draw_circle(grid, cx, cy, r, c['body'])
    shade_edges(grid, c['body'], c['body_dark'])
    for side in [-1, 1]:
        ex = cx + side * (r - 1)
        if 0 <= ex < SPRITE_SIZE:
            grid[cy, ex] = c['eye']
    n_arms = 8
    for i in range(n_arms):
        angle = math.pi * 0.1 + math.pi * 0.8 * i / (n_arms - 1)
        arm_len = rng.randint(4, 8)
        ax, ay = float(cx), float(cy + r)
        curl = rng.uniform(-0.1, 0.1)
        for d in range(arm_len):
            ax += math.cos(angle + curl * d)
            ay += 0.8
            ix, iy = int(ax), int(ay)
            if 0 <= iy < SPRITE_SIZE and 0 <= ix < SPRITE_SIZE:
                grid[iy, ix] = c['tentacle'] if d > 1 else c['body']
    return grid


# --- Category 5: Amorphous ---

def gen_blob(zone, rng):
    grid = np.zeros((SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
    c = zone_colors(zone, rng)
    cx, cy = SPRITE_SIZE // 2 - 1, SPRITE_SIZE // 2 - 1
    x, y = cx, cy
    n_steps = rng.randint(40, 100)
    for _ in range(n_steps):
        if 0 <= y < SPRITE_SIZE and 0 <= x < SPRITE_SIZE:
            grid[y, x] = c['body']
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dx, dy_step = dirs[rng.randint(0, 4)]
        x = max(1, min(SPRITE_SIZE - 2, x + dx))
        y = max(1, min(SPRITE_SIZE - 2, y + dy_step))
    shade_edges(grid, c['body'], c['body_dark'])
    n_eyes = rng.randint(1, 4)
    for _ in range(n_eyes):
        ex = cx + rng.randint(-3, 4)
        ey = cy + rng.randint(-3, 4)
        if 0 <= ey < SPRITE_SIZE and 0 <= ex < SPRITE_SIZE and grid[ey, ex] == c['body']:
            grid[ey, ex] = c['eye']
    add_glow_dots(grid, rng, c['glow'], count=2, zone=zone)
    return grid


# --- Master generator ---

GENERATORS = {
    0: [gen_torpedo, gen_round],
    1: [gen_crab, gen_starfish],
    2: [gen_branching],
    3: [gen_bell],
    4: [gen_octopus],
    5: [gen_blob],
}


def generate_dataset(n_sprites: int = 30000, seed: int = 42) -> list[tuple[int, int, np.ndarray]]:
    """Generate a diverse dataset of sprites."""
    rng = np.random.RandomState(seed)
    sprites = []
    n_zones = len(ZONE_INDICES)
    n_cats = len(GENERATORS)
    per_combo = n_sprites // (n_zones * n_cats)

    for zone in range(n_zones):
        for cat in range(n_cats):
            gens = GENERATORS[cat]
            for i in range(per_combo):
                gen_fn = gens[rng.randint(0, len(gens))]
                grid = gen_fn(zone, rng)
                if rng.random() < 0.2:
                    n_noise = rng.randint(1, 4)
                    for _ in range(n_noise):
                        nx, ny = rng.randint(0, SPRITE_SIZE), rng.randint(0, SPRITE_SIZE)
                        if grid[ny, nx] > 0:
                            grid[ny, nx] = max(1, min(63, int(grid[ny, nx]) + rng.randint(-2, 3)))
                if zone >= 3 and rng.random() < 0.4:
                    add_glow_dots(grid, rng,
                        rng.choice(list(ZONE_INDICES[zone])),
                        count=rng.randint(1, 4), zone=zone)
                sprites.append((zone, cat, grid))

    indices = list(range(len(sprites)))
    rng.shuffle(indices)
    sprites = [sprites[i] for i in indices]
    return sprites


def save_bin(sprites, out_path):
    """Save as .bin for SpriteDataset."""
    with open(out_path, 'wb') as f:
        for zone, cat, grid in sprites:
            chunk = bytes([TOK_BOS, TOK_ZONE_0 + zone, TOK_CAT_0 + cat])
            chunk += np.clip(grid, 0, NUM_PALETTE_COLORS - 1).flatten().astype(np.uint8).tobytes()
            f.write(chunk)
    print(f"Saved {len(sprites)} sprites to {out_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=30000, help='Number of sprites')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print(f"Generating {args.count} synthetic sprites...")
    sprites = generate_dataset(args.count, args.seed)

    print(f"\nGenerated {len(sprites)} sprites")
    print(f"  Zones: {len(ZONE_INDICES)}, Categories: {len(GENERATORS)}")

    out_dir = PROJECT_ROOT / 'data' / 'processed'
    out_dir.mkdir(parents=True, exist_ok=True)
    save_bin(sprites, out_dir / 'synthetic_sprites.bin')
