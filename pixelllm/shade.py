"""PixelLLM — Sprite Post-Process Shading

Applies pixel-art-style lighting to flat model output:
  1. Build palette luminance ramps (light <-> dark variants per color)
  2. Compute per-pixel ambient occlusion (neighbor density)
  3. Apply directional light (top-left highlight, bottom-right shadow)
  4. Edge darkening for silhouette definition
  5. Height-based interior highlight

Works on palette indices (0-63). Outputs shaded palette indices, staying
within the 64-color palette — no RGB interpolation needed.

Usable from Python (showcase scripts) and portable to JS (browser viewer).
"""

import json
import math
import numpy as np
from pathlib import Path

from .config import DEFAULT_PALETTE_PATH


# --- Palette Analysis ---

def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_hsl(r: int, g: int, b: int) -> tuple[float, float, float]:
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    l = (mx + mn) / 2.0

    if mx == mn:
        h = s = 0.0
    else:
        d = mx - mn
        s = d / (2.0 - mx - mn) if l > 0.5 else d / (mx + mn)
        if mx == r:
            h = (g - b) / d + (6.0 if g < b else 0.0)
        elif mx == g:
            h = (b - r) / d + 2.0
        else:
            h = (r - g) / d + 4.0
        h /= 6.0

    return (h, s, l)


def hue_distance(h1: float, h2: float) -> float:
    """Circular hue distance (0-0.5)."""
    d = abs(h1 - h2)
    return min(d, 1.0 - d)


def _ramp_score(rgb_src, hsl_src, rgb_dst, hsl_dst, want_darker: bool) -> float:
    """Score a candidate ramp entry. Lower = better match."""
    h_s, s_s, l_s = hsl_src
    h_d, s_d, l_d = hsl_dst

    both_achromatic = s_s < 0.08 and s_d < 0.08
    if both_achromatic:
        hue_pen = 0.0
    elif s_s < 0.08 or s_d < 0.08:
        hue_pen = 0.3
    else:
        hue_pen = hue_distance(h_s, h_d) * 8.0

    l_diff = l_d - l_s
    if want_darker:
        if l_diff >= 0:
            return 999.0
        step_pen = abs(l_diff)
        if abs(l_diff) < 0.03:
            return 999.0
    else:
        if l_diff <= 0:
            return 999.0
        step_pen = abs(l_diff)
        if abs(l_diff) < 0.03:
            return 999.0

    sat_pen = abs(s_s - s_d) * 2.0
    return hue_pen + step_pen * 0.5 + sat_pen


def build_shade_ramps(palette_hex: list[str], steps: int = 3) -> dict:
    """Build light/dark ramp for each palette color."""
    n = len(palette_hex)
    rgbs = [hex_to_rgb(c) for c in palette_hex]
    hsls = [rgb_to_hsl(*rgb) for rgb in rgbs]

    ramps = {}
    for i in range(n):
        if i == 0:
            ramps[i] = {"darker": [i] * steps, "lighter": [i] * steps}
            continue

        darker_scored = []
        lighter_scored = []

        for j in range(1, n):
            if j == i:
                continue
            dark_score = _ramp_score(rgbs[i], hsls[i], rgbs[j], hsls[j], want_darker=True)
            light_score = _ramp_score(rgbs[i], hsls[i], rgbs[j], hsls[j], want_darker=False)
            if dark_score < 100:
                darker_scored.append((j, dark_score))
            if light_score < 100:
                lighter_scored.append((j, light_score))

        darker_scored.sort(key=lambda x: x[1])
        lighter_scored.sort(key=lambda x: x[1])

        darker = _pick_progressive(i, darker_scored, hsls, steps, darker=True)
        lighter = _pick_progressive(i, lighter_scored, hsls, steps, darker=False)

        while len(darker) < steps:
            darker.append(darker[-1] if darker else i)
        while len(lighter) < steps:
            lighter.append(lighter[-1] if lighter else i)

        ramps[i] = {"darker": darker, "lighter": lighter}

    return ramps


def _pick_progressive(src_idx, scored_candidates, hsls, steps, darker):
    """Pick ramp entries that are progressively darker/lighter."""
    result = []
    last_l = hsls[src_idx][2]

    for j, score in scored_candidates:
        l_j = hsls[j][2]
        if darker and l_j < last_l - 0.02:
            result.append(j)
            last_l = l_j
        elif not darker and l_j > last_l + 0.02:
            result.append(j)
            last_l = l_j

        if len(result) >= steps:
            break

    return result


# --- Shading Pipeline ---

def compute_neighbor_density(grid: np.ndarray) -> np.ndarray:
    """Count opaque neighbors for each pixel (0-8). Used for AO."""
    h, w = grid.shape
    opaque = (grid > 0).astype(np.float32)
    density = np.zeros_like(opaque)

    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(opaque)
            sy = max(0, dy)
            ey = min(h, h + dy)
            sx = max(0, dx)
            ex = min(w, w + dx)
            shifted[sy - dy : ey - dy, sx - dx : ex - dx] = opaque[sy:ey, sx:ex]
            density += shifted

    return density


def compute_edge_info(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find silhouette edges and compute edge normal direction."""
    h, w = grid.shape
    opaque = grid > 0
    edge = np.zeros((h, w), dtype=np.float32)
    normal = np.zeros((h, w, 2), dtype=np.float32)

    for r in range(h):
        for c in range(w):
            if not opaque[r, c]:
                continue
            nx, ny = 0.0, 0.0
            is_edge = False
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    nr, nc = r + dy, c + dx
                    if nr < 0 or nr >= h or nc < 0 or nc >= w or not opaque[nr, nc]:
                        is_edge = True
                        nx += dx
                        ny += dy

            if is_edge:
                edge[r, c] = 1.0
                length = math.sqrt(nx * nx + ny * ny)
                if length > 0:
                    normal[r, c, 0] = nx / length
                    normal[r, c, 1] = ny / length

    return edge, normal


def compute_directional_light(
    grid: np.ndarray, light_dir: tuple[float, float] = (-0.7, -0.7)
) -> np.ndarray:
    """Compute per-pixel light intensity from directional light."""
    h, w = grid.shape
    opaque = grid > 0

    rows, cols = np.where(opaque)
    if len(rows) == 0:
        return np.zeros((h, w), dtype=np.float32)

    cy = (rows.min() + rows.max()) / 2.0
    cx = (cols.min() + cols.max()) / 2.0
    span_r = max(rows.max() - rows.min(), 1)
    span_c = max(cols.max() - cols.min(), 1)

    lx, ly = light_dir
    light_len = math.sqrt(lx * lx + ly * ly)
    if light_len > 0:
        lx /= light_len
        ly /= light_len

    light_map = np.zeros((h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            if not opaque[r, c]:
                continue
            dy = (r - cy) / (span_r * 0.5)
            dx = (c - cx) / (span_c * 0.5)
            dot = dx * lx + dy * ly
            light_map[r, c] = -dot

    return light_map


def compute_height_map(grid: np.ndarray) -> np.ndarray:
    """Estimate height from distance to nearest transparent pixel."""
    h, w = grid.shape
    opaque = grid > 0

    height = np.zeros((h, w), dtype=np.float32)
    current = opaque.astype(np.float32)

    for _ in range(min(h, w) // 2):
        eroded = np.zeros_like(current)
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if current[r, c] > 0:
                    if (current[r - 1, c] > 0 and current[r + 1, c] > 0 and
                            current[r, c - 1] > 0 and current[r, c + 1] > 0):
                        eroded[r, c] = 1.0
        height += eroded
        current = eroded
        if eroded.sum() == 0:
            break

    mx = height.max()
    if mx > 0:
        height /= mx

    return height


def shade_sprite(
    grid: np.ndarray,
    ramps: dict,
    light_dir: tuple[float, float] = (-0.7, -0.7),
    ao_strength: float = 0.4,
    light_strength: float = 0.7,
    edge_darken: float = 0.5,
    height_highlight: float = 0.4,
) -> np.ndarray:
    """Apply shading to a flat sprite."""
    h, w = grid.shape
    result = grid.copy()
    opaque = grid > 0

    if not opaque.any():
        return result

    density = compute_neighbor_density(grid)
    edge_mask, edge_normal = compute_edge_info(grid)
    light_map = compute_directional_light(grid, light_dir)
    height_map = compute_height_map(grid)

    lx, ly = light_dir
    ll = math.sqrt(lx * lx + ly * ly)
    if ll > 0:
        lx, ly = lx / ll, ly / ll

    for r in range(h):
        for c in range(w):
            if not opaque[r, c]:
                continue

            idx = int(grid[r, c])
            ramp = ramps.get(idx, {"darker": [idx] * 3, "lighter": [idx] * 3})

            shade_val = 0.0
            shade_val += light_map[r, c] * light_strength
            shade_val += height_map[r, c] * height_highlight

            neighbor_ratio = density[r, c] / 8.0
            shade_val -= (1.0 - neighbor_ratio) * ao_strength * 0.3

            if edge_mask[r, c] > 0:
                nx = edge_normal[r, c, 0]
                ny = edge_normal[r, c, 1]
                edge_dot = nx * (-lx) + ny * (-ly)

                if edge_dot > 0:
                    shade_val -= edge_dot * edge_darken
                else:
                    shade_val -= edge_dot * edge_darken * 0.3

            if shade_val < -0.08:
                t = min(abs(shade_val) / 0.6, 1.0)
                step = min(int(t * len(ramp["darker"])), len(ramp["darker"]) - 1)
                result[r, c] = ramp["darker"][step]
            elif shade_val > 0.1:
                t = min(shade_val / 0.7, 1.0)
                step = min(int(t * len(ramp["lighter"])), len(ramp["lighter"]) - 1)
                result[r, c] = ramp["lighter"][step]

    return result


# --- Convenience ---

_cached_ramps = None
_cached_palette = None


def load_palette_and_ramps(
    palette_path: str | Path | None = None,
) -> tuple[list[str], dict]:
    """Load palette and build shade ramps (cached)."""
    global _cached_ramps, _cached_palette

    if _cached_ramps is not None and _cached_palette is not None:
        return _cached_palette, _cached_ramps

    if palette_path is None:
        palette_path = DEFAULT_PALETTE_PATH

    with open(palette_path) as f:
        data = json.load(f)

    palette_hex = data["master_palette"]["colors"]
    ramps = build_shade_ramps(palette_hex, steps=3)

    _cached_palette = palette_hex
    _cached_ramps = ramps
    return palette_hex, ramps


def shade(grid: np.ndarray, **kwargs) -> np.ndarray:
    """One-call shading: load palette, build ramps, shade sprite."""
    _, ramps = load_palette_and_ramps()
    return shade_sprite(grid, ramps, **kwargs)


if __name__ == "__main__":
    palette_hex, ramps = load_palette_and_ramps()
    print(f"Palette: {len(palette_hex)} colors")
    print(f"Ramps built for {len(ramps)} indices")

    for idx in [5, 6, 7, 15, 17, 19, 23, 29, 30, 42, 49]:
        r = ramps[idx]
        print(f"  #{idx:2d} ({palette_hex[idx]}): "
              f"darker={[palette_hex[d] for d in r['darker']]} "
              f"lighter={[palette_hex[l] for l in r['lighter']]}")
