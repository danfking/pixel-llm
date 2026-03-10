/**
 * Abyssal Oracle — Sprite Post-Process Shading (JS port)
 *
 * Applies pixel-art-style lighting to flat model output:
 *   1. Build palette luminance ramps (light <-> dark variants per color)
 *   2. Compute per-pixel ambient occlusion (neighbor density)
 *   3. Apply directional light (top-left highlight, bottom-right shadow)
 *   4. Edge darkening for silhouette definition
 *   5. Height-based interior highlight
 *
 * Works on palette indices (0-63). Outputs shaded palette indices, staying
 * within the 64-color palette — no RGB interpolation needed.
 *
 * Ported from model/train/shade.py
 */

// ─── Palette Analysis ───

function hexToRgb(h) {
  h = h.replace('#', '');
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function rgbToHsl(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  let h = 0, s = 0;
  const l = (mx + mn) / 2;

  if (mx !== mn) {
    const d = mx - mn;
    s = l > 0.5 ? d / (2.0 - mx - mn) : d / (mx + mn);
    if (mx === r) h = (g - b) / d + (g < b ? 6.0 : 0.0);
    else if (mx === g) h = (b - r) / d + 2.0;
    else h = (r - g) / d + 4.0;
    h /= 6.0;
  }

  return [h, s, l];
}

function hueDistance(h1, h2) {
  const d = Math.abs(h1 - h2);
  return Math.min(d, 1.0 - d);
}

function rampScore(rgbSrc, hslSrc, rgbDst, hslDst, wantDarker) {
  const [hS, sS, lS] = hslSrc;
  const [hD, sD, lD] = hslDst;

  const bothAchromatic = sS < 0.08 && sD < 0.08;
  let huePen;
  if (bothAchromatic) huePen = 0.0;
  else if (sS < 0.08 || sD < 0.08) huePen = 0.3;
  else huePen = hueDistance(hS, hD) * 8.0;

  const lDiff = lD - lS;
  let stepPen;
  if (wantDarker) {
    if (lDiff >= 0) return 999.0;
    if (Math.abs(lDiff) < 0.03) return 999.0;
    stepPen = Math.abs(lDiff);
  } else {
    if (lDiff <= 0) return 999.0;
    if (Math.abs(lDiff) < 0.03) return 999.0;
    stepPen = Math.abs(lDiff);
  }

  const satPen = Math.abs(sS - sD) * 2.0;
  return huePen + stepPen * 0.5 + satPen;
}

function pickProgressive(srcIdx, scoredCandidates, hsls, steps, darker) {
  const result = [];
  let lastL = hsls[srcIdx][2];

  for (const [j, score] of scoredCandidates) {
    const lJ = hsls[j][2];
    if (darker && lJ < lastL - 0.02) {
      result.push(j);
      lastL = lJ;
    } else if (!darker && lJ > lastL + 0.02) {
      result.push(j);
      lastL = lJ;
    }
    if (result.length >= steps) break;
  }

  return result;
}

/**
 * Build light/dark ramp for each palette color.
 * @param {string[]} paletteHex - Array of hex color strings
 * @param {number} steps - Number of ramp steps (default 3)
 * @returns {Map<number, {darker: number[], lighter: number[]}>}
 */
export function buildShadeRamps(paletteHex, steps = 3) {
  const n = paletteHex.length;
  const rgbs = paletteHex.map(c => hexToRgb(c));
  const hsls = rgbs.map(([r, g, b]) => rgbToHsl(r, g, b));

  const ramps = new Map();

  for (let i = 0; i < n; i++) {
    if (i === 0) {
      ramps.set(i, {
        darker: new Array(steps).fill(i),
        lighter: new Array(steps).fill(i),
      });
      continue;
    }

    const darkerScored = [];
    const lighterScored = [];

    for (let j = 1; j < n; j++) {
      if (j === i) continue;
      const darkScore = rampScore(rgbs[i], hsls[i], rgbs[j], hsls[j], true);
      const lightScore = rampScore(rgbs[i], hsls[i], rgbs[j], hsls[j], false);
      if (darkScore < 100) darkerScored.push([j, darkScore]);
      if (lightScore < 100) lighterScored.push([j, lightScore]);
    }

    darkerScored.sort((a, b) => a[1] - b[1]);
    lighterScored.sort((a, b) => a[1] - b[1]);

    const darker = pickProgressive(i, darkerScored, hsls, steps, true);
    const lighter = pickProgressive(i, lighterScored, hsls, steps, false);

    while (darker.length < steps) darker.push(darker.length > 0 ? darker[darker.length - 1] : i);
    while (lighter.length < steps) lighter.push(lighter.length > 0 ? lighter[lighter.length - 1] : i);

    ramps.set(i, { darker, lighter });
  }

  return ramps;
}

// ─── Shading Pipeline ───

function computeNeighborDensity(grid, h, w) {
  const density = new Float32Array(h * w);

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dy === 0 && dx === 0) continue;
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          if (grid[r * w + c] === 0) continue;
          const nr = r + dy, nc = c + dx;
          if (nr >= 0 && nr < h && nc >= 0 && nc < w && grid[nr * w + nc] > 0) {
            density[r * w + c]++;
          }
        }
      }
    }
  }

  return density;
}

function computeEdgeInfo(grid, h, w) {
  const edgeMask = new Float32Array(h * w);
  const edgeNormalX = new Float32Array(h * w);
  const edgeNormalY = new Float32Array(h * w);

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === 0) continue;

      let nx = 0, ny = 0;
      let isEdge = false;

      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dy === 0 && dx === 0) continue;
          const nr = r + dy, nc = c + dx;
          if (nr < 0 || nr >= h || nc < 0 || nc >= w || grid[nr * w + nc] === 0) {
            isEdge = true;
            nx += dx;
            ny += dy;
          }
        }
      }

      if (isEdge) {
        const idx = r * w + c;
        edgeMask[idx] = 1.0;
        const len = Math.sqrt(nx * nx + ny * ny);
        if (len > 0) {
          edgeNormalX[idx] = nx / len;
          edgeNormalY[idx] = ny / len;
        }
      }
    }
  }

  return { edgeMask, edgeNormalX, edgeNormalY };
}

function computeDirectionalLight(grid, h, w, lightDirX, lightDirY) {
  const lightMap = new Float32Array(h * w);

  // Find bounding box
  let minR = h, maxR = 0, minC = w, maxC = 0;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] > 0) {
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (c < minC) minC = c;
        if (c > maxC) maxC = c;
      }
    }
  }
  if (minR > maxR) return lightMap;

  const cy = (minR + maxR) / 2;
  const cx = (minC + maxC) / 2;
  const spanR = Math.max(maxR - minR, 1);
  const spanC = Math.max(maxC - minC, 1);

  let lx = lightDirX, ly = lightDirY;
  const ll = Math.sqrt(lx * lx + ly * ly);
  if (ll > 0) { lx /= ll; ly /= ll; }

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === 0) continue;
      const dy = (r - cy) / (spanR * 0.5);
      const dx = (c - cx) / (spanC * 0.5);
      lightMap[r * w + c] = -(dx * lx + dy * ly);
    }
  }

  return lightMap;
}

function computeHeightMap(grid, h, w) {
  const height = new Float32Array(h * w);
  const current = new Float32Array(h * w);

  for (let i = 0; i < h * w; i++) {
    current[i] = grid[i] > 0 ? 1 : 0;
  }

  const maxIter = Math.floor(Math.min(h, w) / 2);
  for (let iter = 0; iter < maxIter; iter++) {
    const eroded = new Float32Array(h * w);
    let anyEroded = false;

    for (let r = 1; r < h - 1; r++) {
      for (let c = 1; c < w - 1; c++) {
        const idx = r * w + c;
        if (current[idx] > 0 &&
            current[(r - 1) * w + c] > 0 && current[(r + 1) * w + c] > 0 &&
            current[r * w + (c - 1)] > 0 && current[r * w + (c + 1)] > 0) {
          eroded[idx] = 1;
          anyEroded = true;
        }
      }
    }

    for (let i = 0; i < h * w; i++) height[i] += eroded[i];
    current.set(eroded);
    if (!anyEroded) break;
  }

  let mx = 0;
  for (let i = 0; i < h * w; i++) if (height[i] > mx) mx = height[i];
  if (mx > 0) for (let i = 0; i < h * w; i++) height[i] /= mx;

  return height;
}

/**
 * Apply shading to a flat sprite.
 *
 * @param {Uint8Array} pixels - Flat array of palette indices (row-major, size*size)
 * @param {number} size - Sprite width/height (e.g. 32)
 * @param {Map<number, {darker: number[], lighter: number[]}>} ramps - From buildShadeRamps()
 * @param {object} opts - Shading options
 * @param {number} opts.lightDirX - Light direction X (-0.7 = from left)
 * @param {number} opts.lightDirY - Light direction Y (-0.7 = from top)
 * @param {number} opts.aoStrength - Ambient occlusion strength (0-1)
 * @param {number} opts.lightStrength - Directional light strength (0-1)
 * @param {number} opts.edgeDarken - Edge shadow strength (0-1)
 * @param {number} opts.heightHighlight - Interior height brightness (0-1)
 * @returns {Uint8Array} Shaded pixel array (same length)
 */
export function shadeSprite(pixels, size, ramps, opts = {}) {
  const {
    lightDirX = -0.7,
    lightDirY = -0.7,
    aoStrength = 0.4,
    lightStrength = 0.7,
    edgeDarken = 0.5,
    heightHighlight = 0.4,
  } = opts;

  const h = size, w = size;
  const result = new Uint8Array(pixels);

  // Check for any opaque pixels
  let hasOpaque = false;
  for (let i = 0; i < h * w; i++) {
    if (pixels[i] > 0) { hasOpaque = true; break; }
  }
  if (!hasOpaque) return result;

  // Compute shading factors
  const density = computeNeighborDensity(pixels, h, w);
  const { edgeMask, edgeNormalX, edgeNormalY } = computeEdgeInfo(pixels, h, w);
  const lightMap = computeDirectionalLight(pixels, h, w, lightDirX, lightDirY);
  const heightMap = computeHeightMap(pixels, h, w);

  // Normalize light direction for edge dot product
  let lx = lightDirX, ly = lightDirY;
  const ll = Math.sqrt(lx * lx + ly * ly);
  if (ll > 0) { lx /= ll; ly /= ll; }

  const defaultRamp = (idx) => ({ darker: [idx, idx, idx], lighter: [idx, idx, idx] });

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const i = r * w + c;
      if (pixels[i] === 0) continue;

      const idx = pixels[i];
      const ramp = ramps.get(idx) || defaultRamp(idx);

      let shadeVal = 0;

      // 1. Directional light
      shadeVal += lightMap[i] * lightStrength;

      // 2. Height highlight
      shadeVal += heightMap[i] * heightHighlight;

      // 3. AO
      const neighborRatio = density[i] / 8.0;
      shadeVal -= (1.0 - neighborRatio) * aoStrength * 0.3;

      // 4. Edge shading
      if (edgeMask[i] > 0) {
        const nx = edgeNormalX[i];
        const ny = edgeNormalY[i];
        const edgeDot = nx * (-lx) + ny * (-ly);

        if (edgeDot > 0) {
          shadeVal -= edgeDot * edgeDarken;
        } else {
          shadeVal -= edgeDot * edgeDarken * 0.3;
        }
      }

      // Map to ramp steps
      if (shadeVal < -0.08) {
        const t = Math.min(Math.abs(shadeVal) / 0.6, 1.0);
        const step = Math.min(Math.floor(t * ramp.darker.length), ramp.darker.length - 1);
        result[i] = ramp.darker[step];
      } else if (shadeVal > 0.1) {
        const t = Math.min(shadeVal / 0.7, 1.0);
        const step = Math.min(Math.floor(t * ramp.lighter.length), ramp.lighter.length - 1);
        result[i] = ramp.lighter[step];
      }
    }
  }

  return result;
}

// ─── Cached singleton ───

let _cachedRamps = null;

/**
 * Build and cache shade ramps for a palette.
 * @param {string[]} paletteHex
 * @returns {Map<number, {darker: number[], lighter: number[]}>}
 */
export function getOrBuildRamps(paletteHex) {
  if (!_cachedRamps) {
    _cachedRamps = buildShadeRamps(paletteHex, 3);
  }
  return _cachedRamps;
}
