import * as THREE from 'three';
import { marchingCubes } from './marching-cubes.js';

/**
 * Smooth Marching Cubes creature extruder.
 * Same API as the legacy voxel-extruder: extrudeSprite, rebuildCreatureMesh, extrudeComposite.
 * Converts sprites into smooth organic meshes via Gaussian-blurred scalar fields + MC.
 */

const _hsl = {};

/** Category-specific depth multipliers — shapes how "round" each creature type appears in Z */
const CATEGORY_DEPTH_MULT = {
  ReefFish: 0.5,
  Grazer: 0.7,
  Coral: 1.0,
  Jellyfish: 0.9,
  Cryptic: 0.8,
  Pelagic: 1.0,
};

/** Glowy categories get emissive materials */
const GLOW_CATEGORIES = new Set(['Jellyfish', 'Pelagic']);

/** Boost color saturation +40%, lightness +15% for tropical reef vibrancy */
function boostColor(color) {
  color.getHSL(_hsl);
  _hsl.s = Math.min(1, _hsl.s + 0.4);
  _hsl.l = Math.min(1, _hsl.l + 0.15);
  color.setHSL(_hsl.h, _hsl.s, _hsl.l);
  return color;
}

/**
 * Compute edge-distance for each pixel using flood fill from transparent edges.
 */
function computeEdgeDistance(pixels, size) {
  const dist = Array.from({ length: size }, () => new Float32Array(size));
  const queue = [];

  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++)
      dist[r][c] = pixels[r][c] === 0 ? 0 : 999;

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (pixels[r][c] === 0) continue;
      let isEdge = r === 0 || r === size - 1 || c === 0 || c === size - 1;
      if (!isEdge) {
        const neighbors = [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]];
        for (const [nr, nc] of neighbors) {
          if (nr >= 0 && nr < size && nc >= 0 && nc < size && pixels[nr][nc] === 0) {
            isEdge = true;
            break;
          }
        }
      }
      if (isEdge) {
        dist[r][c] = 1;
        queue.push([r, c]);
      }
    }
  }

  let head = 0;
  while (head < queue.length) {
    const [r, c] = queue[head++];
    const d = dist[r][c];
    const neighbors = [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]];
    for (const [nr, nc] of neighbors) {
      if (nr >= 0 && nr < size && nc >= 0 && nc < size && dist[nr][nc] > d + 1) {
        dist[nr][nc] = d + 1;
        queue.push([nr, nc]);
      }
    }
  }

  return dist;
}

/**
 * 1D Gaussian kernel (normalized, 5-tap).
 */
function gaussianKernel1D(sigma, radius) {
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let sum = 0;
  for (let i = 0; i < size; i++) {
    const x = i - radius;
    kernel[i] = Math.exp(-(x * x) / (2 * sigma * sigma));
    sum += kernel[i];
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  return kernel;
}

/**
 * 3D separable Gaussian blur on a flat Float32Array field.
 */
function blur3D(field, dimX, dimY, dimZ, sigma) {
  const radius = 2; // 5-tap
  const kernel = gaussianKernel1D(sigma, radius);
  const temp = new Float32Array(field.length);

  function idx(x, y, z) { return x + y * dimX + z * dimX * dimY; }

  // Blur X
  for (let z = 0; z < dimZ; z++)
    for (let y = 0; y < dimY; y++)
      for (let x = 0; x < dimX; x++) {
        let v = 0;
        for (let k = -radius; k <= radius; k++) {
          const xx = Math.max(0, Math.min(dimX - 1, x + k));
          v += field[idx(xx, y, z)] * kernel[k + radius];
        }
        temp[idx(x, y, z)] = v;
      }

  // Blur Y
  const temp2 = new Float32Array(field.length);
  for (let z = 0; z < dimZ; z++)
    for (let y = 0; y < dimY; y++)
      for (let x = 0; x < dimX; x++) {
        let v = 0;
        for (let k = -radius; k <= radius; k++) {
          const yy = Math.max(0, Math.min(dimY - 1, y + k));
          v += temp[idx(x, yy, z)] * kernel[k + radius];
        }
        temp2[idx(x, y, z)] = v;
      }

  // Blur Z
  const out = new Float32Array(field.length);
  for (let z = 0; z < dimZ; z++)
    for (let y = 0; y < dimY; y++)
      for (let x = 0; x < dimX; x++) {
        let v = 0;
        for (let k = -radius; k <= radius; k++) {
          const zz = Math.max(0, Math.min(dimZ - 1, z + k));
          v += temp2[idx(x, y, zz)] * kernel[k + radius];
        }
        out[idx(x, y, z)] = v;
      }

  return out;
}

/**
 * Build a smooth mesh from sprite pixel data using Marching Cubes.
 */
function buildSmoothMesh(pixels, palette, category, size) {
  const edgeDist = computeEdgeDistance(pixels, size);
  const mult = CATEGORY_DEPTH_MULT[category] ?? 0.8;

  // Bounding box
  let minR = size, maxR = 0, minC = size, maxC = 0;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++)
      if (pixels[r][c] !== 0) {
        minR = Math.min(minR, r); maxR = Math.max(maxR, r);
        minC = Math.min(minC, c); maxC = Math.max(maxC, c);
      }
  const bbWidth = maxC - minC + 1;
  const bbHeight = maxR - minR + 1;
  const maxDepth = Math.max(Math.min(bbWidth, bbHeight), 2);

  let maxEdgeDist = 1;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++)
      if (pixels[r][c] !== 0 && edgeDist[r][c] > maxEdgeDist)
        maxEdgeDist = edgeDist[r][c];
  const depthScale = maxEdgeDist > 1 ? (maxDepth - 1) / (maxEdgeDist - 1) : 1;

  // Scalar field dimensions: 2x in all axes + padding for blur border
  const padXY = 3; // blur radius + 1
  const padZ = 3;
  const dimX = size * 2 + padXY * 2;
  const dimY = size * 2 + padXY * 2;
  const maxZExtent = Math.ceil(maxDepth * mult) + 1; // half-extent at 2x = depth
  const dimZ = maxZExtent * 2 + padZ * 2 + 2;

  // Build binary occupancy field
  const field = new Float32Array(dimX * dimY * dimZ);

  function fidx(x, y, z) { return x + y * dimX + z * dimX * dimY; }

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (pixels[r][c] === 0) continue;

      const d = edgeDist[r][c];
      const scaled = 1 + (d - 1) * depthScale;
      const depth = Math.max(Math.round(Math.min(scaled, maxDepth) * mult), 1);

      // 2x upscale in all axes
      const fx0 = c * 2 + padXY;
      const fy0 = (size - 1 - r) * 2 + padXY;
      const zCenter = Math.floor(dimZ / 2);
      // Original half-extent is depth/2; at 2x upscale, half-extent = depth
      const zHalf = depth;

      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const fx = fx0 + dx;
          const fy = fy0 + dy;
          for (let z = zCenter - zHalf; z <= zCenter + zHalf; z++) {
            if (z >= 0 && z < dimZ && fx < dimX && fy < dimY) {
              field[fidx(fx, fy, z)] = 1.0;
            }
          }
        }
      }
    }
  }

  // Gaussian blur for organic shapes
  const blurred = blur3D(field, dimX, dimY, dimZ, 1.2);

  // Run Marching Cubes
  const mc = marchingCubes(blurred, [dimX, dimY, dimZ], 0.5);

  if (mc.indices.length === 0) {
    return { group: new THREE.Group(), dominantColor: new THREE.Color(0xffffff) };
  }

  // Build downsampled + dilated 2D color map for smooth per-face color patches.
  // Downsample to ~8x8 using mode voting per block, then BFS dilate.
  const blockSize = Math.max(2, Math.round(size / 8));
  const dsSize = Math.ceil(size / blockSize);
  const colorMap = Array.from({ length: dsSize }, () => new Uint8Array(dsSize));

  // Mode-vote downsample: each block picks the most frequent opaque color
  for (let br = 0; br < dsSize; br++) {
    for (let bc = 0; bc < dsSize; bc++) {
      const counts = new Map();
      for (let dr = 0; dr < blockSize; dr++) {
        for (let dc = 0; dc < blockSize; dc++) {
          const r = br * blockSize + dr;
          const c = bc * blockSize + dc;
          if (r < size && c < size && pixels[r][c] !== 0) {
            const v = pixels[r][c];
            counts.set(v, (counts.get(v) || 0) + 1);
          }
        }
      }
      let best = 0, bestN = 0;
      for (const [v, n] of counts) {
        if (n > bestN) { bestN = n; best = v; }
      }
      colorMap[br][bc] = best;
    }
  }

  // BFS dilate to fill empty blocks
  {
    const q = [];
    for (let r = 0; r < dsSize; r++)
      for (let c = 0; c < dsSize; c++)
        if (colorMap[r][c] !== 0) q.push(r, c);
    let h = 0;
    while (h < q.length) {
      const qr = q[h++], qc = q[h++];
      const col = colorMap[qr][qc];
      for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
        const nr = qr + dr, nc = qc + dc;
        if (nr >= 0 && nr < dsSize && nc >= 0 && nc < dsSize && colorMap[nr][nc] === 0) {
          colorMap[nr][nc] = col;
          q.push(nr, nc);
        }
      }
    }
  }

  // Helper: project field-space XY to downsampled color map
  function lookupColor(fx, fy) {
    const spriteCol = (fx - padXY) / 2;
    const spriteRow = size - 1 - (fy - padXY) / 2;
    const bc = Math.max(0, Math.min(dsSize - 1, Math.round(spriteCol / blockSize)));
    const br = Math.max(0, Math.min(dsSize - 1, Math.round(spriteRow / blockSize)));
    const idx = colorMap[br][bc];
    return idx !== 0 ? idx : 1;
  }

  // Build non-indexed geometry with per-face flat colors (no color interpolation)
  const triCount = mc.indices.length / 3;
  const flatPos = new Float32Array(triCount * 9);
  const flatNor = new Float32Array(triCount * 9);
  const flatCol = new Float32Array(triCount * 9);
  const colorCounts = new Map();
  const tmpColor = new THREE.Color();

  const centerX = dimX / 2;
  const centerY = dimY / 2;
  const centerZ = dimZ / 2;
  const scl = 0.5; // 2 field cells = 1 sprite pixel

  for (let t = 0; t < triCount; t++) {
    const i0 = mc.indices[t * 3], i1 = mc.indices[t * 3 + 1], i2 = mc.indices[t * 3 + 2];

    // Face centroid in field-space for color lookup
    const cx = (mc.positions[i0 * 3] + mc.positions[i1 * 3] + mc.positions[i2 * 3]) / 3;
    const cy = (mc.positions[i0 * 3 + 1] + mc.positions[i1 * 3 + 1] + mc.positions[i2 * 3 + 1]) / 3;
    const colorIdx = lookupColor(cx, cy);

    colorCounts.set(colorIdx, (colorCounts.get(colorIdx) || 0) + 1);
    const hex = palette[colorIdx] || '#ff00ff';
    tmpColor.set(hex);
    boostColor(tmpColor);
    const cr = tmpColor.r, cg = tmpColor.g, cb = tmpColor.b;

    // Write 3 vertices per face
    for (let v = 0; v < 3; v++) {
      const si = mc.indices[t * 3 + v];
      const oi = t * 9 + v * 3;
      // Position: remap from field-space to sprite-space
      flatPos[oi] = (mc.positions[si * 3] - centerX) * scl;
      flatPos[oi + 1] = (mc.positions[si * 3 + 1] - centerY) * scl;
      flatPos[oi + 2] = (mc.positions[si * 3 + 2] - centerZ) * scl;
      // Normal: keep MC normals (smooth)
      flatNor[oi] = mc.normals[si * 3];
      flatNor[oi + 1] = mc.normals[si * 3 + 1];
      flatNor[oi + 2] = mc.normals[si * 3 + 2];
      // Color: flat per face
      flatCol[oi] = cr;
      flatCol[oi + 1] = cg;
      flatCol[oi + 2] = cb;
    }
  }

  // Find dominant color
  let dominantIdx = 1, maxCount = 0;
  for (const [idx, count] of colorCounts) {
    if (count > maxCount) { maxCount = count; dominantIdx = idx; }
  }
  const dominantColor = new THREE.Color(palette[dominantIdx] || '#ffffff');

  // Build Three.js geometry (non-indexed for flat per-face colors)
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(flatPos, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(flatNor, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(flatCol, 3));

  // Material
  let material;
  if (GLOW_CATEGORIES.has(category)) {
    material = new THREE.MeshStandardMaterial({ vertexColors: true });
    material.onBeforeCompile = (shader) => {
      // Use vertex color as emissive source
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
         totalEmissiveRadiance += vColor * 0.4;`
      );
    };
    material.emissiveIntensity = 0.6;
    material.emissive = new THREE.Color(0xffffff);
  } else {
    material = new THREE.MeshLambertMaterial({ vertexColors: true });
  }

  const mesh = new THREE.Mesh(geometry, material);
  const group = new THREE.Group();
  group.add(mesh);

  return { group, dominantColor };
}

/**
 * Extrude a sprite into a smooth THREE.Group mesh.
 */
export function extrudeSprite(pixels, palette, category = 'Abyssal') {
  const size = pixels.length;
  return buildSmoothMesh(pixels, palette, category, size);
}

/**
 * Hot-swap a creature's mesh in place.
 */
export function rebuildCreatureMesh(group, newPixels, palette, category) {
  const savedScale = group.scale.clone();
  const savedRotation = group.rotation.clone();

  // Remove old children
  while (group.children.length) {
    const child = group.children[0];
    group.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (child.material.dispose) child.material.dispose();
    }
  }

  // Re-extrude
  const { group: newGroup, dominantColor } = extrudeSprite(newPixels, palette, category);

  while (newGroup.children.length) {
    group.add(newGroup.children[0]);
  }

  group.scale.copy(savedScale);
  group.rotation.copy(savedRotation);

  return { dominantColor };
}

/**
 * Extrude a 2x2 composite (4 tiles) — each tile extruded separately for clean colors.
 */
export function extrudeComposite(tiles, palette, category = 'Abyssal') {
  const tileSize = tiles[0].pixels.length;
  const group = new THREE.Group();
  let dominantColor = new THREE.Color(0xffffff);
  let maxCount = 0;

  for (const tile of tiles) {
    const { group: tileGroup, dominantColor: tileDom } = extrudeSprite(
      tile.pixels, palette, category
    );

    // Position tile within the composite (2x2 grid)
    const pos = tile.position;
    const colOff = (pos % 2 === 1 ? 1 : -1) * (tileSize / 2);
    const rowOff = (pos >= 2 ? -1 : 1) * (tileSize / 2);
    tileGroup.position.set(colOff, rowOff, 0);

    // Move tile's children into composite group
    while (tileGroup.children.length) {
      const child = tileGroup.children[0];
      child.position.add(tileGroup.position);
      group.add(child);
    }

    // Track dominant color across all tiles
    const pixCount = tile.pixels.flat().filter(p => p !== 0).length;
    if (pixCount > maxCount) {
      maxCount = pixCount;
      dominantColor = tileDom;
    }
  }

  return { group, dominantColor };
}
