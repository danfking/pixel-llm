import * as THREE from 'three';

/**
 * Convert a sprite (palette-indexed pixels) into a 3D voxel group.
 * Supports any size (16x16, 32x32, etc.).
 * Depth is based on distance from edge — edge pixels are 1 deep, interior 2-3, center 3-4.
 */

const _box = new THREE.BoxGeometry(1, 1, 1);
const _dummy = new THREE.Object3D();
const _hsl = {};

/** Category-specific depth multipliers — shapes how "round" each creature type appears in Z */
const CATEGORY_DEPTH_MULT = {
  ReefFish: 0.5,    // Damselfish, anthias — streamlined, thin Z
  Grazer: 0.7,      // Parrotfish, sea cucumber — flattish
  Coral: 1.0,       // Giant clam, anemone — grows equally in all dimensions
  Jellyfish: 0.9,   // Box jelly, moon jelly — round bell but not fully 3D
  Cryptic: 0.8,     // Octopus, wobbegong — bulbous but not spherical
  Pelagic: 1.0,     // Sea turtle, manta ray — round graceful forms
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
 * Create material for a voxel color — boosted, with emissive for glowy categories.
 */
function makeMaterial(color, category) {
  boostColor(color);
  if (GLOW_CATEGORIES.has(category)) {
    return new THREE.MeshStandardMaterial({
      color,
      emissive: color.clone().multiplyScalar(0.4),
      emissiveIntensity: 0.6,
    });
  }
  return new THREE.MeshLambertMaterial({ color });
}

/**
 * Compute edge-distance for each pixel using flood fill from transparent edges.
 */
function computeEdgeDistance(pixels, size) {
  const dist = Array.from({ length: size }, () => new Float32Array(size));
  const queue = [];

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      dist[r][c] = pixels[r][c] === 0 ? 0 : 999;
    }
  }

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
 * Extrude a sprite into a THREE.Group of InstancedMeshes.
 */
export function extrudeSprite(pixels, palette, category = 'Abyssal') {
  const size = pixels.length;
  const edgeDist = computeEdgeDistance(pixels, size);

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
  const mult = CATEGORY_DEPTH_MULT[category] ?? 0.8;

  let maxEdgeDist = 1;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++)
      if (pixels[r][c] !== 0 && edgeDist[r][c] > maxEdgeDist)
        maxEdgeDist = edgeDist[r][c];
  const depthScale = maxEdgeDist > 1 ? (maxDepth - 1) / (maxEdgeDist - 1) : 1;

  const colorVoxels = new Map();
  const colorCounts = new Map();

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const colorIdx = pixels[r][c];
      if (colorIdx === 0) continue;

      const d = edgeDist[r][c];
      const scaled = 1 + (d - 1) * depthScale;
      const depth = Math.max(Math.round(Math.min(scaled, maxDepth) * mult), 1);

      const x = c - size / 2 + 0.5;
      const y = (size - 1 - r) - size / 2 + 0.5;

      if (!colorVoxels.has(colorIdx)) colorVoxels.set(colorIdx, []);

      const halfDepth = depth / 2;
      for (let z = -Math.floor(halfDepth); z <= Math.floor(halfDepth - 0.01); z++) {
        colorVoxels.get(colorIdx).push({ x, y, z: z + 0.5 });
      }

      colorCounts.set(colorIdx, (colorCounts.get(colorIdx) || 0) + 1);
    }
  }

  let dominantIdx = 1;
  let maxCount = 0;
  for (const [idx, count] of colorCounts) {
    if (count > maxCount) { maxCount = count; dominantIdx = idx; }
  }
  const dominantColor = new THREE.Color(palette[dominantIdx] || '#ffffff');

  const group = new THREE.Group();

  for (const [colorIdx, voxels] of colorVoxels) {
    const color = new THREE.Color(palette[colorIdx] || '#ff00ff');
    const material = makeMaterial(color, category);
    const mesh = new THREE.InstancedMesh(_box, material, voxels.length);

    for (let i = 0; i < voxels.length; i++) {
      const { x, y, z } = voxels[i];
      _dummy.position.set(x, y, z);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    group.add(mesh);
  }

  return { group, dominantColor };
}

/**
 * Hot-swap a creature's voxel mesh in place.
 * Removes old InstancedMesh children and re-extrudes with new pixel data.
 * The creature's THREE.Group stays in the scene (preserves position/rotation/scale).
 *
 * @param {THREE.Group} group - existing creature group in scene
 * @param {Array<Array<number>>} newPixels - 2D array of palette indices (e.g. 32x32)
 * @param {string[]} palette - hex color palette
 * @param {string} category - creature category name
 * @returns {{ dominantColor: THREE.Color }}
 */
export function rebuildCreatureMesh(group, newPixels, palette, category) {
  // Preserve transforms
  const savedScale = group.scale.clone();
  const savedRotation = group.rotation.clone();

  // Remove old children (InstancedMesh nodes)
  while (group.children.length) {
    const child = group.children[0];
    group.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }

  // Re-extrude with new pixel data
  const { group: newGroup, dominantColor } = extrudeSprite(newPixels, palette, category);

  // Move new meshes into existing group
  while (newGroup.children.length) {
    group.add(newGroup.children[0]);
  }

  // Restore transforms
  group.scale.copy(savedScale);
  group.rotation.copy(savedRotation);

  return { dominantColor };
}

/**
 * Extrude a 2x2 composite (4 tiles) into a single THREE.Group.
 */
export function extrudeComposite(tiles, palette, category = 'Abyssal') {
  const tileSize = tiles[0].pixels.length;
  const fullSize = tileSize * 2;

  const full = Array.from({ length: fullSize }, () => new Uint8Array(fullSize));
  for (const tile of tiles) {
    const pos = tile.position;
    const rowOff = pos >= 2 ? tileSize : 0;
    const colOff = pos % 2 === 1 ? tileSize : 0;
    for (let r = 0; r < tileSize; r++) {
      for (let c = 0; c < tileSize; c++) {
        full[rowOff + r][colOff + c] = tile.pixels[r][c];
      }
    }
  }

  const edgeDist = computeEdgeDistance(full, fullSize);

  let minR = fullSize, maxR = 0, minC = fullSize, maxC = 0;
  for (let r = 0; r < fullSize; r++)
    for (let c = 0; c < fullSize; c++)
      if (full[r][c] !== 0) {
        minR = Math.min(minR, r); maxR = Math.max(maxR, r);
        minC = Math.min(minC, c); maxC = Math.max(maxC, c);
      }
  const bbWidth = maxC - minC + 1;
  const bbHeight = maxR - minR + 1;
  const maxDepth = Math.max(Math.min(bbWidth, bbHeight), 2);
  const mult = CATEGORY_DEPTH_MULT[category] ?? 0.8;

  let maxEdgeDist = 1;
  for (let r = 0; r < fullSize; r++)
    for (let c = 0; c < fullSize; c++)
      if (full[r][c] !== 0 && edgeDist[r][c] > maxEdgeDist)
        maxEdgeDist = edgeDist[r][c];
  const depthScale = maxEdgeDist > 1 ? (maxDepth - 1) / (maxEdgeDist - 1) : 1;

  const colorVoxels = new Map();
  const colorCounts = new Map();

  for (let r = 0; r < fullSize; r++) {
    for (let c = 0; c < fullSize; c++) {
      const colorIdx = full[r][c];
      if (colorIdx === 0) continue;

      const d = edgeDist[r][c];
      const scaled = 1 + (d - 1) * depthScale;
      const depth = Math.max(Math.round(Math.min(scaled, maxDepth) * mult), 1);

      const x = c - fullSize / 2 + 0.5;
      const y = (fullSize - 1 - r) - fullSize / 2 + 0.5;

      if (!colorVoxels.has(colorIdx)) colorVoxels.set(colorIdx, []);

      const halfDepth = depth / 2;
      for (let z = -Math.floor(halfDepth); z <= Math.floor(halfDepth - 0.01); z++) {
        colorVoxels.get(colorIdx).push({ x, y, z: z + 0.5 });
      }

      colorCounts.set(colorIdx, (colorCounts.get(colorIdx) || 0) + 1);
    }
  }

  let dominantIdx = 1;
  let maxCount = 0;
  for (const [idx, count] of colorCounts) {
    if (count > maxCount) { maxCount = count; dominantIdx = idx; }
  }
  const dominantColor = new THREE.Color(palette[dominantIdx] || '#ffffff');

  const group = new THREE.Group();
  for (const [colorIdx, voxels] of colorVoxels) {
    const color = new THREE.Color(palette[colorIdx] || '#ff00ff');
    const material = makeMaterial(color, category);
    const mesh = new THREE.InstancedMesh(_box, material, voxels.length);

    for (let i = 0; i < voxels.length; i++) {
      const { x, y, z } = voxels[i];
      _dummy.position.set(x, y, z);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    group.add(mesh);
  }

  return { group, dominantColor };
}
