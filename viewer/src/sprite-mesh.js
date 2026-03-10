import * as THREE from 'three';
import { computeEdgeDistance, CATEGORY_DEPTH_MULT } from './voxel-extruder.js';

/**
 * Inflated Sprite Mesh Generator
 *
 * Creates a smooth 3D "balloon" mesh from a sprite's pixel data.
 * Front/back faces use the sprite as a texture with NearestFilter for
 * crisp pixel edges. Depth comes from edge-distance (same algorithm as
 * voxel extruder) but produces a smooth closed shell instead of cubes.
 *
 * Visual: Prodeus-style pixel art on 3D geometry.
 * Performance: ~4.5K tris vs ~37K for voxel cubes.
 */

const _hsl = {};
const GLOW_CATEGORIES = new Set(['Predator']);

/** Boost color saturation +40%, lightness +15% for tropical reef vibrancy */
function boostColorRGB(r, g, b) {
  const color = new THREE.Color(r / 255, g / 255, b / 255);
  color.getHSL(_hsl);
  _hsl.s = Math.min(1, _hsl.s + 0.4);
  _hsl.l = Math.min(1, _hsl.l + 0.15);
  color.setHSL(_hsl.h, _hsl.s, _hsl.l);
  return [
    Math.round(color.r * 255),
    Math.round(color.g * 255),
    Math.round(color.b * 255),
  ];
}

/**
 * Build a DataTexture from sprite pixels and palette.
 * Applies HSL color boost. Transparent pixels get alpha 0.
 */
function buildSpriteTexture(pixels, palette, size) {
  const data = new Uint8Array(size * size * 4);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const idx = pixels[r][c];
      const offset = (r * size + c) * 4;
      if (idx === 0) {
        data[offset] = 0;
        data[offset + 1] = 0;
        data[offset + 2] = 0;
        data[offset + 3] = 0;
      } else {
        const hex = palette[idx] || '#ff00ff';
        const color = new THREE.Color(hex);
        const [br, bg, bb] = boostColorRGB(
          Math.round(color.r * 255),
          Math.round(color.g * 255),
          Math.round(color.b * 255)
        );
        data[offset] = br;
        data[offset + 1] = bg;
        data[offset + 2] = bb;
        data[offset + 3] = 255;
      }
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Find the dominant color index in the sprite.
 */
function findDominantColor(pixels, palette, size) {
  const counts = new Map();
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const idx = pixels[r][c];
      if (idx === 0) continue;
      counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }
  let best = 1, bestCount = 0;
  for (const [idx, count] of counts) {
    if (count > bestCount) { bestCount = count; best = idx; }
  }
  return new THREE.Color(palette[best] || '#ffffff');
}

/**
 * Compute smooth depth at a sub-pixel position using bilinear interpolation
 * of the edge distance map. Applies a smooth falloff at edges.
 */
function sampleDepth(edgeDist, size, row, col, maxEdgeDist, maxDepth, mult) {
  const r = Math.max(0, Math.min(size - 1, row));
  const c = Math.max(0, Math.min(size - 1, col));
  const ri = Math.floor(r);
  const ci = Math.floor(c);

  // Bilinear interpolation of edge distance
  const r0c0 = edgeDist[ri]?.[ci] || 0;
  const r0c1 = edgeDist[ri]?.[ci + 1] || 0;
  const r1c0 = edgeDist[ri + 1]?.[ci] || 0;
  const r1c1 = edgeDist[ri + 1]?.[ci + 1] || 0;
  const fr = r - ri;
  const fc = c - ci;
  const d = r0c0 * (1 - fr) * (1 - fc) + r0c1 * (1 - fr) * fc +
            r1c0 * fr * (1 - fc) + r1c1 * fr * fc;

  if (d <= 0) return 0;

  const depthScale = maxEdgeDist > 1 ? (maxDepth - 1) / (maxEdgeDist - 1) : 1;
  const scaled = 1 + (d - 1) * depthScale;
  const depth = Math.min(scaled, maxDepth) * mult;

  // Smooth profile: use sqrt for rounder cross-section instead of linear
  const normalizedDist = Math.min(d / maxEdgeDist, 1);
  const profile = Math.sqrt(normalizedDist);
  return depth * profile;
}

/**
 * Laplacian smoothing pass for boundary vertices.
 * Averages XY positions of vertices near the silhouette edge (low edgeDist)
 * with their 8-connected neighbors, creating rounded contours from staircase edges.
 * Z is NOT touched — depth stays as computed from edge-distance.
 * UVs are NOT touched — pixel art texture stays crisp.
 */
function _smoothVertMap(vertMap, pixels, size, positions, snapX, snapY, edgeDistAttr, threshold) {
  // 8-connected neighbor offsets
  const offsets = [
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],           [0, 1],
    [1, -1],  [1, 0],  [1, 1],
  ];

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const vi = vertMap.get(`${r},${c}`);
      if (vi === undefined) continue;

      const normDist = edgeDistAttr[vi];
      if (normDist >= threshold) continue; // interior — skip

      // Gather neighbor positions (from snapshot to avoid order-dependency)
      let sumX = 0, sumY = 0, count = 0;
      for (const [dr, dc] of offsets) {
        const nr = r + dr;
        const nc = c + dc;
        const ni = vertMap.get(`${nr},${nc}`);
        if (ni !== undefined) {
          sumX += snapX[ni];
          sumY += snapY[ni];
          count++;
        }
      }

      if (count === 0) continue;

      // Blend factor: vertices at the very edge (normDist ≈ 0) smooth most,
      // vertices near the threshold barely smooth at all
      const blend = 0.7 * (1.0 - normDist / threshold);

      const avgX = sumX / count;
      const avgY = sumY / count;
      positions[vi * 3]     = snapX[vi] + (avgX - snapX[vi]) * blend;
      positions[vi * 3 + 1] = snapY[vi] + (avgY - snapY[vi]) * blend;
    }
  }
}

/**
 * Create an inflated sprite mesh — a closed shell with the sprite texture.
 *
 * @param {number[][]} pixels - 2D array of palette indices (size x size)
 * @param {string[]} palette - hex color palette
 * @param {string} category - Coral/Fish/Invertebrate/Predator
 * @returns {{ group: THREE.Group, dominantColor: THREE.Color, edgeDist: Float32Array[], spriteSize: number }}
 */
export function createSpriteMesh(pixels, palette, category = 'Fish') {
  const size = pixels.length;
  const edgeDist = computeEdgeDistance(pixels, size);
  const mult = CATEGORY_DEPTH_MULT[category] ?? 0.8;

  // Bounding box of opaque pixels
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

  // Build texture
  const texture = buildSpriteTexture(pixels, palette, size);

  // Collect opaque pixels and build vertex/index arrays
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const edgeDistAttr = []; // per-vertex edge distance for growth animation

  // Map from (row, col) -> vertex indices for front and back
  const frontVertMap = new Map(); // key: "r,c" -> vertex index
  const backVertMap = new Map();

  // --- Front face vertices ---
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (pixels[r][c] === 0) continue;

      const depth = sampleDepth(edgeDist, size, r, c, maxEdgeDist, maxDepth, mult);
      const x = c - size / 2 + 0.5;
      const y = (size - 1 - r) - size / 2 + 0.5;
      const z = depth / 2;

      const vi = positions.length / 3;
      frontVertMap.set(`${r},${c}`, vi);

      positions.push(x, y, z);
      normals.push(0, 0, 1); // placeholder, will smooth later
      // UV: map to pixel center for crisp sampling
      uvs.push((c + 0.5) / size, 1.0 - (r + 0.5) / size);
      edgeDistAttr.push(edgeDist[r][c] / maxEdgeDist);
    }
  }

  // --- Back face vertices (mirror of front at -z) ---
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (pixels[r][c] === 0) continue;

      const depth = sampleDepth(edgeDist, size, r, c, maxEdgeDist, maxDepth, mult);
      const x = c - size / 2 + 0.5;
      const y = (size - 1 - r) - size / 2 + 0.5;
      const z = -depth / 2;

      const vi = positions.length / 3;
      backVertMap.set(`${r},${c}`, vi);

      positions.push(x, y, z);
      normals.push(0, 0, -1); // placeholder
      uvs.push((c + 0.5) / size, 1.0 - (r + 0.5) / size);
      edgeDistAttr.push(edgeDist[r][c] / maxEdgeDist);
    }
  }

  // --- Front face triangles (quads split into 2 tris) ---
  for (let r = 0; r < size - 1; r++) {
    for (let c = 0; c < size - 1; c++) {
      const tl = frontVertMap.get(`${r},${c}`);
      const tr = frontVertMap.get(`${r},${c + 1}`);
      const bl = frontVertMap.get(`${r + 1},${c}`);
      const br = frontVertMap.get(`${r + 1},${c + 1}`);
      if (tl === undefined || tr === undefined || bl === undefined || br === undefined) continue;

      // Two triangles for the quad (CCW winding for front face)
      indices.push(tl, bl, tr);
      indices.push(tr, bl, br);
    }
  }

  // --- Back face triangles (reversed winding) ---
  for (let r = 0; r < size - 1; r++) {
    for (let c = 0; c < size - 1; c++) {
      const tl = backVertMap.get(`${r},${c}`);
      const tr = backVertMap.get(`${r},${c + 1}`);
      const bl = backVertMap.get(`${r + 1},${c}`);
      const br = backVertMap.get(`${r + 1},${c + 1}`);
      if (tl === undefined || tr === undefined || bl === undefined || br === undefined) continue;

      // Reversed winding for back face
      indices.push(tl, tr, bl);
      indices.push(tr, br, bl);
    }
  }

  // Edge faces omitted — DoubleSide material handles visibility from all angles.
  // At creature scale (0.12-0.50), the thin gap between front/back faces is invisible.

  // --- Laplacian smoothing: round staircase silhouette into smooth curves ---
  // Only smooths XY of boundary vertices (low edgeDist). Interior stays on pixel grid.
  const SMOOTH_PASSES = 14;
  const SMOOTH_THRESHOLD = 0.55; // normalized edgeDist below which vertices get smoothed

  for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
    // Snapshot current positions
    const snapX = new Float32Array(positions.length / 3);
    const snapY = new Float32Array(positions.length / 3);
    for (let i = 0; i < snapX.length; i++) {
      snapX[i] = positions[i * 3];
      snapY[i] = positions[i * 3 + 1];
    }

    // Smooth front face boundary vertices
    _smoothVertMap(frontVertMap, pixels, size, positions, snapX, snapY, edgeDistAttr, SMOOTH_THRESHOLD);
    // Smooth back face boundary vertices (same XY, different Z)
    _smoothVertMap(backVertMap, pixels, size, positions, snapX, snapY, edgeDistAttr, SMOOTH_THRESHOLD);
  }

  // --- Build BufferGeometry ---
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute('aEdgeDist', new THREE.Float32BufferAttribute(edgeDistAttr, 1));
  geometry.setIndex(indices);

  // Compute smooth normals
  geometry.computeVertexNormals();

  // --- Material ---
  const isGlow = GLOW_CATEGORIES.has(category);
  const material = new THREE.MeshStandardMaterial({
    map: texture,
    side: THREE.DoubleSide,
    alphaTest: 0.5,
    transparent: false,
    ...(isGlow ? {
      emissive: new THREE.Color(0x224466),
      emissiveIntensity: 0.15,
    } : {}),
  });

  const mesh = new THREE.Mesh(geometry, material);
  const dominantColor = findDominantColor(pixels, palette, size);

  const group = new THREE.Group();
  group.add(mesh);

  return {
    group,
    dominantColor,
    edgeDist,
    spriteSize: size,
    geometry,
    material,
    mesh,
  };
}

/**
 * Create sprite mesh with growth data for coral progressive reveal.
 * Returns the same data as createSpriteMesh plus growth uniforms.
 */
export function createSpriteMeshWithGrowth(pixels, palette, category = 'Coral') {
  const result = createSpriteMesh(pixels, palette, category);
  const { geometry, mesh } = result;

  // Add growth progress uniform via onBeforeCompile
  const growthUniforms = { uGrowthProgress: { value: 0.3 } };

  mesh.material = mesh.material.clone();
  mesh.material.onBeforeCompile = (shader) => {
    shader.uniforms.uGrowthProgress = growthUniforms.uGrowthProgress;

    // Add varying for edge distance
    shader.vertexShader = shader.vertexShader.replace(
      'void main() {',
      `attribute float aEdgeDist;
varying float vEdgeDist;
void main() {
  vEdgeDist = aEdgeDist;`
    );

    // Discard fragments beyond growth frontier
    shader.fragmentShader = shader.fragmentShader.replace(
      'void main() {',
      `uniform float uGrowthProgress;
varying float vEdgeDist;
void main() {
  if (vEdgeDist > uGrowthProgress) discard;`
    );
  };
  mesh.material.needsUpdate = true;

  // Compute total "voxels" equivalent and growth stages for compatibility
  let opaqueCount = 0;
  const size = pixels.length;
  for (let r = 0; r < size; r++)
    for (let c = 0; c < size; c++)
      if (pixels[r][c] !== 0) opaqueCount++;

  const coreCount = Math.floor(opaqueCount * 0.3);
  const growthStages = [];
  for (let s = 0; s < 10; s++) {
    growthStages.push(Math.floor(opaqueCount * (s + 1) / 10));
  }

  return {
    ...result,
    growthUniforms,
    growthData: {
      totalVoxels: opaqueCount,
      coreCount,
      growthStages,
    },
  };
}

/**
 * Create sprite mesh with animation uniforms for vertex shader animation.
 * Returns mesh data plus animation uniform references.
 */
export function createSpriteMeshAnimated(pixels, palette, category = 'Fish', subtype = 0) {
  const result = createSpriteMesh(pixels, palette, category);
  const { mesh, geometry, spriteSize } = result;

  // Store row/col per vertex as attributes for animation shaders
  // Already have UV which maps to sprite position — animation shader can derive
  // row/col from UV: col = uv.x * size, row = (1 - uv.y) * size

  const animUniforms = {
    uTime: { value: 0 },
    uPhase: { value: Math.random() * Math.PI * 2 },
    uSpeed: { value: 0.5 },
  };

  // Select animation shader chunk based on category/subtype
  const animChunk = getAnimationChunk(category, subtype, spriteSize);

  mesh.material = mesh.material.clone();
  mesh.material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = animUniforms.uTime;
    shader.uniforms.uPhase = animUniforms.uPhase;
    shader.uniforms.uSpeed = animUniforms.uSpeed;

    // Inject animation displacement into vertex shader
    shader.vertexShader = shader.vertexShader.replace(
      'void main() {',
      `uniform float uTime;
uniform float uPhase;
uniform float uSpeed;
${animChunk.declarations || ''}
void main() {`
    );

    // Insert displacement before the final position transform
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
${animChunk.displacement}`
    );
  };
  mesh.material.needsUpdate = true;

  return {
    ...result,
    animUniforms,
  };
}

/**
 * Get GLSL animation chunk for a given category and subtype.
 */
function getAnimationChunk(category, subtype, spriteSize) {
  const halfSize = spriteSize / 2.0;

  switch (category) {
    case 'Fish':
      if (subtype === 5) return bobChunk(halfSize);    // Seahorse
      return swimChunk(halfSize);                       // All other fish

    case 'Invertebrate':
      switch (subtype) {
        case 0: return crawlChunk(halfSize);            // Sea Star
        case 1: return creepChunk(halfSize);             // Sea Urchin
        case 2: return undulateChunk(halfSize);          // Nudibranch
        case 3: return scuttleChunk(halfSize);           // Crab
        case 4: return pulseChunk(halfSize);             // Jellyfish
        case 5: return waveChunk(halfSize);              // Octopus
        default: return undulateChunk(halfSize);
      }

    case 'Predator':
      if (subtype === 3) return glideChunk(halfSize);   // Manta Ray
      if (subtype === 4) return paddleChunk(halfSize);  // Sea Turtle
      return swimChunk(halfSize);                        // Shark, Moray, etc.

    default:
      return { declarations: '', displacement: '' };
  }
}

// ═══════════════════════════════════════════════════════════
//  GLSL Animation Chunks
//  Each returns { declarations, displacement } GLSL strings.
//  Displacement modifies `transformed` (from #include <begin_vertex>).
//  UV.x = column (0=left, 1=right), UV.y = row (0=bottom, 1=top)
// ═══════════════════════════════════════════════════════════

function swimChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relCol = uv.x;  // 0 = left(head), 1 = right(tail)
  float tailFactor = relCol * relCol;
  float freq = 3.0 + uSpeed * 2.0;
  float amplitude = tailFactor * 0.8 * (0.3 + uSpeed * 0.7);
  float wave = sin(t * freq + relCol * 4.0) * amplitude;
  transformed.z += wave * uSpeed;
}`
  };
}

function bobChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float freq = 1.5;
  float relRow = 1.0 - uv.y;  // 0=top, 1=bottom
  float dy = sin(t * freq) * 0.5;
  float tilt = sin(t * freq * 0.7) * 0.2 * (1.0 - relRow);
  transformed.x += tilt;
  transformed.y += dy * (0.5 + (1.0 - relRow) * 0.5);
}`
  };
}

function crawlChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float dx = uv.x - 0.5;
  float dy = (1.0 - uv.y) - 0.5;
  float angle = atan(dy, dx);
  float dist = length(vec2(dx, dy)) * 2.0;
  float armPhase = floor((angle + 3.14159) / (6.28318 / 5.0)) * (6.28318 / 5.0);
  float wave = sin(t * 1.2 + armPhase * 3.0) * dist * 0.3;
  transformed.y += wave;
}`
  };
}

function creepChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float dx = uv.x - 0.5;
  float dy = (1.0 - uv.y) - 0.5;
  float dist = length(vec2(dx, dy)) * 2.0;
  if (dist > 0.6) {
    float wiggle = sin(t * 4.0 + dx * ${halfSize.toFixed(1)} * 0.5 + dy * ${halfSize.toFixed(1)} * 0.5) * 0.15 * dist;
    transformed.x += wiggle * dx * 0.5;
    transformed.y += wiggle;
  }
}`
  };
}

function undulateChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relCol = uv.x;
  float wave = sin(t * 2.5 - relCol * 4.0) * 0.3 * (0.3 + uSpeed);
  transformed.x += wave;
}`
  };
}

function scuttleChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relRow = 1.0 - uv.y;
  float shift = sin(t * 3.0) * 0.3 * (0.3 + uSpeed);
  transformed.x += shift;
  if (relRow > 0.6) {
    float col = uv.x * ${(halfSize * 2).toFixed(1)};
    float legPhase = mod(col, 2.0) < 1.0 ? 0.0 : 3.14159;
    float legOffset = sin(t * 5.0 + legPhase) * 0.2;
    transformed.y += legOffset;
  }
}`
  };
}

function pulseChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relRow = 1.0 - uv.y;  // 0=top, 1=bottom
  float freq = 1.5;
  if (relRow < 0.5) {
    // Bell: squeeze/expand
    float relCol = (uv.x - 0.5) * 2.0;
    float squeeze = sin(t * freq) * 0.15;
    transformed.x += relCol * squeeze;
    transformed.y += sin(t * freq) * 0.1;
  } else {
    // Tentacles: wave
    float col = uv.x * ${(halfSize * 2).toFixed(1)};
    float tentaclePhase = col * 0.8;
    float wave = sin(t * 2.0 + tentaclePhase) * 0.4 * (relRow - 0.5) * 2.0;
    transformed.y += wave;
  }
}`
  };
}

function waveChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relRow = 1.0 - uv.y;
  if (relRow < 0.4) {
    transformed.x += sin(t * 0.8) * 0.05;
  } else {
    float col = uv.x * ${(halfSize * 2).toFixed(1)};
    float tentaclePhase = col * 0.6;
    float amplitude = (relRow - 0.4) * 1.5;
    float wave = sin(t * 2.5 + tentaclePhase) * 0.4 * amplitude;
    transformed.x += sin(t * 1.5 + tentaclePhase * 1.3) * 0.15 * amplitude;
    transformed.y += wave;
  }
}`
  };
}

function glideChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relCol = abs(uv.x - 0.5) * 2.0;  // 0=center, 1=wing tip
  float freq = 1.2 + uSpeed * 0.5;
  float amplitude = relCol * relCol * 0.6;
  float dy = sin(t * freq) * amplitude;
  transformed.y += dy;
}`
  };
}

function paddleChunk(halfSize) {
  return {
    declarations: '',
    displacement: `
{
  float t = uTime + uPhase;
  float relCol = abs(uv.x - 0.5) * 2.0;
  float relRow = 1.0 - uv.y;
  if (relCol > 0.5) {
    float isFront = relRow < 0.5 ? 0.0 : 3.14159;
    float stroke = sin(t * 2.0 + isFront) * 0.4 * relCol * (0.3 + uSpeed);
    float side = uv.x > 0.5 ? 1.0 : -1.0;
    transformed.x += stroke * side * 0.3;
    transformed.y += stroke;
  }
}`
  };
}

/**
 * Hot-swap a creature's mesh in place (for evolution/trait mutations).
 * Same interface as rebuildCreatureMesh in voxel-extruder.js.
 */
export function rebuildSpriteMesh(group, newPixels, palette, category, subtype = 0, animated = false) {
  const savedScale = group.scale.clone();
  const savedRotation = group.rotation.clone();

  // Dispose old children
  while (group.children.length) {
    const child = group.children[0];
    group.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (child.material.map) child.material.map.dispose();
      child.material.dispose();
    }
  }

  // Re-create with new pixel data
  let result;
  if (category === 'Coral') {
    result = createSpriteMeshWithGrowth(newPixels, palette, category);
  } else if (animated) {
    result = createSpriteMeshAnimated(newPixels, palette, category, subtype);
  } else {
    result = createSpriteMesh(newPixels, palette, category);
  }

  // Move mesh into existing group
  while (result.group.children.length) {
    group.add(result.group.children[0]);
  }

  group.scale.copy(savedScale);
  group.rotation.copy(savedRotation);

  return {
    dominantColor: result.dominantColor,
    animUniforms: result.animUniforms || null,
    growthUniforms: result.growthUniforms || null,
  };
}

/**
 * Apply trait-driven visual modifications (same interface as voxel-extruder).
 */
export function applyTraitVisualsToSpriteMesh(group, traits) {
  if (!traits) return;

  const sizeScale = 0.7 + traits.size * 0.8;
  group.scale.multiplyScalar(sizeScale);

  if (traits.speed > 0.6) {
    const stretchX = 1.0 + (traits.speed - 0.6) * 0.5;
    group.scale.x *= stretchX;
  }

  if (traits.camouflage > 0.5) {
    const blendFactor = (traits.camouflage - 0.5) * 0.4;
    const substrateColor = new THREE.Color('#C2B280');
    group.traverse((child) => {
      if (child.isMesh && child.material) {
        child.material = child.material.clone();
        if (child.material.color) {
          child.material.color.lerp(substrateColor, blendFactor);
        }
      }
    });
  }
}
