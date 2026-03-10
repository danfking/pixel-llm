/**
 * Voxel extruder — routes to smooth MC meshes by default, legacy boxes via ?voxels=true.
 *
 * The ?voxels=true fallback uses lazy dynamic import on first call to avoid top-level await.
 */

import {
  extrudeSprite as smoothExtrude,
  rebuildCreatureMesh as smoothRebuild,
  extrudeComposite as smoothComposite,
} from './smooth-extruder.js';

const params = new URLSearchParams(window.location.search);
const USE_LEGACY = params.get('voxels') === 'true';

let _legacy = null;
async function getLegacy() {
  if (!_legacy) _legacy = await import('./voxel-extruder-legacy.js');
  return _legacy;
}

export function extrudeSprite(pixels, palette, category) {
  if (USE_LEGACY) {
    // Synchronous fallback — legacy module is sync-compatible
    // We eagerly load it on first use
    if (_legacy) return _legacy.extrudeSprite(pixels, palette, category);
    // Should not reach here in practice since we preload below
    return smoothExtrude(pixels, palette, category);
  }
  return smoothExtrude(pixels, palette, category);
}

export function rebuildCreatureMesh(group, newPixels, palette, category) {
  if (USE_LEGACY && _legacy) return _legacy.rebuildCreatureMesh(group, newPixels, palette, category);
  return smoothRebuild(group, newPixels, palette, category);
}

export function extrudeComposite(tiles, palette, category) {
  if (USE_LEGACY && _legacy) return _legacy.extrudeComposite(tiles, palette, category);
  return smoothComposite(tiles, palette, category);
}

// Preload legacy module if needed (non-blocking)
if (USE_LEGACY) {
  getLegacy();
}
