import * as THREE from 'three';
import { createCausticsMaterial } from './shaders/caustics-material.js';

/**
 * Seabed terrain — sinusoidal height displacement on a plane.
 * Exports getHeightAt for creature placement and physics.
 */

function heightFormula(x, z) {
  return (
    Math.sin(x * 0.04) * Math.cos(z * 0.03) * 2.0 +
    Math.sin(x * 0.09 + 1.3) * Math.cos(z * 0.07 + 0.7) * 0.8
  );
}

export function createSeabed(scene) {
  const geo = new THREE.PlaneGeometry(80, 80, 80, 80);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    pos.setY(i, heightFormula(x, z));
  }
  geo.computeVertexNormals();

  const mat = createCausticsMaterial(0x8B7D6B);
  const mesh = new THREE.Mesh(geo, mat);
  scene.add(mesh);

  return {
    mesh,
    getHeightAt: heightFormula,
    update(_cameraY, elapsed) {
      if (mat.uniforms) {
        mat.uniforms.time.value = elapsed || 0;
      }
    },
  };
}
