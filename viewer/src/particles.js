import * as THREE from 'three';

/**
 * Ambient marine particles — small drifting specks for underwater atmosphere.
 * 200 particles confined to 40x40x30 volume.
 */

const PARTICLE_COUNT = 200;
const BOUNDS_X = 40;
const BOUNDS_Z = 40;
const BOUNDS_Y = 30;

export function createParticles(scene) {
  const geo = new THREE.BufferGeometry();
  const positions = new Float32Array(PARTICLE_COUNT * 3);
  const velocities = new Float32Array(PARTICLE_COUNT * 3);

  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const i3 = i * 3;
    positions[i3] = (Math.random() - 0.5) * BOUNDS_X;
    positions[i3 + 1] = Math.random() * BOUNDS_Y;
    positions[i3 + 2] = (Math.random() - 0.5) * BOUNDS_Z;

    velocities[i3] = (Math.random() - 0.5) * 0.3;
    velocities[i3 + 1] = 0.1 + Math.random() * 0.2;
    velocities[i3 + 2] = (Math.random() - 0.5) * 0.2;
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

  // Create circular particle texture
  const canvas = document.createElement('canvas');
  canvas.width = 16;
  canvas.height = 16;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(8, 8, 0, 8, 8, 8);
  gradient.addColorStop(0, 'rgba(200,240,255,0.8)');
  gradient.addColorStop(1, 'rgba(200,240,255,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 16, 16);

  const texture = new THREE.CanvasTexture(canvas);

  const mat = new THREE.PointsMaterial({
    size: 0.3,
    map: texture,
    transparent: true,
    opacity: 0.6,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    color: 0xccffff,
  });

  const points = new THREE.Points(geo, mat);
  scene.add(points);

  return {
    update(dt) {
      const pos = geo.attributes.position.array;
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        const i3 = i * 3;
        pos[i3] += velocities[i3] * dt;
        pos[i3 + 1] += velocities[i3 + 1] * dt;
        pos[i3 + 2] += velocities[i3 + 2] * dt;

        // Wrap around bounds
        if (pos[i3] > BOUNDS_X / 2) pos[i3] -= BOUNDS_X;
        if (pos[i3] < -BOUNDS_X / 2) pos[i3] += BOUNDS_X;
        if (pos[i3 + 1] > BOUNDS_Y) pos[i3 + 1] = 0;
        if (pos[i3 + 1] < 0) pos[i3 + 1] = BOUNDS_Y;
        if (pos[i3 + 2] > BOUNDS_Z / 2) pos[i3 + 2] -= BOUNDS_Z;
        if (pos[i3 + 2] < -BOUNDS_Z / 2) pos[i3 + 2] += BOUNDS_Z;
      }
      geo.attributes.position.needsUpdate = true;
    },
  };
}
