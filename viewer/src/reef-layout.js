import * as THREE from 'three';
import { mapCategory } from './creature-behaviors.js';

// Coral bombie colors — warm tropical reef tones
const BOMBIE_COLORS = [
  0xc4785a, // warm brown coral
  0xd4956a, // sandy coral
  0xa85d3a, // rust coral
  0xe8a87c, // peach coral
  0x8b6d5c, // dark reef rock
  0xc49070, // tan coral
];

const CORAL_ACCENT_COLORS = [
  0xff6b8a, // hot pink
  0xffa347, // orange
  0x9b59b6, // purple
  0x2ecc71, // green
  0xe74c3c, // red
  0xf1c40f, // yellow
  0x1abc9c, // teal
];

function createCoralBombie(scene, x, z, getHeightAt) {
  const group = new THREE.Group();
  const baseY = getHeightAt(x, z);

  const moundRadius = 2.5 + Math.random() * 2.5;
  const moundHeight = 1.5 + Math.random() * 1.5;
  const moundGeo = new THREE.SphereGeometry(moundRadius, 8, 6, 0, Math.PI * 2, 0, Math.PI / 2);
  const moundColor = BOMBIE_COLORS[Math.floor(Math.random() * BOMBIE_COLORS.length)];
  const moundMat = new THREE.MeshLambertMaterial({ color: moundColor });
  const mound = new THREE.Mesh(moundGeo, moundMat);
  mound.scale.y = moundHeight / moundRadius;
  mound.position.set(0, 0, 0);
  group.add(mound);

  const bumpCount = 2 + Math.floor(Math.random() * 3);
  for (let i = 0; i < bumpCount; i++) {
    const bumpR = 0.8 + Math.random() * 1.2;
    const bumpGeo = new THREE.SphereGeometry(bumpR, 6, 5, 0, Math.PI * 2, 0, Math.PI / 2);
    const bumpColor = BOMBIE_COLORS[Math.floor(Math.random() * BOMBIE_COLORS.length)];
    const bumpMat = new THREE.MeshLambertMaterial({ color: bumpColor });
    const bump = new THREE.Mesh(bumpGeo, bumpMat);
    const angle = Math.random() * Math.PI * 2;
    const dist = Math.random() * moundRadius * 0.6;
    bump.position.set(
      Math.cos(angle) * dist,
      moundHeight * 0.5 + Math.random() * moundHeight * 0.4,
      Math.sin(angle) * dist
    );
    bump.scale.y = 0.5 + Math.random() * 0.5;
    group.add(bump);
  }

  const growthCount = 4 + Math.floor(Math.random() * 5);
  for (let i = 0; i < growthCount; i++) {
    const accentColor = CORAL_ACCENT_COLORS[Math.floor(Math.random() * CORAL_ACCENT_COLORS.length)];
    const gMat = new THREE.MeshLambertMaterial({ color: accentColor });

    let gMesh;
    if (Math.random() < 0.5) {
      const gGeo = new THREE.SphereGeometry(0.3 + Math.random() * 0.4, 5, 4);
      gMesh = new THREE.Mesh(gGeo, gMat);
    } else {
      const gGeo = new THREE.CylinderGeometry(0.1, 0.2 + Math.random() * 0.15, 0.6 + Math.random() * 1.0, 5);
      gMesh = new THREE.Mesh(gGeo, gMat);
    }

    const angle = Math.random() * Math.PI * 2;
    const dist = Math.random() * moundRadius * 0.9;
    const surfaceY = moundHeight * (1 - (dist / moundRadius) * 0.7);
    gMesh.position.set(Math.cos(angle) * dist, surfaceY, Math.sin(angle) * dist);
    gMesh.rotation.x = (Math.random() - 0.5) * 0.3;
    gMesh.rotation.z = (Math.random() - 0.5) * 0.3;
    group.add(gMesh);
  }

  group.position.set(x, baseY, z);
  scene.add(group);
  return group;
}

/**
 * Reef layout generator — places coral bombies + ~70 creatures in natural arrangement.
 * Uses new GBR category names. Sprites with old names are auto-mapped.
 */
export function generateReefLayout(sprites, composites, palette, extrudeSprite, extrudeComposite, getHeightAt, scene, genomesByCategory) {
  const creatures = [];

  // 4 reef cluster centers spread across 120x120 area
  const clusters = [
    { x: -35, z: -30 },
    { x: 30, z: -35 },
    { x: -25, z: 35 },
    { x: 40, z: 25 },
  ];

  // --- Procedural coral bombies ---
  for (const cluster of clusters) {
    createCoralBombie(scene, cluster.x, cluster.z, getHeightAt);
    const satCount = 2 + Math.floor(Math.random() * 2);
    for (let i = 0; i < satCount; i++) {
      const ox = cluster.x + (Math.random() - 0.5) * 18;
      const oz = cluster.z + (Math.random() - 0.5) * 18;
      createCoralBombie(scene, ox, oz, getHeightAt);
    }
  }

  // Categorize source sprites — map old names to new GBR names
  const byCategory = {};
  for (const s of sprites) {
    const cat = mapCategory(s.categoryName || 'Pelagic');
    if (!byCategory[cat]) byCategory[cat] = [];
    byCategory[cat].push(s);
  }

  function gaussian() {
    return (Math.random() + Math.random() + Math.random()) / 3 * 2 - 1;
  }

  function pickSprite(cat) {
    const pool = byCategory[cat] || Object.values(byCategory).flat();
    return pool[Math.floor(Math.random() * pool.length)];
  }

  /** Pick a random pre-evolved genome for a category, or null */
  function pickGenome(cat) {
    if (!genomesByCategory || !genomesByCategory[cat]) return null;
    const pool = genomesByCategory[cat];
    return pool[Math.floor(Math.random() * pool.length)];
  }

  function addCreature(sprite, x, y, z, category, scale, isComposite = false) {
    let result;
    if (isComposite) {
      result = extrudeComposite(sprite.tiles, palette, category);
    } else {
      result = extrudeSprite(sprite.pixels, palette, category);
    }
    const { group, dominantColor } = result;
    group.position.set(x, y, z);
    group.rotation.y = Math.random() * Math.PI * 2;
    group.scale.setScalar(scale);
    scene.add(group);

    const zoneName = sprite.zoneName || 'Reef';
    const label = `${zoneName} ${category}${isComposite ? ' [Composite]' : ''}`;
    const homePos = new THREE.Vector3(x, y, z);
    const genome = pickGenome(category);

    // Store raw pixel data for sprite evolution breeding
    let spritePixels = null;
    if (!isComposite && sprite.pixels) {
      // Flatten 2D array to Uint8Array for breeding
      const spriteSize = sprite.pixels.length;
      const flat = new Uint8Array(spriteSize * spriteSize);
      for (let r = 0; r < spriteSize; r++)
        for (let c = 0; c < sprite.pixels[r].length; c++)
          flat[r * spriteSize + c] = sprite.pixels[r][c];
      spritePixels = flat;
    }

    creatures.push({
      group, label, category, homePos, dominantColor, genome,
      spritePixels,
      palette,
    });
  }

  // --- Coral (was Sessile): small voxel growths on/near bombies ---
  for (let i = 0; i < 12; i++) {
    const cluster = clusters[i % clusters.length];
    const x = cluster.x + gaussian() * 10;
    const z = cluster.z + gaussian() * 10;
    const y = getHeightAt(x, z) + 0.5;
    addCreature(pickSprite('Coral'), x, y, z, 'Coral', 0.2 + Math.random() * 0.15);
  }

  // --- ReefFish (was Pelagic): schools of 3-5 near coral clusters ---
  for (let s = 0; s < 4; s++) {
    const cluster = clusters[s];
    const schoolCenterX = cluster.x + (Math.random() - 0.5) * 25;
    const schoolCenterZ = cluster.z + (Math.random() - 0.5) * 25;
    const schoolY = getHeightAt(schoolCenterX, schoolCenterZ) + 5 + Math.random() * 15;
    const schoolSize = 3 + Math.floor(Math.random() * 3);
    for (let i = 0; i < schoolSize; i++) {
      const x = schoolCenterX + (Math.random() - 0.5) * 6;
      const z = schoolCenterZ + (Math.random() - 0.5) * 6;
      const y = schoolY + (Math.random() - 0.5) * 2;
      addCreature(pickSprite('ReefFish'), x, y, z, 'ReefFish', 0.2 + Math.random() * 0.15);
      creatures[creatures.length - 1].schoolId = s;
    }
  }

  // --- Grazer (was Benthic): on seabed, scattered ---
  for (let i = 0; i < 9; i++) {
    const x = (Math.random() - 0.5) * 90;
    const z = (Math.random() - 0.5) * 90;
    const y = getHeightAt(x, z) + 0.3;
    addCreature(pickSprite('Grazer'), x, y, z, 'Grazer', 0.25 + Math.random() * 0.1);
  }

  // --- Jellyfish (was Gelatinous): mid-upper water ---
  for (let i = 0; i < 9; i++) {
    const x = (Math.random() - 0.5) * 90;
    const z = (Math.random() - 0.5) * 90;
    const y = getHeightAt(x, z) + 10 + Math.random() * 15;
    addCreature(pickSprite('Jellyfish'), x, y, z, 'Jellyfish', 0.25 + Math.random() * 0.15);
  }

  // --- Cryptic (was Cephalopod): tucked into reef structures ---
  for (let i = 0; i < 6; i++) {
    const cluster = clusters[i % clusters.length];
    const x = cluster.x + (Math.random() - 0.5) * 20;
    const z = cluster.z + (Math.random() - 0.5) * 20;
    const y = getHeightAt(x, z) + 2 + Math.random() * 4;
    addCreature(pickSprite('Cryptic'), x, y, z, 'Cryptic', 0.3 + Math.random() * 0.1);
  }

  // --- Pelagic (was Abyssal): wide orbits at reef periphery, higher altitude ---
  for (let i = 0; i < 6; i++) {
    const angle = (i / 6) * Math.PI * 2 + Math.random() * 0.5;
    const r = 40 + Math.random() * 25;
    const x = Math.cos(angle) * r;
    const z = Math.sin(angle) * r;
    const y = getHeightAt(x, z) + 10 + Math.random() * 10;
    addCreature(pickSprite('Pelagic'), x, y, z, 'Pelagic', 0.3 + Math.random() * 0.15);
  }

  // --- Composites: larger creature variants ---
  for (let i = 0; i < composites.length; i++) {
    const comp = composites[i];
    const cat = mapCategory(comp.categoryName || 'Coral');
    const cluster = clusters[i % clusters.length];
    const x = cluster.x + (Math.random() - 0.5) * 12;
    const z = cluster.z + (Math.random() - 0.5) * 12;
    const y = cat === 'Coral' || cat === 'Grazer'
      ? getHeightAt(x, z) + 0.5
      : getHeightAt(x, z) + 5 + Math.random() * 10;
    addCreature(comp, x, y, z, cat, 0.4 + Math.random() * 0.1, true);
  }

  // --- Per-creature lights: only Jellyfish + Pelagic ---
  for (const c of creatures) {
    if (c.category === 'Jellyfish' || c.category === 'Pelagic') {
      const light = new THREE.PointLight(c.dominantColor, 2.0, 18);
      light.position.copy(c.group.position);
      light.position.y += 2;
      scene.add(light);
      c.light = light;
    }
  }

  return { creatures };
}
