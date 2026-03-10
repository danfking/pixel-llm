/**
 * EcosystemSystem — Energy-based ecosystem replacing age-based lifecycle.
 *
 * Each creature has energy (0-100). Energy flows through the ecosystem:
 * - Coral: photosynthesis (constant, reduced by bleaching). Near-immortal.
 * - Fish: foraging near coral, schooling efficiency bonus.
 * - Invertebrate: detritivore (seabed proximity gain).
 * - Predator: hunt-only (gains from proximity to Fish/Invertebrate, prey loses energy).
 *
 * Self-regulation via carrying capacity: gain * max(0.1, 1 - N/K)
 * Reproduction when energy > 70 (costs 40 energy). All categories can reproduce.
 * Death when energy <= 0 (fade-out animation).
 * Population floor: if any non-Coral category drops below 2, spawn from seed bank.
 */

import * as THREE from 'three';
import { extrudeSprite } from '../voxel-extruder.js';
import { breedTraits, createRandomTraits, createCreatureRecord, computePatternFromSprite } from './traits.js';

// ─── Constants ───

const BASE_METABOLISM = { Coral: 0.5, Fish: 3.0, Invertebrate: 1.5, Predator: 5.0 };
const ENERGY_GAIN    = { Coral: 2.0, Fish: 4.0, Invertebrate: 2.5, Predator: 0 };
const CARRYING_CAP   = { Coral: 8,   Fish: 20,  Invertebrate: 6,   Predator: 4 };

const REPRODUCE_ENERGY = 70;
const REPRODUCE_COST = 40;
const INITIAL_ENERGY = 50;

const HUNT_GAIN = 15;       // energy/s predator gains when within range of prey
const HUNT_LOSS = 10;       // energy/s prey loses when hunted
const HUNT_RANGE = 3.0;

const CORAL_HABITAT_RANGE = 8;
const MATE_RANGE = 15;
const MIN_VIABLE_POP = 2;

const DEATH_FADE_DURATION = 1.0; // seconds

export class EcosystemSystem {
  /**
   * @param {import('../creature-behaviors.js').CreatureBehaviorSystem} behaviorSystem
   * @param {THREE.Scene} scene
   * @param {Function} getHeightAt
   * @param {Map} agentRecords - evolve-runner's agent→record map (null if non-evolve)
   * @param {Function|null} eventLogAdd - optional event log callback
   * @param {{ palette: string[], sprites: Array }} sampleSprites - seed bank for population floor
   */
  constructor(behaviorSystem, scene, getHeightAt, agentRecords, eventLogAdd, sampleSprites) {
    this._behaviorSystem = behaviorSystem;
    this._scene = scene;
    this._getHeightAt = getHeightAt;
    this._agentRecords = agentRecords;
    this._log = eventLogAdd || (() => {});
    this._deathQueue = [];
    this._sampleSprites = sampleSprites; // { palette, sprites } for seed bank
  }

  update(dt) {
    if (dt <= 0) return;

    const agents = this._behaviorSystem.getAgents();

    // Count living agents per category
    const popCounts = { Coral: 0, Fish: 0, Invertebrate: 0, Predator: 0 };
    for (const a of agents) {
      if (!a._dead && !a._dying) {
        popCounts[a.category] = (popCounts[a.category] || 0) + 1;
      }
    }

    // Collect coral positions for habitat range checks
    const coralPositions = [];
    for (const a of agents) {
      if (a.category === 'Coral' && !a._dead) {
        coralPositions.push(a.pos);
      }
    }

    for (const a of agents) {
      if (a._dead || a._dying) continue;

      // Initialize energy if not set
      if (a.energy === undefined || a.energy === null) {
        a.energy = INITIAL_ENERGY;
      }

      const cat = a.category;
      const K = CARRYING_CAP[cat] || 10;
      const N = popCounts[cat] || 1;
      const capacityFactor = Math.max(0.1, 1 - N / K);

      // ─── Energy Gain ───
      let gain = (ENERGY_GAIN[cat] || 0) * dt * capacityFactor;

      if (cat === 'Fish') {
        // Coral proximity bonus: fish near coral forage more effectively
        let nearCoral = false;
        for (const cp of coralPositions) {
          if (a.pos.distanceTo(cp) < CORAL_HABITAT_RANGE) {
            nearCoral = true;
            break;
          }
        }
        if (nearCoral) gain *= 1.5;

        // Schooling bonus: 2+ same-species fish nearby
        let schoolCount = 0;
        for (const other of agents) {
          if (other === a || other._dead || other.category !== 'Fish') continue;
          if (other.speciesId !== a.speciesId) continue;
          if (a.pos.distanceTo(other.pos) < 6) schoolCount++;
        }
        if (schoolCount >= 2) gain *= 1.2;

      } else if (cat === 'Invertebrate') {
        // Detritivore: gains more when close to seabed
        const terrainY = this._getHeightAt(a.pos.x, a.pos.z);
        const heightAbove = a.pos.y - terrainY;
        if (heightAbove < 2) gain *= 1.3;

      } else if (cat === 'Predator') {
        // Hunt: gain energy from proximity to Fish/Invertebrate
        for (const prey of agents) {
          if (prey._dead || prey._dying) continue;
          if (prey.category === 'Coral' || prey.category === 'Predator') continue;
          const d = a.pos.distanceTo(prey.pos);
          if (d < HUNT_RANGE) {
            a.energy += HUNT_GAIN * dt * capacityFactor;
            prey.energy -= HUNT_LOSS * dt;

            // Log occasional hunt events (throttled to avoid spam)
            if (Math.random() < dt * 0.1) {
              const predRec = this._agentRecords ? this._agentRecords.get(a) : null;
              const preyRec = this._agentRecords ? this._agentRecords.get(prey) : null;
              this._log(
                `Predator #${predRec?.id ?? '?'} hunting ${prey.category} #${preyRec?.id ?? '?'}`,
                'hunt'
              );
            }
          }
        }
      }

      a.energy += gain;

      // ─── Metabolism ───
      a.energy -= (BASE_METABOLISM[cat] || 1) * dt;

      // Clamp
      a.energy = Math.min(100, a.energy);

      // ─── Growth based on energy ───
      if (cat !== 'Coral') {
        const growFactor = 0.5 + 0.5 * Math.min(1, Math.max(0, a.energy) / 35);
        a.group.scale.setScalar(a.baseScale * growFactor);
      }

      // ─── Reproduction ───
      if (a.energy > REPRODUCE_ENERGY) {
        const popLimit = (CARRYING_CAP[cat] || 10) * 1.5;
        if (popCounts[cat] < popLimit) {
          a.energy -= REPRODUCE_COST;
          this._reproduce(a, agents);
          popCounts[cat]++;
        }
      }

      // ─── Death (starvation) ───
      if (a.energy <= 0 && cat !== 'Coral') {
        a._dying = true;
        a._deathTimer = 0;
        this._deathQueue.push(a);
        popCounts[cat] = Math.max(0, (popCounts[cat] || 1) - 1);
      }
    }

    // ─── Process death fades ───
    for (let i = this._deathQueue.length - 1; i >= 0; i--) {
      const a = this._deathQueue[i];
      a._deathTimer += dt;
      const t = Math.min(1, a._deathTimer / DEATH_FADE_DURATION);

      const scale = a.baseScale * (1 - t);
      a.group.scale.setScalar(Math.max(0.01, scale));

      a.group.traverse((child) => {
        if (child.isMesh && child.material) {
          if (!child.material._origTransparent) {
            child.material = child.material.clone();
            child.material.transparent = true;
            child.material._origTransparent = true;
          }
          child.material.opacity = 1 - t;
        }
      });

      if (t >= 1) {
        a._dead = true;
        this._scene.remove(a.group);
        a.group.traverse((child) => {
          if (child.isMesh) {
            if (child.geometry) child.geometry.dispose();
            if (child.material) child.material.dispose();
          }
        });
        this._deathQueue.splice(i, 1);

        const record = this._agentRecords ? this._agentRecords.get(a) : null;
        const id = record ? record.id : '?';
        this._log(`${a.category} #${id} starved (energy depleted)`, 'death');
      }
    }

    // ─── Population floor ───
    this._checkPopulationFloor(agents, popCounts);
  }

  /** Spawn from seed bank if any non-Coral category drops below MIN_VIABLE_POP */
  _checkPopulationFloor(agents, popCounts) {
    if (!this._sampleSprites) return;
    const { palette, sprites } = this._sampleSprites;
    if (!sprites || !palette) return;

    for (const cat of ['Fish', 'Invertebrate', 'Predator']) {
      const alive = popCounts[cat] || 0;
      if (alive < MIN_VIABLE_POP) {
        const needed = MIN_VIABLE_POP - alive;
        const catSprites = sprites.filter(s => s.categoryName === cat);
        if (catSprites.length === 0) continue;

        for (let i = 0; i < needed; i++) {
          const sprite = catSprites[Math.floor(Math.random() * catSprites.length)];
          this._spawnFromSeedBank(sprite, palette, cat);
        }
        this._log(`Seed bank: spawned ${needed} ${cat} (population floor)`, 'birth');
      }
    }
  }

  _spawnFromSeedBank(sprite, palette, category) {
    const { group } = extrudeSprite(sprite.pixels, palette, category);

    // Random position within reef area
    const x = (Math.random() - 0.5) * 30;
    const z = (Math.random() - 0.5) * 30;
    const terrainY = this._getHeightAt(x, z);
    let y;
    switch (category) {
      case 'Fish': y = terrainY + 4 + Math.random() * 8; break;
      case 'Invertebrate': y = terrainY + 0.3; break;
      case 'Predator': y = terrainY + 5 + Math.random() * 8; break;
      default: y = terrainY + 2; break;
    }

    const scale = category === 'Predator' ? 0.45 : 0.25;
    group.position.set(x, y, z);
    group.rotation.y = Math.random() * Math.PI * 2;
    group.scale.setScalar(scale);
    this._scene.add(group);

    const homePos = new THREE.Vector3(x, y, z);
    const traits = createRandomTraits(category);

    // Flatten sprite pixels to Uint8Array
    let spritePixels = null;
    if (sprite.pixels) {
      const size = sprite.pixels.length;
      const flat = new Uint8Array(size * size);
      for (let r = 0; r < size; r++)
        for (let c = 0; c < sprite.pixels[r].length; c++)
          flat[r * size + c] = sprite.pixels[r][c];
      spritePixels = flat;
    }

    this._behaviorSystem.add(
      group, category, homePos, null,
      0, null, spritePixels, palette, 0
    );

    const newAgent = this._behaviorSystem.getAgents().at(-1);
    newAgent.traits = traits;
    newAgent.energy = INITIAL_ENERGY;
    newAgent.fitness = 0;

    if (this._agentRecords) {
      const record = createCreatureRecord(category, traits);
      this._agentRecords.set(newAgent, record);
    }
  }

  _reproduce(parent, agents) {
    // Find a mate — same category nearby
    let mate = null;
    let mateDist = MATE_RANGE;
    for (const other of agents) {
      if (other === parent || other._dead || other._dying) continue;
      if (other.category !== parent.category) continue;
      if (parent.speciesId && other.speciesId !== parent.speciesId) continue;
      const d = parent.pos.distanceTo(other.pos);
      if (d < mateDist) { mate = other; mateDist = d; }
    }

    // Fish can have 1-2 offspring, others 1
    const offspringCount = parent.category === 'Fish'
      ? (1 + (Math.random() < 0.3 ? 1 : 0))
      : 1;

    for (let i = 0; i < offspringCount; i++) {
      const ox = parent.pos.x + (Math.random() - 0.5) * 3;
      const oz = parent.pos.z + (Math.random() - 0.5) * 3;
      let oy;
      if (parent.category === 'Coral' || parent.category === 'Invertebrate') {
        oy = this._getHeightAt(ox, oz) + (parent.category === 'Coral' ? 0.5 : 0.3);
      } else {
        oy = parent.pos.y + (Math.random() - 0.5) * 2;
      }

      const parentTraits = parent.traits || createRandomTraits(parent.category);
      const mateTraits = mate ? (mate.traits || createRandomTraits(parent.category)) : parentTraits;
      const childTraits = breedTraits(parentTraits, mateTraits);

      const spritePixels = parent.spritePixels;
      const palette = parent.palette;

      if (spritePixels && palette) {
        // Use Math.sqrt to handle both 16x16 and future 32x32 sprites
        const size = Math.round(Math.sqrt(spritePixels.length));
        const pixels2D = [];
        for (let r = 0; r < size; r++) {
          pixels2D.push(Array.from(spritePixels.slice(r * size, (r + 1) * size)));
        }
        const { group } = extrudeSprite(pixels2D, palette, parent.category);
        group.position.set(ox, oy, oz);
        group.scale.setScalar(parent.baseScale * 0.5); // born small
        this._scene.add(group);

        const homePos = new THREE.Vector3(ox, oy, oz);

        const parentRecord = this._agentRecords ? this._agentRecords.get(parent) : null;
        const mateRecord = mate && this._agentRecords ? this._agentRecords.get(mate) : null;
        const parentIds = [parentRecord?.id, mateRecord?.id].filter(id => id != null);
        const record = createCreatureRecord(parent.category, childTraits, parentIds);

        this._behaviorSystem.add(
          group, parent.category, homePos, null,
          parent.schoolId, parent.genome,
          new Uint8Array(spritePixels), palette, parent.speciesId
        );

        const newAgent = this._behaviorSystem.getAgents().at(-1);
        newAgent.traits = childTraits;
        newAgent.energy = INITIAL_ENERGY;
        newAgent.fitness = 0;

        if (this._agentRecords) {
          this._agentRecords.set(newAgent, record);
        }

        this._breedingFlash(parent);

        const id = record.id;
        const energy = parent.energy.toFixed(0);
        this._log(`${parent.category} offspring #${id} born (parent energy: ${energy})`, 'birth');
      }
    }
  }

  /** Flash parent white briefly (emissive pulse) */
  _breedingFlash(agent) {
    const meshes = [];
    agent.group.traverse((child) => {
      if (child.isMesh && child.material) {
        const origMat = child.material;
        const flashMat = origMat.clone();
        flashMat.emissive = new THREE.Color(0xffffff);
        flashMat.emissiveIntensity = 0.8;
        child.material = flashMat;
        meshes.push({ child, origMat, flashMat });
      }
    });
    setTimeout(() => {
      for (const { child, origMat, flashMat } of meshes) {
        child.material = origMat;
        flashMat.dispose();
      }
    }, 300);
  }
}
