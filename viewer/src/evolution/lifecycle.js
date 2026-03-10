/**
 * LifecycleSystem — age, growth, reproduction, and death for reef creatures.
 *
 * - Age:  0→1 over ~120 seconds
 * - Growth: scale 0.5x at birth, 1.0x at age 0.3, full sizeScale at age 1.0
 * - Reproduction: age > 0.7 + fitness > threshold → spawn 1-2 offspring
 * - Death: age > 1.0 → fade out + remove
 * - Coral is immortal (no aging)
 */

import * as THREE from 'three';
import { extrudeSprite } from '../voxel-extruder.js';
import { breedTraits, createRandomTraits, createCreatureRecord, computePatternFromSprite } from './traits.js';

const LIFESPAN = 120; // seconds for age 0→1
const MAX_FISH_POP = 25;
const REPRODUCE_AGE = 0.7;
const REPRODUCE_FITNESS_THRESHOLD = 10;
const DEATH_FADE_DURATION = 1.0; // seconds

export class LifecycleSystem {
  /**
   * @param {import('../creature-behaviors.js').CreatureBehaviorSystem} behaviorSystem
   * @param {THREE.Scene} scene
   * @param {Function} getHeightAt
   * @param {Map} agentRecords - evolve-runner's agent→record map (null if non-evolve)
   * @param {Function|null} eventLogAdd - optional event log callback
   */
  constructor(behaviorSystem, scene, getHeightAt, agentRecords, eventLogAdd) {
    this._behaviorSystem = behaviorSystem;
    this._scene = scene;
    this._getHeightAt = getHeightAt;
    this._agentRecords = agentRecords;
    this._log = eventLogAdd || (() => {});
    this._deathQueue = []; // agents being faded out
  }

  update(dt) {
    const agents = this._behaviorSystem.getAgents();

    for (const a of agents) {
      if (a.category === 'Coral') continue; // immortal
      if (a._dead) continue;

      // --- Age ---
      if (a.age === undefined) {
        a.age = 0;
        a.birthTime = performance.now();
        a._reproduced = false;
      }
      a.age = Math.min(1.2, a.age + dt / LIFESPAN);

      // --- Growth ---
      if (a.age < 0.3) {
        const growFactor = 0.5 + (a.age / 0.3) * 0.5; // 0.5x → 1.0x
        const s = a.baseScale * growFactor;
        a.group.scale.setScalar(s);
      }

      // --- Reproduction ---
      if (a.category === 'Fish' && a.age > REPRODUCE_AGE && !a._reproduced) {
        const fishCount = agents.filter(ag => ag.category === 'Fish' && !ag._dead).length;
        const fitness = a.fitness || 0;
        if (fishCount < MAX_FISH_POP && fitness > REPRODUCE_FITNESS_THRESHOLD) {
          a._reproduced = true;
          this._reproduce(a);
        }
      }

      // --- Death ---
      if (a.age > 1.0 && !a._dying) {
        a._dying = true;
        a._deathTimer = 0;
        this._deathQueue.push(a);
      }
    }

    // Process death fades
    for (let i = this._deathQueue.length - 1; i >= 0; i--) {
      const a = this._deathQueue[i];
      a._deathTimer += dt;
      const t = Math.min(1, a._deathTimer / DEATH_FADE_DURATION);

      // Scale down and fade opacity
      const scale = a.baseScale * (1 - t);
      a.group.scale.setScalar(Math.max(0.01, scale));

      // Set opacity on all mesh materials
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
        // Dispose geometry
        a.group.traverse((child) => {
          if (child.isMesh) {
            if (child.geometry) child.geometry.dispose();
            if (child.material) child.material.dispose();
          }
        });
        this._deathQueue.splice(i, 1);

        const record = this._agentRecords ? this._agentRecords.get(a) : null;
        const id = record ? record.id : '?';
        this._log(`${a.category} #${id} died of old age`, 'death');
      }
    }
  }

  _reproduce(parent) {
    const agents = this._behaviorSystem.getAgents();
    // Find a mate — same species nearby
    let mate = null;
    let mateDist = 10;
    for (const other of agents) {
      if (other === parent || other._dead || other.category !== parent.category) continue;
      if (parent.speciesId && other.speciesId !== parent.speciesId) continue;
      const d = parent.pos.distanceTo(other.pos);
      if (d < mateDist) { mate = other; mateDist = d; }
    }

    const offspringCount = 1 + (Math.random() < 0.3 ? 1 : 0);
    for (let i = 0; i < offspringCount; i++) {
      const ox = parent.pos.x + (Math.random() - 0.5) * 3;
      const oz = parent.pos.z + (Math.random() - 0.5) * 3;
      const oy = parent.pos.y + (Math.random() - 0.5) * 2;

      // Breed traits
      const parentTraits = parent.traits || createRandomTraits(parent.category);
      const mateTraits = mate ? (mate.traits || createRandomTraits(parent.category)) : parentTraits;
      const childTraits = breedTraits(parentTraits, mateTraits);

      // Use parent sprite if no evolver available
      const spritePixels = parent.spritePixels;
      const palette = parent.palette;

      if (spritePixels && palette) {
        // Convert flat pixels to 2D
        const pixels2D = [];
        for (let r = 0; r < 16; r++) {
          pixels2D.push(Array.from(spritePixels.slice(r * 16, (r + 1) * 16)));
        }
        const { group } = extrudeSprite(pixels2D, palette, parent.category);
        group.position.set(ox, oy, oz);
        group.scale.setScalar(parent.baseScale * 0.5); // born small
        this._scene.add(group);

        const homePos = new THREE.Vector3(ox, oy, oz);

        // Create record
        const parentRecord = this._agentRecords ? this._agentRecords.get(parent) : null;
        const mateRecord = mate && this._agentRecords ? this._agentRecords.get(mate) : null;
        const parentIds = [parentRecord?.id, mateRecord?.id].filter(id => id != null);
        const record = createCreatureRecord(parent.category, childTraits, parentIds);

        // Add to behavior system
        this._behaviorSystem.add(
          group, parent.category, homePos, null,
          parent.schoolId, parent.genome,
          new Uint8Array(spritePixels), palette, parent.speciesId
        );

        // Get newly added agent and set up
        const newAgent = this._behaviorSystem.getAgents().at(-1);
        newAgent.traits = childTraits;
        newAgent.age = 0;
        newAgent.fitness = 0;
        newAgent._reproduced = false;

        if (this._agentRecords) {
          this._agentRecords.set(newAgent, record);
        }

        // Breeding flash on parent
        this._breedingFlash(parent);

        const id = record.id;
        const speed = childTraits.speed.toFixed(2);
        this._log(`${parent.category} offspring #${id} born (speed: ${speed})`, 'birth');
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
    // Restore after 300ms
    setTimeout(() => {
      for (const { child, origMat, flashMat } of meshes) {
        child.material = origMat;
        flashMat.dispose();
      }
    }, 300);
  }
}
