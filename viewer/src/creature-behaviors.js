import * as THREE from 'three';
import { CoralGrowthController, SpriteMeshGrowthController } from './coral-growth.js';
import { VoxelAnimator, MAX_ANIMATED_CREATURES, SpriteMeshAnimator, MAX_SPRITE_ANIMATED } from './voxel-animator.js';

const _v = new THREE.Vector3();
const _v2 = new THREE.Vector3();

// ─── Shared constants ───

const NEURAL_INPUT_COUNT = 10;
const NEURAL_OUTPUT_COUNT = 5;

/**
 * Steering-behavior-based creature AI with player reactivity.
 * Supports both legacy steering and NEAT neural net brains.
 *
 * Reef Creature Categories:
 *   Coral        — Static organisms (no neural net, no movement)
 *   Fish         — Schooling reef fish (boids + flee)
 *   Invertebrate — Slow bottom-dwellers (seabed movement, freeze)
 *   Predator     — Fast hunters (seek prey, wide patrol)
 */
export class CreatureBehaviorSystem {
  constructor(getHeightAt) {
    this._agents = [];
    this._fishAgents = []; // separate list for boids neighbor queries
    this._getHeightAt = getHeightAt;
    this._playerPos = new THREE.Vector3(0, 12, 25);
    this._cameraPos = new THREE.Vector3(0, 12, 25);
    this._useLegacy = new URLSearchParams(window.location.search).has('legacy');
  }

  setPlayerPos(pos) { this._playerPos.copy(pos); }
  setCameraPos(pos) { this._cameraPos.copy(pos); }

  add(group, category, homePos, light, schoolId, genome, spritePixels, palette, speciesId, subtype = 0, growthData = null, meshInfos = null, isSpriteMesh = false, growthUniforms = null, animUniforms = null) {
    const agent = new Agent(group, category, homePos, light, schoolId, genome);
    agent.spritePixels = spritePixels || null;
    agent.palette = palette || null;
    agent.speciesId = speciesId || 0;
    agent.subtype = subtype;
    agent.isSpriteMesh = isSpriteMesh;

    if (isSpriteMesh) {
      // Sprite mesh mode: GPU-driven animation
      if (category === 'Coral' && growthUniforms) {
        agent.growthController = new SpriteMeshGrowthController(group, growthUniforms);
      }
      if (category !== 'Coral' && animUniforms) {
        agent.spriteMeshAnimator = new SpriteMeshAnimator(group, animUniforms);
      }
    } else {
      // Voxel mode: CPU InstancedMesh animation
      if (category === 'Coral' && growthData) {
        agent.growthController = new CoralGrowthController(group, growthData);
      }
      if (category !== 'Coral' && meshInfos) {
        const animatedCount = this._agents.filter(a => a.voxelAnimator).length;
        if (animatedCount < MAX_ANIMATED_CREATURES) {
          agent.voxelAnimator = new VoxelAnimator(group, meshInfos, category, subtype);
        }
      }
    }

    this._agents.push(agent);
    if (category === 'Fish') this._fishAgents.push(agent);
  }

  /** Get all agents (used by sprite evolution to access sprite data) */
  getAgents() { return this._agents; }

  /** Hot-swap genomes for all agents of a given category (used by live evolution) */
  setGenomeForCategory(category, genomes) {
    const pool = Array.isArray(genomes) ? genomes : [genomes];
    for (const a of this._agents) {
      if (a.category === category) {
        a.genome = pool[Math.floor(Math.random() * pool.length)];
      }
    }
  }

  update(dt, elapsed) {
    for (const a of this._agents) {
      // Neural net path (if genome assigned and not legacy mode)
      if (a.genome && !this._useLegacy) {
        this._updateNeural(a, dt, elapsed);
        continue;
      }

      // Legacy steering fallback
      switch (a.category) {
        case 'Coral':
          // Progressive voxel growth (or legacy scale fallback)
          if (a.growthController) {
            a.growthController.update(dt);
          } else if (a.coralGrowth < 1) {
            a.coralGrowth = Math.min(1, a.coralGrowth + dt / 30);
            a.group.scale.y = a.baseScale * (0.5 + 0.5 * a.coralGrowth);
          }
          break;
        case 'Fish': this._updateFish(a, dt, elapsed); break;
        case 'Invertebrate': this._updateInvertebrate(a, dt, elapsed); break;
        case 'Predator': this._updatePredator(a, dt, elapsed); break;
      }

      // Per-creature animation (voxel CPU or sprite-mesh GPU)
      if (a.voxelAnimator) {
        const speed = a.vel ? a.vel.length() / Math.max(a.baseMaxSpeed, 0.1) : 0;
        a.voxelAnimator.update(elapsed, dt, Math.min(1, speed), this._cameraPos);
      } else if (a.spriteMeshAnimator) {
        const speed = a.vel ? a.vel.length() / Math.max(a.baseMaxSpeed, 0.1) : 0;
        a.spriteMeshAnimator.update(elapsed, dt, Math.min(1, speed), this._cameraPos);
      }
    }
  }

  // ═══════════════════════════════════════════════════════════
  //  NEURAL NET UPDATE
  // ═══════════════════════════════════════════════════════════

  _updateNeural(a, dt, elapsed) {
    const inputs = this._computeInputs(a, elapsed);
    const outputs = a.genome.activate(inputs);

    // Motor outputs -> force
    const maxF = a.maxForce * 3;
    const force = _v.set(
      outputs[0] * maxF,       // forceX
      outputs[2] * maxF * 0.67, // forceY (scaled down)
      outputs[1] * maxF        // forceZ
    );

    // Speed multiplier from output[3]: remap [-1,1] -> [0,1]
    const speedMul = (outputs[3] + 1) * 0.5;
    a.maxSpeed = a.baseMaxSpeed * Math.max(0.1, speedMul);

    // Visual pulse from output[4]: remap [-1,1] -> [0,1]
    a.visualPulse = (outputs[4] + 1) * 0.5;

    // Apply category-specific hard constraints
    this._applyCategoryConstraints(a, force);

    // Integrate
    integrate(a, force, dt, a.categoryDrag);
    a.group.position.copy(a.pos);

    // Category-specific visual animation
    this._applyVisualPulse(a, dt, elapsed);

    // Coral growth animation (neural path)
    if (a.category === 'Coral') {
      if (a.growthController) {
        a.growthController.update(dt);
      } else if (a.coralGrowth < 1) {
        a.coralGrowth = Math.min(1, a.coralGrowth + dt / 30);
        a.group.scale.y = a.baseScale * (0.5 + 0.5 * a.coralGrowth);
      }
    }

    // Per-creature animation (neural path)
    if (a.voxelAnimator) {
      const speed = a.vel.length() / Math.max(a.baseMaxSpeed, 0.1);
      a.voxelAnimator.update(elapsed, dt, Math.min(1, speed), this._cameraPos);
    } else if (a.spriteMeshAnimator) {
      const speed = a.vel.length() / Math.max(a.baseMaxSpeed, 0.1);
      a.spriteMeshAnimator.update(elapsed, dt, Math.min(1, speed), this._cameraPos);
    }

    // Orient to velocity (skip for Coral)
    if (a.category !== 'Coral') {
      orientToVelocity(a, dt, 3.0);
    }
  }

  /** Build 10-element sensor array from agent state */
  _computeInputs(a, elapsed) {
    const dx = this._playerPos.x - a.pos.x;
    const dz = this._playerPos.z - a.pos.z;
    const playerDist = Math.sqrt(dx * dx + dz * dz) || 0.001;
    const invDist = 1 / playerDist;

    const terrainY = this._getHeightAt(a.pos.x, a.pos.z);

    // Nearest neighbor distance (same species only for fish)
    let nearestDist = 10;
    if (a.category === 'Fish') {
      for (const other of this._fishAgents) {
        if (other === a || other.speciesId !== a.speciesId) continue;
        const d = a.pos.distanceTo(other.pos);
        if (d < nearestDist) nearestDist = d;
      }
    }

    return [
      /* 0 playerDirX */       Math.max(-1, Math.min(1, dx * invDist)),
      /* 1 playerDirZ */       Math.max(-1, Math.min(1, dz * invDist)),
      /* 2 playerProximity */  Math.max(0, Math.min(1, 1 - playerDist / 50)),
      /* 3 homeDirX */         Math.max(-1, Math.min(1, (a.homePos.x - a.pos.x) / 30)),
      /* 4 homeDirZ */         Math.max(-1, Math.min(1, (a.homePos.z - a.pos.z) / 30)),
      /* 5 heightAboveSeabed */Math.max(0, Math.min(1, (a.pos.y - terrainY) / 30)),
      /* 6 velocityX */        Math.max(-1, Math.min(1, a.vel.x / (a.baseMaxSpeed || 1))),
      /* 7 velocityZ */        Math.max(-1, Math.min(1, a.vel.z / (a.baseMaxSpeed || 1))),
      /* 8 nearestNeighborDist */ Math.min(1, nearestDist / 10),
      /* 9 timePhase */        Math.sin(elapsed * 0.5 + a.phase),
    ];
  }

  /** Hard physics limits per category */
  _applyCategoryConstraints(a, force) {
    const terrainY = this._getHeightAt(a.pos.x, a.pos.z);

    switch (a.category) {
      case 'Invertebrate':
        // Lock to seabed
        force.y = 0;
        a.vel.y = 0;
        a.pos.y = terrainY + 0.3;
        break;

      case 'Fish':
        // Stay above seabed, below surface
        if (a.pos.y < terrainY + 1) force.y += 2;
        if (a.pos.y > 28) force.y -= 2;
        break;

      case 'Predator':
        // Wide altitude range but stay in water
        if (a.pos.y < terrainY + 2) force.y += 1;
        if (a.pos.y > 28) force.y -= 1;
        break;
    }
  }

  /** Map visualPulse output to category-specific animation */
  _applyVisualPulse(a, dt, elapsed) {
    const pulse = a.visualPulse;

    switch (a.category) {
      case 'Fish': {
        // Tail waggle amplitude + pitch for organic swimming
        const speedRatio = a.vel.length() / (a.baseMaxSpeed || 1);
        a.group.rotation.z = Math.sin(elapsed * (2 + speedRatio * 3) + a.phase) * 0.25 * (0.3 + pulse * 0.7);
        a.group.rotation.x = Math.sin(elapsed * (1.5 + speedRatio * 2) + a.phase * 1.3) * 0.08;
        break;
      }
      case 'Invertebrate':
        // Feeding bob motion
        a.group.rotation.x = Math.sin(elapsed * 1.5 + a.phase) * 0.04 * pulse;
        break;

      case 'Predator':
        // Subtle body sway
        a.group.rotation.z = Math.sin(elapsed * 1.0 + a.phase) * 0.03 * pulse;
        break;
    }
  }

  // ═══════════════════════════════════════════════════════════
  //  LEGACY STEERING — kept for ?legacy=true fallback
  // ═══════════════════════════════════════════════════════════

  // ─── Fish: boids + wander + flee player ───
  _updateFish(a, dt, elapsed) {
    const force = _v.set(0, 0, 0);

    // Scatter burst from predator proximity
    if (a._scatterTimer > 0) {
      a._scatterTimer -= dt;
      a.maxSpeed = a._scatterSpeed || a.baseMaxSpeed * 2;
    }

    const sep = _v2.set(0, 0, 0);
    const ali = new THREE.Vector3();
    const coh = new THREE.Vector3();
    let sepN = 0, aliN = 0, cohN = 0;

    for (const other of this._fishAgents) {
      if (other === a || other.speciesId !== a.speciesId) continue;
      const dx = a.pos.x - other.pos.x;
      const dy = a.pos.y - other.pos.y;
      const dz = a.pos.z - other.pos.z;
      const distSq = dx * dx + dy * dy + dz * dz;

      if (distSq < 2.0 * 2.0 && distSq > 0.001) {
        const dist = Math.sqrt(distSq);
        sep.x += dx / (dist * dist); sep.y += dy / (dist * dist); sep.z += dz / (dist * dist);
        sepN++;
      }
      if (distSq < 5.0 * 5.0) { ali.add(other.vel); aliN++; }
      if (distSq < 7.0 * 7.0) { coh.add(other.pos); cohN++; }
    }

    if (sepN > 0) {
      sep.divideScalar(sepN).normalize().multiplyScalar(a.maxSpeed).sub(a.vel);
      sep.clampLength(0, a.maxForce);
      force.addScaledVector(sep, 2.5);
    }
    if (aliN > 0) {
      ali.divideScalar(aliN).normalize().multiplyScalar(a.maxSpeed).sub(a.vel);
      ali.clampLength(0, a.maxForce);
      force.addScaledVector(ali, 1.0);
    }
    if (cohN > 0) {
      coh.divideScalar(cohN).sub(a.pos).normalize().multiplyScalar(a.maxSpeed).sub(a.vel);
      coh.clampLength(0, a.maxForce);
      force.addScaledVector(coh, 1.2);
    }

    force.addScaledVector(wander3D(a, dt), 0.4);

    const toPlayer = a.pos.distanceTo(this._playerPos);
    if (toPlayer < 10) {
      const urgency = 1 - toPlayer / 10;
      const flee = fleeForce(a, this._playerPos);
      force.addScaledVector(flee, 4.0 * urgency * urgency);
      a.maxSpeed = THREE.MathUtils.lerp(a.baseMaxSpeed, a.baseMaxSpeed * 1.8, urgency);
    } else {
      a.maxSpeed = THREE.MathUtils.lerp(a.maxSpeed, a.baseMaxSpeed, dt * 2);
    }

    const homeDistSq = a.pos.distanceToSquared(a.homePos);
    if (homeDistSq > 20 * 20) {
      force.addScaledVector(seekForce(a, a.homePos), 0.8);
    }

    const terrainY = this._getHeightAt(a.pos.x, a.pos.z) + 1;
    if (a.pos.y < terrainY) force.y += 2;
    if (a.pos.y > 28) force.y -= 2;

    integrate(a, force, dt);
    orientToVelocity(a, dt, 4.0);

    // School wobble sync: when 3+ same-species aligned, synchronize phases
    if (aliN >= 2) {
      // Average phase of aligned neighbors for synchronized wobble
      let avgPhase = 0;
      let phaseCount = 0;
      for (const other of this._fishAgents) {
        if (other === a || other.speciesId !== a.speciesId) continue;
        const dot = a.vel.dot(other.vel) / (a.vel.length() * other.vel.length() + 0.001);
        if (dot > 0.8) {
          avgPhase += other.phase;
          phaseCount++;
        }
      }
      if (phaseCount >= 2) {
        avgPhase /= phaseCount;
        a.phase = THREE.MathUtils.lerp(a.phase, avgPhase, dt * 0.5);
      }
    }

    const speedRatio = a.vel.length() / a.baseMaxSpeed;
    a.group.rotation.z = Math.sin(elapsed * (2 + speedRatio * 3) + a.phase) * 0.25 * (0.5 + speedRatio);
  }

  // ─── Invertebrate: wander on seabed + freeze when player approaches ───
  _updateInvertebrate(a, dt, elapsed) {
    const playerDist = a.pos.distanceTo(this._playerPos);
    const force = _v.set(0, 0, 0);

    if (playerDist < 5) {
      a.freezeTimer = 2.0;
      const shrink = THREE.MathUtils.lerp(a.baseScale, a.baseScale * 0.7, Math.min(1, (5 - playerDist) / 3));
      a.group.scale.setScalar(shrink);
      a.vel.multiplyScalar(0.9);
    } else if (a.freezeTimer > 0) {
      a.freezeTimer -= dt;
      a.vel.multiplyScalar(0.95);
      a.group.scale.setScalar(THREE.MathUtils.lerp(a.group.scale.x, a.baseScale, dt * 2));
    } else {
      a.group.scale.setScalar(THREE.MathUtils.lerp(a.group.scale.x, a.baseScale, dt * 2));
      const w = wander3D(a, dt);
      w.y = 0;
      force.addScaledVector(w, 0.5);

      if (a.pos.distanceToSquared(a.homePos) > 15 * 15) {
        force.addScaledVector(seekForce(a, a.homePos), 0.4);
      }

      a.pauseTimer -= dt;
      if (a.pauseTimer <= 0) {
        a.pauseTimer = 1 + Math.random() * 3;
        if (Math.random() < 0.3) {
          a.vel.multiplyScalar(0.1);
          a.pauseTimer += 1 + Math.random() * 2;
        }
      }
    }

    force.y = 0;
    a.vel.y = 0;
    integrate(a, force, dt, 0.6);

    a.pos.y = this._getHeightAt(a.pos.x, a.pos.z) + 0.3;
    a.group.position.copy(a.pos);

    if (a.vel.lengthSq() > 0.01) {
      const target = Math.atan2(a.vel.x, a.vel.z);
      a.facingY = lerpAngle(a.facingY, target, dt * 2);
      a.group.rotation.y = a.facingY;
    }
  }

  // ─── Predator: actively seek other creatures, wide patrol ───
  _updatePredator(a, dt, elapsed) {
    const force = _v.set(0, 0, 0);

    // Find nearest non-Predator, non-Coral creature to pursue
    let nearestPrey = null;
    let nearestPreyDist = 25;
    for (const other of this._agents) {
      if (other === a) continue;
      if (other.category === 'Predator' || other.category === 'Coral') continue;
      const d = a.pos.distanceTo(other.pos);
      if (d < nearestPreyDist) {
        nearestPreyDist = d;
        nearestPrey = other;
      }
    }

    let chasing = false;
    if (nearestPrey && nearestPreyDist < 20) {
      chasing = true;
      // Pursue prey
      const urgency = 1 - nearestPreyDist / 20;
      force.addScaledVector(seekForce(a, nearestPrey.pos), 0.8 * urgency);
      a.maxSpeed = THREE.MathUtils.lerp(a.baseMaxSpeed, a.baseMaxSpeed * 1.5, urgency);

      // Prey scatter burst when predator is within 3 units
      if (nearestPreyDist < 3 && !nearestPrey._scatterTimer) {
        nearestPrey._scatterTimer = 0.5;
        nearestPrey._scatterSpeed = nearestPrey.baseMaxSpeed * 2;
      }
    } else {
      // Wide patrol wander
      force.addScaledVector(wander3D(a, dt), 0.5);
      a.maxSpeed = THREE.MathUtils.lerp(a.maxSpeed, a.baseMaxSpeed, dt * 2);
    }

    // Home tether (tightened to keep predators visible)
    const homeDistSq = a.pos.distanceToSquared(a.homePos);
    if (homeDistSq > 15 * 15) {
      force.addScaledVector(seekForce(a, a.homePos), 0.4);
    }

    // Altitude constraints
    const terrainY = this._getHeightAt(a.pos.x, a.pos.z) + 2;
    if (a.pos.y < terrainY) force.y += 1;
    if (a.pos.y > 28) force.y -= 1;

    // Gentle undulation
    const t = elapsed + a.phase;
    force.y += Math.sin(t * 0.15) * 0.02;

    integrate(a, force, dt, 0.2);
    orientToVelocity(a, dt, 3.0);

    // Chase visual: stretch along Z when pursuing
    if (chasing) {
      a.group.scale.z = a.baseScale * 1.3;
    } else {
      a.group.scale.z = THREE.MathUtils.lerp(a.group.scale.z, a.baseScale, dt * 3);
    }

    // Subtle body sway
    a.group.rotation.z = Math.sin(elapsed * 1.0 + a.phase) * 0.03;
  }
}

// ─── Agent data class ───

class Agent {
  constructor(group, category, homePos, light, schoolId, genome) {
    this.group = group;
    this.category = category;
    this.homePos = homePos.clone();
    this.pos = group.position.clone();
    this.vel = new THREE.Vector3(
      (Math.random() - 0.5) * 0.5,
      (Math.random() - 0.5) * 0.1,
      (Math.random() - 0.5) * 0.5
    );
    this.light = light;
    this.schoolId = schoolId;
    this.genome = genome || null;
    this.visualPulse = 0;
    this.phase = Math.random() * Math.PI * 2;
    this.baseScale = group.scale.x;
    this.facingY = group.rotation.y;
    this.energy = 50;

    // Wander state
    this.wanderAngle = Math.random() * Math.PI * 2;
    this.wanderAngleY = 0;

    // Category-specific defaults
    switch (category) {
      case 'Fish':
        this.maxSpeed = 2.5 + Math.random() * 1.0;
        this.maxForce = 0.6;
        this.mass = 1.0;
        this.categoryDrag = 0.3;
        break;
      case 'Invertebrate':
        this.maxSpeed = 0.5;
        this.maxForce = 0.2;
        this.mass = 2.0;
        this.categoryDrag = 0.6;
        this.freezeTimer = 0;
        this.pauseTimer = 1 + Math.random() * 3;
        break;
      case 'Predator':
        this.maxSpeed = 3.0;
        this.maxForce = 0.8;
        this.mass = 1.5;
        this.categoryDrag = 0.2;
        break;
      default: // Coral
        this.maxSpeed = 0;
        this.maxForce = 0;
        this.mass = 1;
        this.categoryDrag = 0.3;
        this.coralGrowth = 0;
    }
    this.baseMaxSpeed = this.maxSpeed;
  }
}

// ─── Steering primitives ───

function seekForce(a, target) {
  const desired = target.clone().sub(a.pos).normalize().multiplyScalar(a.maxSpeed);
  return desired.sub(a.vel).clampLength(0, a.maxForce);
}

function fleeForce(a, target) {
  const desired = a.pos.clone().sub(target).normalize().multiplyScalar(a.maxSpeed);
  return desired.sub(a.vel).clampLength(0, a.maxForce);
}

function wander3D(a, dt) {
  const CIRCLE_DIST = 2.0;
  const CIRCLE_RADIUS = 0.8;
  const JITTER = 0.3;

  a.wanderAngle += (Math.random() - 0.5) * JITTER;
  a.wanderAngleY += (Math.random() - 0.5) * JITTER * 0.3;

  const ahead = a.vel.length() > 0.01
    ? a.vel.clone().normalize().multiplyScalar(CIRCLE_DIST)
    : new THREE.Vector3(Math.sin(a.wanderAngle), 0, Math.cos(a.wanderAngle)).multiplyScalar(CIRCLE_DIST);

  const displacement = new THREE.Vector3(
    Math.cos(a.wanderAngle) * CIRCLE_RADIUS,
    Math.sin(a.wanderAngleY) * CIRCLE_RADIUS * 0.3,
    Math.sin(a.wanderAngle) * CIRCLE_RADIUS
  );

  return ahead.add(displacement);
}

function integrate(a, force, dt, drag = 0.3) {
  force.clampLength(0, a.maxForce * 3);
  a.vel.addScaledVector(force, dt / a.mass);
  a.vel.clampLength(0, a.maxSpeed);
  a.vel.multiplyScalar(1 - drag * dt);
  a.pos.addScaledVector(a.vel, dt);

  // Hard spatial bounds — keep all creatures within 40x40 area
  a.pos.x = Math.max(-20, Math.min(20, a.pos.x));
  a.pos.z = Math.max(-20, Math.min(20, a.pos.z));

  a.group.position.copy(a.pos);
}

function orientToVelocity(a, dt, rate) {
  if (a.vel.lengthSq() < 0.01) return;
  const target = Math.atan2(a.vel.x, a.vel.z);
  a.facingY = lerpAngle(a.facingY, target, dt * rate);
  a.group.rotation.y = a.facingY;
}

function lerpAngle(current, target, factor) {
  let diff = target - current;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return current + diff * Math.min(factor, 1);
}
