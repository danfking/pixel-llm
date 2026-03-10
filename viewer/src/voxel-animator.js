import * as THREE from 'three';

const _matrix = new THREE.Matrix4();
const _pos = new THREE.Vector3();

/**
 * Per-voxel displacement animation for moving creatures.
 *
 * Each voxel knows its source (row, col) from the sprite.
 * Displacement functions compute per-voxel offsets based on
 * category, subtype, elapsed time, and creature velocity.
 *
 * LOD: Full voxel animation within 15 units of camera,
 * group-level wobble beyond that.
 */
export class VoxelAnimator {
  /**
   * @param {THREE.Group} group - Creature's voxel group
   * @param {object[]} meshInfos - From extrudeSpriteAnimated()
   * @param {string} category - Coral/Fish/Invertebrate/Predator
   * @param {number} subtype - Subtype index for animation selection
   * @param {number} spriteSize - Sprite dimension (32)
   */
  constructor(group, meshInfos, category, subtype = 0, spriteSize = 32) {
    this._group = group;
    this._meshInfos = meshInfos;
    this._category = category;
    this._subtype = subtype;
    this._spriteSize = spriteSize;
    this._phase = Math.random() * Math.PI * 2;
    this._animFn = this._selectAnimFn(category, subtype);
  }

  /**
   * Select animation function based on category and subtype.
   */
  _selectAnimFn(category, subtype) {
    switch (category) {
      case 'Fish':
        if (subtype === 5) return this._bobAnimation;   // Seahorse
        return this._swimAnimation;                       // All other fish
      case 'Invertebrate':
        switch (subtype) {
          case 0: return this._crawlAnimation;            // Sea Star
          case 1: return this._creepAnimation;            // Sea Urchin
          case 2: return this._undulateAnimation;         // Nudibranch
          case 3: return this._scuttleAnimation;          // Crab
          case 4: return this._pulseAnimation;            // Jellyfish
          case 5: return this._waveAnimation;             // Octopus
          default: return this._undulateAnimation;
        }
      case 'Predator':
        if (subtype === 3) return this._glideAnimation;   // Manta Ray
        if (subtype === 4) return this._paddleAnimation;  // Sea Turtle
        return this._swimAnimation;                        // Shark, Moray, etc.
      default:
        return null;
    }
  }

  /**
   * Update per-voxel displacement. Call each frame.
   * @param {number} elapsed - Total elapsed time
   * @param {number} dt - Delta time
   * @param {number} speed - Creature's current speed (0-1 normalized)
   * @param {THREE.Vector3|null} cameraPos - For LOD
   */
  update(elapsed, dt, speed = 0.5, cameraPos = null) {
    if (!this._animFn) return;

    // LOD: skip per-voxel animation if too far from camera
    if (cameraPos) {
      const dist = this._group.position.distanceTo(cameraPos);
      if (dist > 15) return; // Use group-level animation only
    }

    const t = elapsed + this._phase;
    const halfSize = this._spriteSize / 2;

    for (const info of this._meshInfos) {
      const { mesh, basePositions, rowCols, count } = info;
      let changed = false;

      for (let i = 0; i < count; i++) {
        const bx = basePositions[i * 3];
        const by = basePositions[i * 3 + 1];
        const bz = basePositions[i * 3 + 2];
        const row = rowCols[i * 2];
        const col = rowCols[i * 2 + 1];

        // Compute displacement
        const offset = this._animFn.call(this, t, row, col, halfSize, speed);

        _pos.set(bx + offset.x, by + offset.y, bz + offset.z);
        _matrix.makeTranslation(_pos.x, _pos.y, _pos.z);
        mesh.setMatrixAt(i, _matrix);
        changed = true;
      }

      if (changed) {
        mesh.instanceMatrix.needsUpdate = true;
      }
    }
  }

  // ═══════════════════════════════════════════════════════════
  //  ANIMATION FUNCTIONS
  //  Each returns {x, y, z} displacement offset for one voxel.
  // ═══════════════════════════════════════════════════════════

  /**
   * Fish/Predator swim: sinusoidal row offset, amplitude increases toward tail.
   */
  _swimAnimation(t, row, col, halfSize, speed) {
    const freq = 3.0 + speed * 2.0;
    const relCol = (col - halfSize) / halfSize; // -1 (head) to 1 (tail)
    const amplitude = Math.max(0, relCol) * 0.8 * (0.3 + speed * 0.7);
    const dx = Math.sin(t * freq + col * 0.3) * amplitude;
    return { x: dx, y: 0, z: 0 };
  }

  /**
   * Seahorse bob: vertical oscillation + upper-body tilt.
   */
  _bobAnimation(t, row, col, halfSize, speed) {
    const freq = 1.5;
    const dy = Math.sin(t * freq) * 0.5;
    // Upper body tilts more
    const relRow = row / (halfSize * 2);
    const tilt = Math.sin(t * freq * 0.7) * 0.2 * (1 - relRow);
    return { x: tilt, y: dy * (0.5 + (1 - relRow) * 0.5), z: 0 };
  }

  /**
   * Sea Star crawl: radial arm undulation with phase offset per arm.
   */
  _crawlAnimation(t, row, col, halfSize, speed) {
    const dx = col - halfSize;
    const dy_rel = row - halfSize;
    const angle = Math.atan2(dy_rel, dx);
    const dist = Math.sqrt(dx * dx + dy_rel * dy_rel) / halfSize;
    const armPhase = Math.floor((angle + Math.PI) / (Math.PI * 2 / 5)) * (Math.PI * 2 / 5);
    const wave = Math.sin(t * 1.2 + armPhase * 3) * dist * 0.3;
    return { x: 0, y: wave, z: 0 };
  }

  /**
   * Sea Urchin creep: spine tips wiggle, body barely moves.
   */
  _creepAnimation(t, row, col, halfSize, speed) {
    const dx = col - halfSize;
    const dy_rel = row - halfSize;
    const dist = Math.sqrt(dx * dx + dy_rel * dy_rel) / halfSize;
    // Only outermost voxels oscillate
    if (dist < 0.6) return { x: 0, y: 0, z: 0 };
    const wiggle = Math.sin(t * 4 + dx * 0.5 + dy_rel * 0.5) * 0.15 * dist;
    return { x: wiggle * (dx / halfSize) * 0.5, y: wiggle, z: 0 };
  }

  /**
   * Nudibranch undulate: body wave traveling head -> tail.
   */
  _undulateAnimation(t, row, col, halfSize, speed) {
    const relCol = col / (halfSize * 2);
    const wave = Math.sin(t * 2.5 - relCol * 4) * 0.3 * (0.3 + speed);
    return { x: wave, y: 0, z: 0 };
  }

  /**
   * Crab scuttle: lateral body shift + alternating leg displacement.
   */
  _scuttleAnimation(t, row, col, halfSize, speed) {
    const relRow = row / (halfSize * 2);
    // Lateral body shift
    const shift = Math.sin(t * 3) * 0.3 * (0.3 + speed);
    // Legs alternate (bottom half only)
    let legOffset = 0;
    if (relRow > 0.6) {
      const legPhase = (col % 2 === 0) ? 0 : Math.PI;
      legOffset = Math.sin(t * 5 + legPhase) * 0.2;
    }
    return { x: shift, y: legOffset, z: 0 };
  }

  /**
   * Jellyfish pulse: bell contracts/expands, tentacles wave.
   */
  _pulseAnimation(t, row, col, halfSize, speed) {
    const relRow = row / (halfSize * 2);
    const freq = 1.5;

    if (relRow < 0.5) {
      // Bell (top half): horizontal squeeze/expand
      const squeeze = Math.sin(t * freq) * 0.15;
      const relCol = (col - halfSize) / halfSize;
      return { x: relCol * squeeze, y: Math.sin(t * freq) * 0.1, z: 0 };
    } else {
      // Tentacles (bottom half): vertical wave
      const tentaclePhase = col * 0.8;
      const wave = Math.sin(t * 2 + tentaclePhase) * 0.4 * (relRow - 0.5) * 2;
      return { x: 0, y: wave, z: 0 };
    }
  }

  /**
   * Octopus wave: per-tentacle sinusoidal Y offset on bottom half.
   */
  _waveAnimation(t, row, col, halfSize, speed) {
    const relRow = row / (halfSize * 2);

    if (relRow < 0.4) {
      // Head: gentle sway
      return { x: Math.sin(t * 0.8) * 0.05, y: 0, z: 0 };
    }

    // Tentacles: per-column phase offset
    const tentaclePhase = col * 0.6;
    const amplitude = (relRow - 0.4) * 1.5; // stronger toward tips
    const wave = Math.sin(t * 2.5 + tentaclePhase) * 0.4 * amplitude;
    return { x: Math.sin(t * 1.5 + tentaclePhase * 1.3) * 0.15 * amplitude, y: wave, z: 0 };
  }

  /**
   * Manta Ray glide: wing tips oscillate up/down.
   */
  _glideAnimation(t, row, col, halfSize, speed) {
    const relCol = Math.abs(col - halfSize) / halfSize; // 0 center, 1 edge
    const freq = 1.2 + speed * 0.5;
    // Wing tips move more
    const amplitude = relCol * relCol * 0.6;
    const dy = Math.sin(t * freq) * amplitude;
    return { x: 0, y: dy, z: 0 };
  }

  /**
   * Sea Turtle paddle: flipper regions cycle through stroke pattern.
   */
  _paddleAnimation(t, row, col, halfSize, speed) {
    const relCol = Math.abs(col - halfSize) / halfSize;
    const relRow = row / (halfSize * 2);

    // Flippers are at corners
    if (relCol < 0.5) return { x: 0, y: 0, z: 0 }; // body center = no motion

    // Paddle stroke: alternating front/back flippers
    const isFront = relRow < 0.5;
    const phase = isFront ? 0 : Math.PI;
    const stroke = Math.sin(t * 2.0 + phase) * 0.4 * relCol * (0.3 + speed);
    const side = col > halfSize ? 1 : -1;
    return { x: stroke * side * 0.3, y: stroke, z: 0 };
  }
}

/**
 * Maximum concurrently voxel-animated creatures for performance.
 * Only applies to voxel (CPU InstancedMesh) mode.
 */
export const MAX_ANIMATED_CREATURES = 8;

/**
 * GPU Sprite Mesh Animator — updates shader uniforms per frame.
 * Zero CPU per-vertex cost. No creature cap (GPU-driven).
 *
 * Used with createSpriteMeshAnimated() from sprite-mesh.js.
 */
export class SpriteMeshAnimator {
  /**
   * @param {THREE.Group} group - Creature's mesh group
   * @param {object} animUniforms - { uTime, uPhase, uSpeed } uniform refs
   */
  constructor(group, animUniforms) {
    this._group = group;
    this._uniforms = animUniforms;
  }

  /**
   * Update animation uniforms. Call each frame.
   * @param {number} elapsed - Total elapsed time
   * @param {number} dt - Delta time (unused, GPU handles interpolation)
   * @param {number} speed - Creature's current speed (0-1 normalized)
   * @param {THREE.Vector3|null} cameraPos - For LOD (static material beyond 15 units)
   */
  update(elapsed, dt, speed = 0.5, cameraPos = null) {
    // LOD: zero speed disables animation in shader (no displacement)
    if (cameraPos) {
      const dist = this._group.position.distanceTo(cameraPos);
      if (dist > 15) {
        this._uniforms.uSpeed.value = 0;
        return;
      }
    }

    this._uniforms.uTime.value = elapsed;
    this._uniforms.uSpeed.value = Math.min(1, speed);
  }
}

/** Maximum concurrently animated sprite-mesh creatures — effectively unlimited */
export const MAX_SPRITE_ANIMATED = 50;
