/**
 * Coral Growth System — Progressive voxel reveal for hard coral.
 *
 * Coral doesn't sway or animate cyclically. Instead it grows progressively
 * from its core outward, mimicking real coral growth over 60-120 seconds.
 *
 * Uses the growth-ordered voxel data from extrudeSpriteWithGrowthOrder():
 *   - Voxels sorted by edge distance (interior first, edges last)
 *   - Starts showing only core 30%, reveals outward in stages
 *   - Uses InstancedMesh.count to control visible voxels
 */

export class CoralGrowthController {
  /**
   * @param {THREE.Group} group - The coral's voxel group
   * @param {object} growthData - From extrudeSpriteWithGrowthOrder()
   * @param {number} growthData.totalVoxels
   * @param {number} growthData.coreCount
   * @param {number[]} growthData.growthStages - cumulative voxel counts per stage
   * @param {number} [growthDuration=90] - Seconds to fully grow (randomized ±30%)
   */
  constructor(group, growthData, growthDuration = 90) {
    this._group = group;
    this._totalVoxels = growthData.totalVoxels;
    this._coreCount = growthData.coreCount;
    this._growthStages = growthData.growthStages;

    // Randomize growth duration (0.7x to 1.3x)
    this._duration = growthDuration * (0.7 + Math.random() * 0.6);
    this._elapsed = 0;
    this._progress = 0; // 0 to 1
    this._fullyGrown = false;

    // Start with core voxels visible
    this._setVisibleCount(this._coreCount);
  }

  /** Current growth progress (0 = core only, 1 = fully grown) */
  get progress() { return this._progress; }
  get isFullyGrown() { return this._fullyGrown; }

  /**
   * Update growth state. Call each frame.
   * @param {number} dt - Delta time in seconds
   */
  update(dt) {
    if (this._fullyGrown) return;

    this._elapsed += dt;
    this._progress = Math.min(1, this._elapsed / this._duration);

    // Map progress to voxel count
    const targetCount = Math.floor(
      this._coreCount + (this._totalVoxels - this._coreCount) * this._progress
    );

    this._setVisibleCount(targetCount);

    if (this._progress >= 1) {
      this._fullyGrown = true;
      this._setVisibleCount(this._totalVoxels);
    }
  }

  /**
   * Set visible voxel count across all InstancedMesh children.
   * Distributes count proportionally across color groups.
   */
  _setVisibleCount(count) {
    const ratio = count / Math.max(this._totalVoxels, 1);

    for (const child of this._group.children) {
      if (child.isInstancedMesh) {
        // Each mesh has its full instance count as .count
        // We reveal proportionally
        const meshTotal = child.instanceMatrix.count;
        child.count = Math.max(1, Math.floor(meshTotal * ratio));
        child.instanceMatrix.needsUpdate = true;
      }
    }
  }

  /** Force fully grown immediately */
  forceFullGrowth() {
    this._progress = 1;
    this._fullyGrown = true;
    this._setVisibleCount(this._totalVoxels);
  }
}

/**
 * Coral Growth Controller for sprite mesh mode.
 *
 * Uses a uGrowthProgress uniform to control fragment shader discard
 * based on edge-distance attribute. Vertices with aEdgeDist > uGrowthProgress
 * are discarded, revealing the coral from interior outward.
 */
export class SpriteMeshGrowthController {
  /**
   * @param {THREE.Group} group - The coral's mesh group
   * @param {object} growthUniforms - { uGrowthProgress: { value: number } }
   * @param {number} [growthDuration=90] - Seconds to fully grow (randomized +/-30%)
   */
  constructor(group, growthUniforms, growthDuration = 90) {
    this._group = group;
    this._growthUniforms = growthUniforms;

    // Randomize growth duration (0.7x to 1.3x)
    this._duration = growthDuration * (0.7 + Math.random() * 0.6);
    this._elapsed = 0;
    this._progress = 0;
    this._fullyGrown = false;

    // Start at 30% (core visible)
    this._growthUniforms.uGrowthProgress.value = 0.3;
  }

  get progress() { return this._progress; }
  get isFullyGrown() { return this._fullyGrown; }

  /**
   * Update growth state. Call each frame.
   * @param {number} dt - Delta time in seconds
   */
  update(dt) {
    if (this._fullyGrown) return;

    this._elapsed += dt;
    this._progress = Math.min(1, this._elapsed / this._duration);

    // Map progress 0-1 to uniform 0.3-1.0 (core starts visible at 0.3)
    this._growthUniforms.uGrowthProgress.value = 0.3 + this._progress * 0.7;

    if (this._progress >= 1) {
      this._fullyGrown = true;
      this._growthUniforms.uGrowthProgress.value = 1.0;
    }
  }

  /** Force fully grown immediately */
  forceFullGrowth() {
    this._progress = 1;
    this._fullyGrown = true;
    this._growthUniforms.uGrowthProgress.value = 1.0;
  }
}
