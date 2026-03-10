/**
 * Trait system — heritable phenotypic traits that affect behavior, appearance, and fitness.
 *
 * Traits:
 *   speed       (0-1) — maxSpeed multiplier, horizontal sprite stretch
 *   camouflage  (0-1) — predator detection reduction, palette shift to substrate
 *   size        (0-1) — mass + collision radius, visual scale 0.7x-1.5x
 *   pattern     (0-1) — derived from sprite color complexity
 *
 * Inheritance: offspring = midpoint(parentA, parentB) + gaussian(sigma=0.05)
 */

let _nextCreatureId = 0;

/** Generate a gaussian random number (Box-Muller transform) */
function gaussianRandom(sigma = 1.0) {
  const u1 = Math.random();
  const u2 = Math.random();
  return sigma * Math.sqrt(-2 * Math.log(u1 || 1e-10)) * Math.cos(2 * Math.PI * u2);
}

/** Clamp value to [0, 1] */
function clamp01(v) { return Math.max(0, Math.min(1, v)); }

/**
 * Default trait ranges per category.
 * Each value is [min, max] — random initial traits are drawn from this range.
 */
const CATEGORY_TRAIT_DEFAULTS = {
  Coral:        { speed: [0, 0],      camouflage: [0.3, 0.7], size: [0.3, 0.7], pattern: [0.2, 0.8] },
  Fish:         { speed: [0.3, 0.8],  camouflage: [0.1, 0.5], size: [0.2, 0.6], pattern: [0.3, 0.7] },
  Invertebrate: { speed: [0.05, 0.3], camouflage: [0.4, 0.8], size: [0.3, 0.7], pattern: [0.2, 0.5] },
  Predator:     { speed: [0.5, 1.0],  camouflage: [0.0, 0.3], size: [0.5, 0.9], pattern: [0.3, 0.6] },
};

/**
 * Create a random trait set for a given category.
 */
export function createRandomTraits(category) {
  const defaults = CATEGORY_TRAIT_DEFAULTS[category] || CATEGORY_TRAIT_DEFAULTS.Fish;
  const rand = (range) => range[0] + Math.random() * (range[1] - range[0]);
  return {
    speed: rand(defaults.speed),
    camouflage: rand(defaults.camouflage),
    size: rand(defaults.size),
    pattern: rand(defaults.pattern),
  };
}

/**
 * Breed two trait sets — midpoint + gaussian mutation.
 * @param {object} traitsA - parent A traits
 * @param {object} traitsB - parent B traits
 * @param {number} sigma - mutation standard deviation (default 0.05)
 * @returns {object} offspring traits
 */
export function breedTraits(traitsA, traitsB, sigma = 0.05) {
  return {
    speed:      clamp01((traitsA.speed + traitsB.speed) / 2 + gaussianRandom(sigma)),
    camouflage: clamp01((traitsA.camouflage + traitsB.camouflage) / 2 + gaussianRandom(sigma)),
    size:       clamp01((traitsA.size + traitsB.size) / 2 + gaussianRandom(sigma)),
    pattern:    clamp01((traitsA.pattern + traitsB.pattern) / 2 + gaussianRandom(sigma)),
  };
}

/**
 * Compute the "pattern" trait from a sprite's color complexity.
 * Counts unique non-transparent palette indices; more colors = higher pattern.
 * @param {Uint8Array} spritePixels - 256-element flat pixel array
 * @returns {number} pattern value 0-1
 */
export function computePatternFromSprite(spritePixels) {
  if (!spritePixels) return 0.5;
  const colors = new Set();
  for (let i = 0; i < spritePixels.length; i++) {
    if (spritePixels[i] !== 0) colors.add(spritePixels[i]);
  }
  // Normalize: 1 color = 0, 20+ colors = 1
  return clamp01((colors.size - 1) / 19);
}

/**
 * Create a full creature record with traits and lineage tracking.
 */
export function createCreatureRecord(category, traits, parentIds = []) {
  return {
    id: _nextCreatureId++,
    category,
    traits: { ...traits },
    fitness: 0,
    generation: 0,
    parentIds: [...parentIds],
  };
}

/**
 * Apply traits to physics defaults for simulation.
 * Returns modified { maxSpeed, maxForce, mass, drag }.
 */
export function applyTraitsToPhysics(baseCategoryDefaults, traits) {
  // speed trait: 0.5x to 1.5x maxSpeed
  const speedMult = 0.5 + traits.speed * 1.0;
  // size trait: 0.7x to 1.5x mass
  const massMult = 0.7 + traits.size * 0.8;

  return {
    maxSpeed: baseCategoryDefaults.maxSpeed * speedMult,
    maxForce: baseCategoryDefaults.maxForce * (0.8 + traits.speed * 0.4),
    mass: baseCategoryDefaults.mass * massMult,
    drag: baseCategoryDefaults.drag,
  };
}

/**
 * Get visual scale from size trait: maps 0-1 to 0.7x-1.5x
 */
export function getScaleFromTrait(sizeTrait) {
  return 0.7 + sizeTrait * 0.8;
}

/**
 * Get horizontal stretch factor from speed trait: maps 0-1 to 1.0x-1.3x
 * Only applied when speed > 0.6
 */
export function getStretchFromSpeed(speedTrait) {
  if (speedTrait <= 0.6) return 1.0;
  return 1.0 + (speedTrait - 0.6) * 0.75; // max 1.3x at speed=1.0
}

/**
 * Substrate colors for camouflage blending (sandy/rocky seabed tones).
 */
export const SUBSTRATE_COLORS = [
  '#8B7D6B', // sandy
  '#A0926B', // light sand
  '#6B5D4B', // dark rock
  '#7A6F5A', // mid sand
  '#9B8D7B', // pale sand
];

/**
 * Tournament selection from an array of { record, ... } objects.
 * Picks `tournamentSize` random candidates, returns the one with highest fitness.
 */
export function tournamentSelect(records, tournamentSize = 3) {
  let best = records[Math.floor(Math.random() * records.length)];
  for (let i = 1; i < tournamentSize; i++) {
    const candidate = records[Math.floor(Math.random() * records.length)];
    if (candidate.fitness > best.fitness) best = candidate;
  }
  return best;
}
