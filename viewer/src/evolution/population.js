/**
 * NEAT Population — speciation, selection, reproduction.
 */

import { Genome } from './neat.js';

// Compatibility distance coefficients
const C1 = 1.0;  // excess
const C2 = 1.0;  // disjoint
const C3 = 0.4;  // avg weight diff
const COMPAT_THRESHOLD = 3.0;
const ELITISM_PER_SPECIES = 1;
const TOURNAMENT_SIZE = 3;

export class Population {
  constructor(size, inputCount, outputCount) {
    this.size = size;
    this.inputCount = inputCount;
    this.outputCount = outputCount;
    this.genomes = [];
    this.species = [];
    this.bestGenome = null;
    this.bestFitness = -Infinity;
    this._fitnessMap = new Map();

    for (let i = 0; i < size; i++) {
      const g = new Genome(inputCount, outputCount);
      g.mutate();
      this.genomes.push(g);
    }
  }

  /**
   * Evaluate all genomes with the given fitness function.
   */
  evaluate(fitnessFn) {
    this._fitnessMap.clear();
    for (const g of this.genomes) {
      const f = fitnessFn(g);
      this._fitnessMap.set(g, f);
      if (f > this.bestFitness) {
        this.bestFitness = f;
        this.bestGenome = g.clone();
      }
    }
  }

  /**
   * Evolve one generation: speciate, select, reproduce.
   */
  evolve() {
    this._speciate();
    this._adjustFitness();
    const nextGen = this._reproduce();
    this.genomes = nextGen;
  }

  /**
   * Group genomes into species by compatibility distance.
   */
  _speciate() {
    // Clear species member lists but keep representatives
    const reps = this.species.map(s => s.representative);
    this.species = [];

    for (const genome of this.genomes) {
      let placed = false;
      for (const sp of this.species) {
        if (compatibilityDistance(genome, sp.representative) < COMPAT_THRESHOLD) {
          sp.genomes.push(genome);
          placed = true;
          break;
        }
      }
      if (!placed) {
        // Try existing representatives
        let matchedRep = false;
        for (const rep of reps) {
          if (compatibilityDistance(genome, rep) < COMPAT_THRESHOLD) {
            const sp = { genomes: [genome], representative: rep, bestFitness: -Infinity };
            this.species.push(sp);
            matchedRep = true;
            break;
          }
        }
        if (!matchedRep) {
          this.species.push({
            genomes: [genome],
            representative: genome,
            bestFitness: -Infinity,
          });
        }
      }
    }

    // Remove empty species
    this.species = this.species.filter(s => s.genomes.length > 0);

    // Update representatives
    for (const sp of this.species) {
      sp.representative = sp.genomes[Math.floor(Math.random() * sp.genomes.length)];
      // Track best fitness in species
      for (const g of sp.genomes) {
        const f = this._fitnessMap.get(g) || 0;
        if (f > sp.bestFitness) sp.bestFitness = f;
      }
    }

    // Ensure at least one species
    if (this.species.length === 0 && this.genomes.length > 0) {
      this.species.push({
        genomes: [...this.genomes],
        representative: this.genomes[0],
        bestFitness: 0,
      });
    }
  }

  /**
   * Adjusted fitness: divide by species size to prevent large species from dominating.
   */
  _adjustFitness() {
    for (const sp of this.species) {
      for (const g of sp.genomes) {
        const raw = this._fitnessMap.get(g) || 0;
        this._fitnessMap.set(g, raw / sp.genomes.length);
      }
    }
  }

  /**
   * Reproduce: species-proportional offspring, tournament selection, crossover + mutation.
   */
  _reproduce() {
    const nextGen = [];

    // Calculate total adjusted fitness
    let totalFitness = 0;
    for (const sp of this.species) {
      let spTotal = 0;
      for (const g of sp.genomes) {
        spTotal += Math.max(0, this._fitnessMap.get(g) || 0);
      }
      sp._totalAdjFitness = spTotal;
      totalFitness += spTotal;
    }

    // Fallback: if all fitness is 0 or negative, distribute evenly
    if (totalFitness <= 0) {
      totalFitness = this.species.length;
      for (const sp of this.species) sp._totalAdjFitness = 1;
    }

    for (const sp of this.species) {
      // Elitism: keep best genome unchanged
      if (sp.genomes.length >= ELITISM_PER_SPECIES) {
        let best = sp.genomes[0];
        let bestF = this._fitnessMap.get(best) || 0;
        for (const g of sp.genomes) {
          const f = this._fitnessMap.get(g) || 0;
          if (f > bestF) { best = g; bestF = f; }
        }
        nextGen.push(best.clone());
      }

      // Number of offspring proportional to species fitness
      const nOffspring = Math.max(0,
        Math.round((sp._totalAdjFitness / totalFitness) * this.size) - ELITISM_PER_SPECIES
      );

      for (let i = 0; i < nOffspring; i++) {
        if (sp.genomes.length === 1) {
          const child = sp.genomes[0].clone();
          child.mutate();
          nextGen.push(child);
        } else {
          const p1 = this._tournamentSelect(sp.genomes);
          const p2 = this._tournamentSelect(sp.genomes);
          const f1 = this._fitnessMap.get(p1) || 0;
          const f2 = this._fitnessMap.get(p2) || 0;

          let child;
          if (f1 >= f2) {
            child = p1.crossover(p2);
          } else {
            child = p2.crossover(p1);
          }
          child.mutate();
          nextGen.push(child);
        }
      }
    }

    // Fill up to population size if rounding caused shortfall
    while (nextGen.length < this.size) {
      const sp = this.species[Math.floor(Math.random() * this.species.length)];
      const parent = sp.genomes[Math.floor(Math.random() * sp.genomes.length)];
      const child = parent.clone();
      child.mutate();
      nextGen.push(child);
    }

    // Trim to exact size
    return nextGen.slice(0, this.size);
  }

  _tournamentSelect(pool) {
    let best = pool[Math.floor(Math.random() * pool.length)];
    let bestF = this._fitnessMap.get(best) || 0;
    for (let i = 1; i < TOURNAMENT_SIZE; i++) {
      const candidate = pool[Math.floor(Math.random() * pool.length)];
      const f = this._fitnessMap.get(candidate) || 0;
      if (f > bestF) { best = candidate; bestF = f; }
    }
    return best;
  }
}

/**
 * Compatibility distance between two genomes.
 */
function compatibilityDistance(g1, g2) {
  const conns1 = new Map();
  for (const c of g1.connections) conns1.set(c.innovation, c);
  const conns2 = new Map();
  for (const c of g2.connections) conns2.set(c.innovation, c);

  const max1 = g1.connections.length > 0 ? Math.max(...g1.connections.map(c => c.innovation)) : 0;
  const max2 = g2.connections.length > 0 ? Math.max(...g2.connections.map(c => c.innovation)) : 0;
  const maxInnovation = Math.min(max1, max2);

  let excess = 0;
  let disjoint = 0;
  let weightDiffSum = 0;
  let matching = 0;

  const allInnovations = new Set([...conns1.keys(), ...conns2.keys()]);
  for (const innov of allInnovations) {
    const c1 = conns1.get(innov);
    const c2 = conns2.get(innov);

    if (c1 && c2) {
      weightDiffSum += Math.abs(c1.weight - c2.weight);
      matching++;
    } else if (innov > maxInnovation) {
      excess++;
    } else {
      disjoint++;
    }
  }

  const N = Math.max(g1.connections.length, g2.connections.length, 1);
  const avgWeightDiff = matching > 0 ? weightDiffSum / matching : 0;

  return (C1 * excess / N) + (C2 * disjoint / N) + (C3 * avgWeightDiff);
}
