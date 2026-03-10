/**
 * Live NEAT evolution runner — activated by ?evolve=true
 * Runs evolution in the background while the 3D viewer stays active.
 * Every few generations, pushes the best genome to live creatures
 * so you can watch behaviors improve in real-time.
 */

import { Genome, resetInnovations } from './neat.js';
import { Population } from './population.js';
import { SpriteEvolver } from './sprite-evolver.js';
import { rebuildCreatureMesh } from '../voxel-extruder.js';
import { SPRITE_SIZE, NUM_PIXELS } from '../constants.js';
import { shadeSprite, getOrBuildRamps } from '../sprite-shader.js';

// ─── Inline terrain height (matches seabed.js) ───

function terrainHeight(x, z) {
  return (
    Math.sin(x * 0.04) * Math.cos(z * 0.03) * 2.0 +
    Math.sin(x * 0.09 + 1.3) * Math.cos(z * 0.07 + 0.7) * 0.8
  );
}

// ─── Constants ───

const INPUT_COUNT = 10;
const OUTPUT_COUNT = 5;
const SIM_DURATION = 30;   // seconds
const SIM_HZ = 20;         // steps per second
const SIM_STEPS = SIM_DURATION * SIM_HZ;
const DT = 1 / SIM_HZ;
const PUSH_EVERY = 1;      // push best genome to live creatures every generation
const SPRITE_BREED_EVERY = 15; // breed a sprite every N generations

const CATEGORIES = ['ReefFish', 'Grazer', 'Jellyfish', 'Cryptic', 'Pelagic'];

const CATEGORY_DEFAULTS = {
  ReefFish:  { maxSpeed: 3.0, maxForce: 0.6, mass: 1.0, drag: 0.3 },
  Grazer:    { maxSpeed: 0.5, maxForce: 0.2, mass: 2.0, drag: 0.6 },
  Jellyfish: { maxSpeed: 0.5, maxForce: 0.12, mass: 0.5, drag: 1.2 },
  Cryptic:   { maxSpeed: 1.5, maxForce: 0.5, mass: 2.0, drag: 0.3 },
  Pelagic:   { maxSpeed: 0.3, maxForce: 0.06, mass: 3.0, drag: 1.8 },
};

// ─── Headless simulation agent ───

class SimAgent {
  constructor(x, y, z, homeX, homeZ, defaults) {
    this.x = x; this.y = y; this.z = z;
    this.vx = 0; this.vy = 0; this.vz = 0;
    this.homeX = homeX; this.homeZ = homeZ;
    this.maxSpeed = defaults.maxSpeed;
    this.baseMaxSpeed = defaults.maxSpeed;
    this.maxForce = defaults.maxForce;
    this.mass = defaults.mass;
    this.drag = defaults.drag;
    this.phase = Math.random() * Math.PI * 2;
    this.headingHistory = [];
    this.speedHistory = [];
    this.yHistory = [];
  }
}

// ─── Scripted player — circles with periodic approach/retreat ───

function playerPosition(t) {
  const baseRadius = 20;
  const breathRadius = 12;
  const breathCycle = 15;
  const breathPhase = Math.sin(t * Math.PI * 2 / breathCycle);
  const r = baseRadius + breathPhase * (baseRadius - breathRadius);
  const angle = t * 0.3;
  return {
    x: Math.cos(angle) * r,
    z: Math.sin(angle) * r,
    y: 12,
  };
}

// ─── Simulation core ───

function simulate(genome, category, agentCount = 5) {
  const defaults = CATEGORY_DEFAULTS[category];
  const agents = [];

  for (let i = 0; i < agentCount; i++) {
    const angle = (i / agentCount) * Math.PI * 2;
    const r = 3 + Math.random() * 5;
    const hx = Math.cos(angle) * 15;
    const hz = Math.sin(angle) * 15;
    const x = hx + (Math.random() - 0.5) * r;
    const z = hz + (Math.random() - 0.5) * r;
    const tY = terrainHeight(x, z);
    let y;
    switch (category) {
      case 'Grazer': y = tY + 0.3; break;
      case 'Jellyfish': y = tY + 15; break;
      case 'Pelagic': y = tY + 15; break;
      default: y = tY + 5; break;
    }
    agents.push(new SimAgent(x, y, z, hx, hz, defaults));
  }

  const inputs = new Float64Array(INPUT_COUNT);
  let elapsed = 0;

  for (let step = 0; step < SIM_STEPS; step++) {
    elapsed += DT;
    const player = playerPosition(elapsed);

    for (let ai = 0; ai < agents.length; ai++) {
      const a = agents[ai];

      let nearestDist = 10;
      for (let oi = 0; oi < agents.length; oi++) {
        if (oi === ai) continue;
        const o = agents[oi];
        const d = Math.sqrt((a.x - o.x) ** 2 + (a.z - o.z) ** 2);
        if (d < nearestDist) nearestDist = d;
      }

      const dx = player.x - a.x;
      const dz = player.z - a.z;
      const playerDist = Math.sqrt(dx * dx + dz * dz) || 0.001;
      const tY = terrainHeight(a.x, a.z);

      inputs[0] = Math.max(-1, Math.min(1, dx / playerDist));
      inputs[1] = Math.max(-1, Math.min(1, dz / playerDist));
      inputs[2] = Math.max(0, Math.min(1, 1 - playerDist / 50));
      inputs[3] = Math.max(-1, Math.min(1, (a.homeX - a.x) / 30));
      inputs[4] = Math.max(-1, Math.min(1, (a.homeZ - a.z) / 30));
      inputs[5] = Math.max(0, Math.min(1, (a.y - tY) / 30));
      inputs[6] = Math.max(-1, Math.min(1, a.vx / (a.baseMaxSpeed || 1)));
      inputs[7] = Math.max(-1, Math.min(1, a.vz / (a.baseMaxSpeed || 1)));
      inputs[8] = Math.min(1, nearestDist / 10);
      inputs[9] = Math.sin(elapsed * 0.5 + a.phase);

      const outputs = genome.activate(Array.from(inputs));

      const maxF = a.maxForce * 3;
      let fx = outputs[0] * maxF;
      let fy = outputs[2] * maxF * 0.67;
      let fz = outputs[1] * maxF;

      const speedMul = (outputs[3] + 1) * 0.5;
      a.maxSpeed = a.baseMaxSpeed * Math.max(0.1, speedMul);

      switch (category) {
        case 'Grazer': fy = 0; a.vy = 0; a.y = tY + 0.3; break;
        case 'Jellyfish': if (a.y < tY + 3) fy += 0.5; if (a.y > 28) fy -= 0.5; break;
        case 'ReefFish': if (a.y < tY + 1) fy += 2; if (a.y > 28) fy -= 2; break;
        case 'Cryptic': if (a.y < tY + 1) fy += 2; if (a.y > 27) fy -= 1; break;
        case 'Pelagic': if (a.y < tY + 2) fy += 1; if (a.y > 28) fy -= 1; break;
      }

      const fMag = Math.sqrt(fx * fx + fy * fy + fz * fz);
      const maxFTotal = a.maxForce * 3;
      if (fMag > maxFTotal) { const s = maxFTotal / fMag; fx *= s; fy *= s; fz *= s; }

      a.vx += fx * DT / a.mass; a.vy += fy * DT / a.mass; a.vz += fz * DT / a.mass;
      const vMag = Math.sqrt(a.vx * a.vx + a.vy * a.vy + a.vz * a.vz);
      if (vMag > a.maxSpeed) { const s = a.maxSpeed / vMag; a.vx *= s; a.vy *= s; a.vz *= s; }
      const dragFactor = 1 - a.drag * DT;
      a.vx *= dragFactor; a.vy *= dragFactor; a.vz *= dragFactor;
      a.x += a.vx * DT; a.y += a.vy * DT; a.z += a.vz * DT;

      if (step % 5 === 0) {
        a.headingHistory.push(Math.atan2(a.vx, a.vz));
        a.speedHistory.push(Math.sqrt(a.vx * a.vx + a.vz * a.vz));
        a.yHistory.push(a.y);
      }
    }
  }

  return { agents, elapsed };
}

// ═══════════════════════════════════════════════════════════
//  FITNESS FUNCTIONS
// ═══════════════════════════════════════════════════════════

function fitnessReefFish(genome) {
  const { agents } = simulate(genome, 'ReefFish', 5);
  let totalFitness = 0;
  for (const a of agents) {
    let score = 0;
    const avgSpeed = a.speedHistory.reduce((s, v) => s + v, 0) / a.speedHistory.length;
    score += Math.min(1, avgSpeed / 2) * 20;
    const earlySpeed = a.speedHistory.slice(0, 10).reduce((s, v) => s + v, 0) / 10;
    const lateSpeed = a.speedHistory.slice(-10).reduce((s, v) => s + v, 0) / 10;
    if (lateSpeed > earlySpeed * 0.5) score += 10;
    const finalDistHome = Math.sqrt((a.x - a.homeX) ** 2 + (a.z - a.homeZ) ** 2);
    if (finalDistHome < 30) score += 15; else score -= (finalDistHome - 30) * 0.5;
    let headingChanges = 0;
    for (let i = 1; i < a.headingHistory.length; i++) {
      let diff = Math.abs(a.headingHistory[i] - a.headingHistory[i - 1]);
      if (diff > Math.PI) diff = Math.PI * 2 - diff;
      if (diff > 0.1) headingChanges++;
    }
    score += Math.min(headingChanges * 0.2, 15);
    const tY = terrainHeight(a.x, a.z);
    if (a.y < tY) score -= 20; if (a.y > 29) score -= 10;
    score -= a.speedHistory.filter(s => s < 0.05).length * 0.3;
    totalFitness += score;
  }
  return totalFitness / agents.length;
}

function fitnessGrazer(genome) {
  const { agents } = simulate(genome, 'Grazer', 4);
  let totalFitness = 0;
  for (const a of agents) {
    let score = 0;
    const avgY = a.yHistory.reduce((s, v) => s + v, 0) / a.yHistory.length;
    const tY = terrainHeight(a.x, a.z);
    if (avgY < tY + 3) score += 15;
    const avgSpeed = a.speedHistory.reduce((s, v) => s + v, 0) / a.speedHistory.length;
    if (avgSpeed > 0.05 && avgSpeed < 0.4) score += 20;
    const midSpeed = a.speedHistory.slice(Math.floor(a.speedHistory.length * 0.3), Math.floor(a.speedHistory.length * 0.5));
    const midAvg = midSpeed.reduce((s, v) => s + v, 0) / (midSpeed.length || 1);
    const earlyAvg = a.speedHistory.slice(0, 10).reduce((s, v) => s + v, 0) / 10;
    if (midAvg < earlyAvg * 0.5) score += 15;
    const lateSpeed = a.speedHistory.slice(-20).reduce((s, v) => s + v, 0) / 20;
    if (lateSpeed > 0.05) score += 10;
    const distHome = Math.sqrt((a.x - a.homeX) ** 2 + (a.z - a.homeZ) ** 2);
    if (distHome < 15) score += 10; else score -= (distHome - 15) * 0.5;
    if (a.speedHistory.filter(s => s < 0.01).length > a.speedHistory.length * 0.7) score -= 10;
    totalFitness += score;
  }
  return totalFitness / agents.length;
}

function fitnessJellyfish(genome) {
  const { agents } = simulate(genome, 'Jellyfish', 4);
  let totalFitness = 0;
  for (const a of agents) {
    let score = 0;
    let peaks = 0;
    for (let i = 2; i < a.speedHistory.length - 2; i++) {
      if (a.speedHistory[i] > a.speedHistory[i - 1] && a.speedHistory[i] > a.speedHistory[i + 1] &&
          a.speedHistory[i] > a.speedHistory[i - 2] && a.speedHistory[i] > 0.05) peaks++;
    }
    score += Math.min(peaks * 2, 20);
    const avgSpeed = a.speedHistory.reduce((s, v) => s + v, 0) / a.speedHistory.length;
    if (avgSpeed > 0.02 && avgSpeed < 0.4) score += 15;
    const tY = terrainHeight(a.x, a.z);
    const avgHeight = a.yHistory.reduce((s, v) => s + v, 0) / a.yHistory.length - tY;
    if (avgHeight > 8 && avgHeight < 25) score += 15; else score -= Math.abs(avgHeight - 16) * 0.5;
    let jitter = 0;
    for (let i = 2; i < a.speedHistory.length; i++) {
      jitter += Math.abs(Math.abs(a.speedHistory[i] - a.speedHistory[i - 1]) - Math.abs(a.speedHistory[i - 1] - a.speedHistory[i - 2]));
    }
    score -= Math.min(jitter * 0.5, 10);
    const distHome = Math.sqrt((a.x - a.homeX) ** 2 + (a.z - a.homeZ) ** 2);
    if (distHome < 20) score += 10; else score -= (distHome - 20) * 0.3;
    totalFitness += score;
  }
  return totalFitness / agents.length;
}

function fitnessCryptic(genome) {
  const { agents } = simulate(genome, 'Cryptic', 3);
  let totalFitness = 0;
  for (const a of agents) {
    let score = 0;
    const avgSpeed = a.speedHistory.reduce((s, v) => s + v, 0) / a.speedHistory.length;
    if (avgSpeed > 0.1 && avgSpeed < 1.0) score += 15;
    if (Math.max(...a.speedHistory) > 1.0) score += 10;
    const speedVar = a.speedHistory.reduce((s, v) => s + (v - avgSpeed) ** 2, 0) / a.speedHistory.length;
    score += Math.min(speedVar * 20, 15);
    const distHome = Math.sqrt((a.x - a.homeX) ** 2 + (a.z - a.homeZ) ** 2);
    if (distHome < 25) score += 10; else score -= (distHome - 25) * 0.5;
    let headingChanges = 0;
    for (let i = 1; i < a.headingHistory.length; i++) {
      let diff = Math.abs(a.headingHistory[i] - a.headingHistory[i - 1]);
      if (diff > Math.PI) diff = Math.PI * 2 - diff;
      if (diff > 0.15) headingChanges++;
    }
    score += Math.min(headingChanges * 0.3, 10);
    if (a.y < terrainHeight(a.x, a.z)) score -= 20;
    totalFitness += score;
  }
  return totalFitness / agents.length;
}

function fitnessPelagic(genome) {
  const { agents } = simulate(genome, 'Pelagic', 3);
  let totalFitness = 0;
  for (const a of agents) {
    let score = 0;
    const avgSpeed = a.speedHistory.reduce((s, v) => s + v, 0) / a.speedHistory.length;
    if (avgSpeed > 0.05 && avgSpeed < 0.25) score += 20;
    const finalDist = Math.sqrt(a.x ** 2 + a.z ** 2);
    if (finalDist > 15 && finalDist < 40) score += 15;
    const tY = terrainHeight(a.x, a.z);
    const avgHeight = a.yHistory.reduce((s, v) => s + v, 0) / a.yHistory.length - tY;
    if (avgHeight > 10 && avgHeight < 20) score += 15; else score -= Math.abs(avgHeight - 15) * 0.3;
    let sharpTurns = 0, gentleTurns = 0;
    for (let i = 1; i < a.headingHistory.length; i++) {
      let diff = Math.abs(a.headingHistory[i] - a.headingHistory[i - 1]);
      if (diff > Math.PI) diff = Math.PI * 2 - diff;
      if (diff > 0.5) sharpTurns++;
      if (diff > 0.02 && diff < 0.4) gentleTurns++;
    }
    score -= sharpTurns * 0.5;
    score += Math.min(gentleTurns * 0.2, 10);
    score -= a.speedHistory.filter(s => s < 0.01).length * 0.3;
    totalFitness += score;
  }
  return totalFitness / agents.length;
}

const FITNESS_FUNCTIONS = {
  ReefFish: fitnessReefFish,
  Grazer: fitnessGrazer,
  Jellyfish: fitnessJellyfish,
  Cryptic: fitnessCryptic,
  Pelagic: fitnessPelagic,
};

// ═══════════════════════════════════════════════════════════
//  LIVE EVOLUTION OVERLAY
// ═══════════════════════════════════════════════════════════

/**
 * Create the evolution HUD overlay — sits on top of the 3D viewer.
 * Called from main.js which passes the behaviorSystem for live genome push.
 */
export function createEvolveOverlay(behaviorSystem) {
  // ─── Initialize sprite evolver (loads ONNX model in background) ───
  const spriteEvolver = new SpriteEvolver();
  let spriteEvolveEnabled = true;
  let spritesBred = 0;
  let spriteBreedingInProgress = false;

  const panel = document.createElement('div');
  panel.id = 'evolve-panel';
  panel.innerHTML = `
    <style>
      #evolve-panel {
        position: fixed; top: 10px; right: 10px; z-index: 600;
        background: rgba(5, 10, 20, 0.88); border: 1px solid #00ff8855;
        border-radius: 8px; padding: 14px 18px; width: 320px;
        font-family: 'Courier New', monospace; font-size: 12px; color: #b0ffcc;
        pointer-events: auto; user-select: none;
        backdrop-filter: blur(6px);
      }
      #evolve-panel h3 { margin: 0 0 8px; color: #00ccff; font-size: 13px; }
      #evolve-panel .evo-row { display: flex; justify-content: space-between; margin: 2px 0; }
      #evolve-panel .evo-label { color: #88aabb; }
      #evolve-panel .evo-val { color: #00ff88; font-weight: bold; }
      #evolve-panel select, #evolve-panel button {
        background: #0d1a2a; color: #00ff88; border: 1px solid #00ff8855;
        padding: 4px 8px; font-family: inherit; font-size: 11px; cursor: pointer;
        border-radius: 3px;
      }
      #evolve-panel button:hover { background: #1a2e3e; }
      #evolve-panel button:disabled { opacity: 0.4; cursor: default; }
      #evolve-bar-bg {
        background: #0d1a2a; border: 1px solid #00ff8844; height: 16px;
        border-radius: 3px; margin: 8px 0; position: relative; overflow: hidden;
      }
      #evolve-bar { background: linear-gradient(90deg, #00ff88, #00ccff);
        height: 100%; width: 0%; transition: width 0.15s; }
      #evolve-bar-text { position: absolute; top: 1px; left: 6px;
        color: #000; font-size: 10px; font-weight: bold; mix-blend-mode: difference; }
      #evolve-log { max-height: 80px; overflow-y: auto; font-size: 10px;
        color: #6699aa; margin-top: 6px; line-height: 1.4; }
      #evolve-log .highlight { color: #00ff88; font-weight: bold; }
      .evo-controls { display: flex; gap: 6px; align-items: center; margin: 6px 0; flex-wrap: wrap; }
      .evo-category-dots { display: flex; gap: 4px; margin-top: 6px; }
      .evo-dot { width: 8px; height: 8px; border-radius: 50%; background: #1a2e3e;
        border: 1px solid #00ff8844; }
      .evo-dot.done { background: #00ff88; }
      .evo-dot.active { background: #00ccff; animation: pulse 0.6s infinite alternate; }
      @keyframes pulse { from { opacity: 0.6; } to { opacity: 1; } }
      #sprite-evo-section { margin-top: 8px; border-top: 1px solid #00ff8822; padding-top: 6px; }
      #sprite-preview { image-rendering: pixelated; border: 1px solid #00ff8844; }
      .evo-sprite-row { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
    </style>
    <h3>NEAT Evolution</h3>
    <div class="evo-controls">
      <select id="evo-cat">${CATEGORIES.map(c => `<option value="${c}">${c}</option>`).join('')}</select>
      <button id="evo-start">Evolve</button>
      <button id="evo-all">All</button>
      <button id="evo-download" style="display:none;">Save</button>
    </div>
    <div class="evo-category-dots" id="evo-dots">
      ${CATEGORIES.map(c => `<span class="evo-dot" data-cat="${c}" title="${c}"></span>`).join('')}
    </div>
    <div id="evolve-bar-bg">
      <div id="evolve-bar"></div>
      <span id="evolve-bar-text"></span>
    </div>
    <div class="evo-row"><span class="evo-label">Category</span><span class="evo-val" id="evo-s-cat">—</span></div>
    <div class="evo-row"><span class="evo-label">Generation</span><span class="evo-val" id="evo-s-gen">—</span></div>
    <div class="evo-row"><span class="evo-label">Species</span><span class="evo-val" id="evo-s-spc">—</span></div>
    <div class="evo-row"><span class="evo-label">Best Fitness</span><span class="evo-val" id="evo-s-fit">—</span></div>
    <div class="evo-row"><span class="evo-label">Nodes / Conns</span><span class="evo-val" id="evo-s-topo">—</span></div>
    <div id="sprite-evo-section">
      <div class="evo-row">
        <span class="evo-label">Sprite Evolution</span>
        <span class="evo-val" id="evo-sprite-status">Loading model...</span>
      </div>
      <div class="evo-sprite-row">
        <canvas id="sprite-preview" width="64" height="64"></canvas>
        <div>
          <div class="evo-row"><span class="evo-label">Bred</span><span class="evo-val" id="evo-sprites-bred">0</span></div>
          <div class="evo-row"><span class="evo-label">Backend</span><span class="evo-val" id="evo-sprite-backend">—</span></div>
        </div>
      </div>
    </div>
    <div id="evolve-log"></div>
  `;
  document.body.appendChild(panel);

  // Start loading the ONNX model in background
  spriteEvolver.init().then(() => {
    document.getElementById('evo-sprite-status').textContent = 'ON';
    document.getElementById('evo-sprite-backend').textContent = spriteEvolver.getBackend();
  }).catch(() => {
    document.getElementById('evo-sprite-status').textContent = 'Failed';
    spriteEvolveEnabled = false;
  });

  const allResults = {};
  let running = false;

  const startBtn = document.getElementById('evo-start');
  const allBtn = document.getElementById('evo-all');
  const downloadBtn = document.getElementById('evo-download');

  startBtn.addEventListener('click', () => {
    if (running) return;
    const cat = document.getElementById('evo-cat').value;
    runCategory(cat, 150, 200, behaviorSystem, allResults);
  });

  allBtn.addEventListener('click', () => {
    if (running) return;
    runAllCategories(150, 200, behaviorSystem, allResults);
  });

  downloadBtn.addEventListener('click', () => downloadPresets(allResults));

  async function runCategory(category, popSize, maxGens, behaviorSys, results) {
    running = true;
    startBtn.disabled = true;
    allBtn.disabled = true;

    // Set dot active
    const dot = document.querySelector(`.evo-dot[data-cat="${category}"]`);
    if (dot) dot.className = 'evo-dot active';

    const fitnessFn = FITNESS_FUNCTIONS[category];
    resetInnovations();
    const pop = new Population(popSize, INPUT_COUNT, OUTPUT_COUNT);

    const logEl = document.getElementById('evolve-log');
    let bestEver = -Infinity;
    let bestGenome = null;
    let prevBest = -Infinity;

    for (let gen = 0; gen < maxGens; gen++) {
      pop.evaluate((genome) => fitnessFn(genome));

      if (pop.bestFitness > bestEver) {
        bestEver = pop.bestFitness;
        bestGenome = pop.bestGenome;
      }

      // Push best genome to live creatures — you see behavior change in real-time
      const improved = pop.bestFitness > prevBest;
      if (bestGenome && (gen + 1) % PUSH_EVERY === 0) {
        behaviorSys.setGenomeForCategory(category, [bestGenome]);
      }
      prevBest = pop.bestFitness;

      // ── Sprite breeding: every N generations, breed one creature's appearance ──
      if (spriteEvolveEnabled && spriteEvolver.isReady() &&
          (gen + 1) % SPRITE_BREED_EVERY === 0 && !spriteBreedingInProgress) {
        spriteBreedingInProgress = true;
        breedOneCreature(category, behaviorSys).then(() => {
          spriteBreedingInProgress = false;
        }).catch(() => {
          spriteBreedingInProgress = false;
        });
      }

      // Update HUD
      const pct = ((gen + 1) / maxGens * 100).toFixed(1);
      const bar = document.getElementById('evolve-bar');
      bar.style.width = `${pct}%`;
      // Flash the bar bright when fitness improves
      if (improved) {
        bar.style.background = 'linear-gradient(90deg, #66ffbb, #00ffff)';
        setTimeout(() => { bar.style.background = 'linear-gradient(90deg, #00ff88, #00ccff)'; }, 200);
      }
      document.getElementById('evolve-bar-text').textContent = `Gen ${gen + 1}`;
      document.getElementById('evo-s-cat').textContent = category;
      document.getElementById('evo-s-gen').textContent = `${gen + 1} / ${maxGens}`;
      document.getElementById('evo-s-spc').textContent = pop.species.length;
      document.getElementById('evo-s-fit').textContent = bestEver.toFixed(1);
      if (bestGenome) {
        const conns = bestGenome.connections.filter(c => c.enabled).length;
        document.getElementById('evo-s-topo').textContent = `${bestGenome.nodeCount} / ${conns}`;
      }

      if ((gen + 1) % 20 === 0) {
        logEl.innerHTML += `<div>Gen ${gen + 1}: fit=${pop.bestFitness.toFixed(1)} spc=${pop.species.length}</div>`;
        logEl.scrollTop = logEl.scrollHeight;
      }

      pop.evolve();

      // Yield every generation so 3D viewer stays smooth
      await new Promise(r => setTimeout(r, 0));
    }

    // Final push with top 5 genomes for variation
    const topGenomes = collectTopGenomes(pop, fitnessFn, 5);
    behaviorSys.setGenomeForCategory(category, topGenomes);
    results[category] = topGenomes.map(g => g.toJSON());

    logEl.innerHTML += `<div class="highlight">${category} done — fitness ${bestEver.toFixed(1)}</div>`;
    logEl.scrollTop = logEl.scrollHeight;

    if (dot) dot.className = 'evo-dot done';
    downloadBtn.style.display = 'inline-block';
    running = false;
    startBtn.disabled = false;
    allBtn.disabled = false;
  }

  async function runAllCategories(popSize, maxGens, behaviorSys, results) {
    running = true;
    startBtn.disabled = true;
    allBtn.disabled = true;

    for (const cat of CATEGORIES) {
      document.getElementById('evo-cat').value = cat;
      await runCategory(cat, popSize, maxGens, behaviorSys, results);
    }

    const logEl = document.getElementById('evolve-log');
    logEl.innerHTML += `<div class="highlight">ALL COMPLETE</div>`;

    running = false;
    startBtn.disabled = false;
    allBtn.disabled = false;
  }

  /**
   * Breed one creature's sprite: pick 2 parents from the category, breed, hot-swap mesh.
   */
  async function breedOneCreature(category, behaviorSys) {
    const agents = behaviorSys.getAgents().filter(
      a => a.category === category && a.spritePixels && a.palette
    );
    if (agents.length < 2) return;

    // Pick 2 random parents (fitter genomes tend to already be assigned to more agents)
    const idxA = Math.floor(Math.random() * agents.length);
    let idxB = Math.floor(Math.random() * (agents.length - 1));
    if (idxB >= idxA) idxB++;
    const parentA = agents[idxA];
    const parentB = agents[idxB];

    const catIdx = SpriteEvolver.categoryToIndex(category);

    try {
      const childPixels = await spriteEvolver.breedSprites(
        parentA.spritePixels, parentB.spritePixels,
        0, catIdx, 0.4, 0.5, 16
      );

      // Pick a random target creature in this category to receive the new sprite
      const target = agents[Math.floor(Math.random() * agents.length)];

      // Apply shading to bred sprite
      const ramps = getOrBuildRamps(target.palette);
      const shadedPixels = shadeSprite(childPixels, SPRITE_SIZE, ramps);

      // Convert flat Uint8Array to 2D array for extrudeSprite
      const pixels2D = [];
      for (let r = 0; r < SPRITE_SIZE; r++) {
        pixels2D.push(Array.from(shadedPixels.slice(r * SPRITE_SIZE, (r + 1) * SPRITE_SIZE)));
      }

      // Hot-swap the mesh with morph animation
      const savedScale = target.group.scale.x;
      target.group.scale.setScalar(savedScale * 0.8); // shrink

      const { dominantColor } = rebuildCreatureMesh(
        target.group, pixels2D, target.palette, category
      );

      // Update agent's sprite data
      target.spritePixels = childPixels;

      // Update light color if present
      if (target.light) {
        target.light.color.copy(dominantColor);
      }

      // Scale-pulse back to normal
      setTimeout(() => {
        target.group.scale.setScalar(savedScale);
      }, 300);

      spritesBred++;
      document.getElementById('evo-sprites-bred').textContent = spritesBred;

      // Update preview canvas
      drawSpritePreview(childPixels, target.palette);
    } catch (err) {
      console.warn('Sprite breed failed:', err);
    }
  }

  /**
   * Draw a sprite onto the 64x64 preview canvas (2x upscale for 32x32).
   */
  function drawSpritePreview(pixels, palette) {
    const canvas = document.getElementById('sprite-preview');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, 64, 64);
    const scale = Math.floor(64 / SPRITE_SIZE);
    for (let i = 0; i < NUM_PIXELS; i++) {
      const r = Math.floor(i / SPRITE_SIZE);
      const c = i % SPRITE_SIZE;
      const colorIdx = pixels[i];
      if (colorIdx === 0) continue; // transparent
      ctx.fillStyle = palette[colorIdx] || '#ff00ff';
      ctx.fillRect(c * scale, r * scale, scale, scale);
    }
  }
}

function collectTopGenomes(pop, fitnessFn, count) {
  const scored = pop.genomes.map(g => ({ genome: g, fitness: fitnessFn(g) }));
  scored.sort((a, b) => b.fitness - a.fitness);
  const result = [];
  for (const { genome } of scored) {
    if (result.length >= count) break;
    result.push(genome.clone());
  }
  return result;
}

function downloadPresets(allResults) {
  const json = JSON.stringify(allResults, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'presets.json';
  a.click();
  URL.revokeObjectURL(url);
}
