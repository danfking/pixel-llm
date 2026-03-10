import * as THREE from 'three';

import { extrudeSprite, extrudeComposite, extrudeSpriteWithGrowthOrder, extrudeSpriteAnimated } from './voxel-extruder.js';
import { createSpriteMesh, createSpriteMeshWithGrowth, createSpriteMeshAnimated } from './sprite-mesh.js';
import { CameraController } from './camera-controller.js';
import { createSeabed } from './seabed.js';
import { createParticles } from './particles.js';
import { createPostProcessing } from './post-processing.js';
import { generateReefLayout } from './reef-layout.js';
import { CreatureBehaviorSystem } from './creature-behaviors.js';
import { Genome } from './evolution/neat.js';

const params = new URLSearchParams(window.location.search);
const EVOLVE_MODE = params.has('evolve');
const HIRES_MODE = params.has('hires');
const USE_VOXEL = params.get('renderer') === 'voxel';
const USE_SPRITE_MESH = !USE_VOXEL; // Default to sprite mesh, ?renderer=voxel for legacy

// --- Renderer ---
const canvas = document.getElementById('canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // OutputPass handles sRGB
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;

// --- Scene ---
const scene = new THREE.Scene();
window.__scene = scene;

// --- Camera ---
const camera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.1, 150);
camera.position.set(0, 12, 25);
window.__camera = camera;


// --- Lighting ---
const ambient = new THREE.AmbientLight(0x88ccee, 1.5);
scene.add(ambient);

const dirLight = new THREE.DirectionalLight(0xfff4d6, 1.2);
dirLight.position.set(0, 40, 10);
scene.add(dirLight);

const hemi = new THREE.HemisphereLight(0x87CEEB, 0x2a6e3f, 0.6);
scene.add(hemi);

// --- Environment ---
const seabed = createSeabed(scene);
const particles = createParticles(scene);

// --- Post-processing ---
const postProcessing = createPostProcessing(renderer, scene, camera, dirLight);

// --- Camera controller ---
const cameraCtrl = new CameraController(camera, canvas);
window.__cameraCtrl = cameraCtrl;

// --- Overlay ---
const overlay = document.getElementById('overlay');
const creatureLabel = document.getElementById('creature-label');
const fpsEl = document.getElementById('fps');

overlay.addEventListener('click', () => {
  overlay.classList.add('hidden');
  cameraCtrl.active = true;
});
canvas.addEventListener('click', () => {
  if (!document.pointerLockElement) canvas.requestPointerLock();
});
document.addEventListener('pointerlockchange', () => {
  cameraCtrl.locked = document.pointerLockElement === canvas;
});

// --- Load pre-evolved genomes ---
async function loadPresets() {
  try {
    const res = await fetch('./data/presets.json');
    if (!res.ok) return null;
    const data = await res.json();
    // data is { Fish: [...genome JSON], Invertebrate: [...], ... }
    const genomesByCategory = {};
    for (const [cat, genomeJsons] of Object.entries(data)) {
      genomesByCategory[cat] = genomeJsons.map(g => Genome.fromJSON(g));
    }
    return genomesByCategory;
  } catch {
    return null;
  }
}

// --- Load sprites and populate reef ---
const creatures = [];
const behaviorSystem = new CreatureBehaviorSystem(seabed.getHeightAt);
let _evolveUI = null; // set when evolve mode loads UI

async function loadSprites() {
  const [spritesRes, genomesByCategory] = await Promise.all([
    fetch('./data/sample-sprites.json').then(r => r.json()),
    loadPresets(),
  ]);
  const { palette, sprites, composites = [] } = spritesRes;

  const layout = generateReefLayout({
    sprites, composites, palette,
    extrudeSprite, extrudeComposite,
    getHeightAt: seabed.getHeightAt, scene,
    genomesByCategory, hires: HIRES_MODE,
    extrudeSpriteWithGrowthOrder, extrudeSpriteAnimated,
    useSpriteMesh: USE_SPRITE_MESH,
    createSpriteMesh, createSpriteMeshWithGrowth, createSpriteMeshAnimated,
  });

  for (const c of layout.creatures) {
    creatures.push(c);
    behaviorSystem.add(
      c.group, c.category, c.homePos, c.light, c.schoolId, c.genome,
      c.spritePixels, c.palette, c.speciesId, c.subtype || 0,
      c.growthData || null, c.meshInfos || null,
      c.isSpriteMesh || false, c.growthUniforms || null, c.animUniforms || null
    );
  }

  // If evolve mode, add the evolution overlay + visualization UI
  if (EVOLVE_MODE) {
    const { createEvolveOverlay, getEnvState, getAgentRecords, getGenProgress, setSpeedMultiplier, getSpeedMultiplier, setEventLog } = await import('./evolution/evolve-runner.js');
    const { GenerationTimeline } = await import('./ui/timeline.js');
    const { SpeedControls } = await import('./ui/controls.js');
    const { EnvEffects } = await import('./ui/env-effects.js');
    const { LineagePanel } = await import('./ui/lineage.js');
    const { EcosystemSystem } = await import('./evolution/ecosystem.js');
    const { EventLog } = await import('./ui/event-log.js');

    // --- Event Log ---
    const eventLog = new EventLog();
    eventLog.create();
    eventLog.show();

    // --- Timeline ---
    const timeline = new GenerationTimeline();
    timeline.create();
    timeline.show();

    // --- Speed Controls ---
    const speedCtrl = new SpeedControls();
    speedCtrl.create();
    speedCtrl.show();
    speedCtrl.onChange((speed) => setSpeedMultiplier(speed));

    // --- Environment Effects ---
    const envFx = new EnvEffects(scene, ambient, hemi);
    envFx.create();
    envFx.show();

    // Register coral groups for bleaching
    for (const c of creatures) {
      if (c.category === 'Coral') envFx.addCoralGroup(c.group);
    }

    // --- Lineage Panel ---
    const lineage = new LineagePanel();
    lineage.create();

    // --- Ecosystem system (energy-based, replaces lifecycle) ---
    const logFn = (msg, type) => eventLog.add(msg, type);
    const ecosystem = new EcosystemSystem(
      behaviorSystem, scene, seabed.getHeightAt, getAgentRecords(), logFn, spritesRes
    );

    // --- Wire into render loop ---
    _evolveUI = {
      timeline, speedCtrl, envFx, lineage, ecosystem, eventLog,
      getEnvState, getAgentRecords, getGenProgress, getSpeedMultiplier,
    };

    // Wire event log into evolve runner
    setEventLog((msg, type) => eventLog.add(msg, type));

    createEvolveOverlay(behaviorSystem);
  }
}

loadSprites();

// --- Proximity label + creature stat overlay ---
const _camPos = new THREE.Vector3();
let _closestAgent = null; // track closest agent for lineage panel

/** Render a 6-char trait bar: filled blocks + empty blocks */
function _traitBar(value) {
  const filled = Math.round(value * 6);
  const bar = '<span class="cl-bar">' + '\u2588'.repeat(filled) + '</span>' +
              '<span class="cl-dim">' + '\u2591'.repeat(6 - filled) + '</span>';
  return bar;
}

function updateCreatureLabel() {
  _camPos.copy(camera.position);
  let closest = null;
  let closestDist = 8;

  for (const c of creatures) {
    const d = _camPos.distanceTo(c.group.position);
    if (d < closestDist) {
      closestDist = d;
      closest = c;
    }
  }

  if (closest) {
    if (_evolveUI) {
      const records = _evolveUI.getAgentRecords();
      const agents = behaviorSystem.getAgents();
      const agent = agents.find(a => a.group === closest.group);

      if (agent) {
        _closestAgent = agent;
        _evolveUI.lineage.setRecords(records);
        _evolveUI.lineage.setSelectedCreature(agent);

        const record = records ? records.get(agent) : null;
        const gen = record ? record.generation : '?';
        const fit = record ? record.fitness.toFixed(1) : '--';
        const t = agent.traits;

        if (t) {
          creatureLabel.innerHTML =
            `<span class="cl-title">${closest.category} #${record ? record.id : '?'}</span> (Gen ${gen})\n` +
            `Speed: ${_traitBar(t.speed)} ${t.speed.toFixed(2)}\n` +
            `Camo:  ${_traitBar(t.camouflage)} ${t.camouflage.toFixed(2)}\n` +
            `Size:  ${_traitBar(t.size)} ${t.size.toFixed(2)}\n` +
            `<span class="cl-fit">Fit:   ${fit}</span>`;
        } else {
          creatureLabel.innerHTML = `<span class="cl-title">${closest.label}</span>\nGen ${gen} | Fit ${fit}`;
        }
      } else {
        creatureLabel.textContent = closest.label;
      }
    } else {
      creatureLabel.textContent = closest.label;
    }

    creatureLabel.classList.add('visible');
  } else {
    _closestAgent = null;
    creatureLabel.classList.remove('visible');
    if (_evolveUI) {
      _evolveUI.lineage.setSelectedCreature(null);
    }
  }
}

// --- Render loop ---
let lastTime = performance.now();
let elapsed = 0;
let frameCount = 0;
let fpsTimer = 0;

function animate() {
  requestAnimationFrame(animate);

  const now = performance.now();
  const dt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;
  elapsed += dt;

  cameraCtrl.update(dt);
  seabed.update(camera.position.y, elapsed);
  particles.update(dt);
  behaviorSystem.setPlayerPos(camera.position);
  behaviorSystem.setCameraPos(camera.position);

  // Apply speed multiplier to creature animation (cap at 10x for visual sanity)
  const speedMul = _evolveUI ? Math.min(_evolveUI.getSpeedMultiplier(), 10) : 1;
  const creatureDt = speedMul === 0 ? 0 : dt * speedMul;
  behaviorSystem.update(creatureDt, elapsed);
  updateCreatureLabel();

  // Update evolve visualization UI
  if (_evolveUI) {
    const progress = _evolveUI.getGenProgress();
    _evolveUI.timeline.update(progress.current, progress.max);
    _evolveUI.eventLog.setGeneration(progress.current);

    const envState = _evolveUI.getEnvState();
    if (envState) _evolveUI.envFx.update(envState);

    // Ecosystem: energy, grow, reproduce, die
    _evolveUI.ecosystem.update(creatureDt);
  }

  postProcessing.update(dt, elapsed);

  frameCount++;
  fpsTimer += dt;
  if (fpsTimer >= 1) {
    fpsEl.textContent = `${frameCount} FPS`;
    frameCount = 0;
    fpsTimer = 0;
  }
}

animate();

// --- Resize ---
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  postProcessing.resize(window.innerWidth, window.innerHeight);
});
