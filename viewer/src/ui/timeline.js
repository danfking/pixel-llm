/**
 * Generation Timeline — bottom strip showing generation progress,
 * clickable rewind, sprite thumbnails at milestone generations.
 */

import { getGenerationHistory } from '../evolution/evolve-runner.js';

const THUMBNAIL_EVERY = 10; // sprite thumbnail every N generations
const THUMB_SIZE = 32;

export class GenerationTimeline {
  constructor() {
    this._container = null;
    this._track = null;
    this._cursor = null;
    this._thumbStrip = null;
    this._genLabel = null;
    this._currentGen = 0;
    this._maxGen = 0;
    this._onRewind = null; // callback(gen) when user clicks to rewind
    this._thumbnails = new Map(); // gen -> canvas imageData
    this._visible = false;
  }

  /** Set callback for rewind events */
  onRewind(fn) { this._onRewind = fn; }

  /** Create DOM elements and inject into page */
  create() {
    this._container = document.createElement('div');
    this._container.id = 'evo-timeline';
    this._container.innerHTML = `
      <style>
        #evo-timeline {
          position: fixed; bottom: 0; left: 0; right: 0; height: 56px;
          background: rgba(5, 10, 20, 0.9); border-top: 1px solid #00ff8844;
          z-index: 500; display: none; flex-direction: column;
          font-family: 'Courier New', monospace; user-select: none;
          backdrop-filter: blur(4px);
        }
        #evo-timeline.visible { display: flex; }
        #evo-timeline-header {
          display: flex; align-items: center; justify-content: space-between;
          padding: 2px 12px; height: 18px;
        }
        #evo-timeline-header .tl-label {
          font-size: 10px; color: #88aabb;
        }
        #evo-timeline-header .tl-gen {
          font-size: 11px; color: #00ff88; font-weight: bold;
        }
        #evo-timeline-track {
          position: relative; flex: 1; margin: 0 12px 4px;
          background: #0d1a2a; border: 1px solid #00ff8833;
          border-radius: 3px; cursor: pointer; overflow: hidden;
        }
        #evo-timeline-fill {
          position: absolute; top: 0; left: 0; height: 100%;
          background: linear-gradient(90deg, #00ff8866, #00ccff66);
          transition: width 0.15s;
        }
        #evo-timeline-cursor {
          position: absolute; top: 0; width: 2px; height: 100%;
          background: #00ff88; transition: left 0.1s;
        }
        #evo-thumb-strip {
          position: absolute; top: 0; left: 0; right: 0; bottom: 0;
          display: flex; align-items: center; pointer-events: none;
        }
        .evo-thumb {
          position: absolute; bottom: 2px;
          image-rendering: pixelated; border: 1px solid #00ff8866;
          border-radius: 2px; opacity: 0.7;
        }
        .evo-thumb:hover { opacity: 1; }
        #evo-timeline-markers {
          position: absolute; top: 0; left: 0; right: 0; bottom: 0;
          pointer-events: none;
        }
        .tl-marker {
          position: absolute; top: 0; width: 1px; height: 100%;
          background: #00ff8822;
        }
      </style>
      <div id="evo-timeline-header">
        <span class="tl-label">GENERATION</span>
        <span class="tl-gen" id="tl-gen-label">0 / 0</span>
      </div>
      <div id="evo-timeline-track">
        <div id="evo-timeline-fill"></div>
        <div id="evo-timeline-markers"></div>
        <div id="evo-thumb-strip"></div>
        <div id="evo-timeline-cursor"></div>
      </div>
    `;
    document.body.appendChild(this._container);

    this._track = document.getElementById('evo-timeline-track');
    this._cursor = document.getElementById('evo-timeline-cursor');
    this._thumbStrip = document.getElementById('evo-thumb-strip');
    this._genLabel = document.getElementById('tl-gen-label');

    // Click-to-rewind on track
    this._track.addEventListener('click', (e) => {
      if (this._maxGen <= 0) return;
      const rect = this._track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const gen = Math.round(frac * this._maxGen);
      this._currentGen = gen;
      this._updateCursor();
      if (this._onRewind) this._onRewind(gen);
    });
  }

  show() {
    this._visible = true;
    this._container.classList.add('visible');
  }

  hide() {
    this._visible = false;
    this._container.classList.remove('visible');
  }

  /** Update timeline with current generation progress */
  update(currentGen, maxGen) {
    this._currentGen = currentGen;
    this._maxGen = maxGen;

    this._genLabel.textContent = `${currentGen} / ${maxGen}`;

    const fillPct = maxGen > 0 ? (currentGen / maxGen * 100) : 0;
    document.getElementById('evo-timeline-fill').style.width = `${fillPct}%`;

    this._updateCursor();
    this._updateThumbnails();
  }

  /** Add a sprite thumbnail at a specific generation */
  addThumbnail(gen, spritePixels, palette) {
    if (!spritePixels || !palette) return;
    this._thumbnails.set(gen, { pixels: new Uint8Array(spritePixels), palette });
    this._renderThumbnails();
  }

  _updateCursor() {
    if (this._maxGen <= 0) return;
    const pct = (this._currentGen / this._maxGen) * 100;
    this._cursor.style.left = `${pct}%`;
  }

  _updateThumbnails() {
    // Auto-snapshot from generation history at milestone gens
    const history = getGenerationHistory();
    for (const snap of history) {
      if (snap.gen % THUMBNAIL_EVERY === 0 && !this._thumbnails.has(snap.gen)) {
        // Use the first creature with sprite data
        const creature = snap.creatures.find(c => c.spritePixels);
        if (creature) {
          this._thumbnails.set(snap.gen, {
            pixels: creature.spritePixels,
            palette: creature.palette || null,
          });
        }
      }
    }
    this._renderThumbnails();
  }

  _renderThumbnails() {
    if (!this._thumbStrip || this._maxGen <= 0) return;
    this._thumbStrip.innerHTML = '';

    for (const [gen, data] of this._thumbnails) {
      if (!data.pixels || !data.palette) continue;
      const pct = (gen / this._maxGen) * 100;

      const canvas = document.createElement('canvas');
      canvas.width = THUMB_SIZE;
      canvas.height = THUMB_SIZE;
      canvas.className = 'evo-thumb';
      canvas.style.left = `calc(${pct}% - ${THUMB_SIZE / 2}px)`;
      canvas.title = `Gen ${gen}`;

      const ctx = canvas.getContext('2d');
      const spriteSize = Math.round(Math.sqrt(data.pixels.length));
      const scale = THUMB_SIZE / spriteSize;
      for (let i = 0; i < data.pixels.length; i++) {
        const r = Math.floor(i / spriteSize);
        const c = i % spriteSize;
        const colorIdx = data.pixels[i];
        if (colorIdx === 0) continue;
        ctx.fillStyle = data.palette[colorIdx] || '#ff00ff';
        ctx.fillRect(c * scale, r * scale, scale, scale);
      }

      this._thumbStrip.appendChild(canvas);
    }
  }
}
