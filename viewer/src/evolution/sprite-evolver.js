/**
 * SpriteEvolver — Browser-side PixelLLM inference via ONNX Runtime Web.
 * Generates and breeds 32x32 palette-indexed sprites in real-time.
 */

import * as ort from 'onnxruntime-web';
import {
  VOCAB_SIZE, NUM_PALETTE_COLORS, SPRITE_SIZE, NUM_PIXELS,
  TOK_BOS, TOK_ZONE_0, TOK_CAT_0,
} from '../constants.js';

// ─── Viewer category → model category index mapping ───
const MODEL_CATEGORY_MAP = {
  'ReefFish': 0,
  'Grazer': 1,
  'Jellyfish': 2,
  'Cryptic': 3,
  'Pelagic': 4,
  'Coral': 5,
};
const MODEL_ZONE = 0; // Sunlight zone (shallow reef)

/**
 * Top-k filtering: zero out all logits except the top K.
 */
function topKFilter(logits, k) {
  if (k <= 0 || k >= logits.length) return logits;

  const indexed = logits.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => b.v - a.v);

  const filtered = new Float32Array(logits.length).fill(-Infinity);
  for (let j = 0; j < k; j++) {
    filtered[indexed[j].i] = indexed[j].v;
  }
  return filtered;
}

/**
 * Sample from logits with temperature and top-k filtering.
 * Only allows palette tokens (0..NUM_PALETTE_COLORS-1).
 */
function sampleToken(logitsRaw, temperature = 0.5, topK = 16) {
  // Mask non-palette tokens
  const logits = new Float32Array(logitsRaw.length);
  for (let i = 0; i < logits.length; i++) {
    logits[i] = i < NUM_PALETTE_COLORS ? logitsRaw[i] : -Infinity;
  }

  // Apply temperature
  if (temperature > 0) {
    for (let i = 0; i < NUM_PALETTE_COLORS; i++) {
      logits[i] /= temperature;
    }
  }

  // Top-k filter
  const filtered = topKFilter(logits, topK);

  // Softmax
  let maxVal = -Infinity;
  for (let i = 0; i < filtered.length; i++) {
    if (filtered[i] > maxVal) maxVal = filtered[i];
  }
  let sum = 0;
  const probs = new Float32Array(filtered.length);
  for (let i = 0; i < filtered.length; i++) {
    probs[i] = Math.exp(filtered[i] - maxVal);
    sum += probs[i];
  }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;

  // Multinomial sample
  const r = Math.random();
  let cumulative = 0;
  for (let i = 0; i < probs.length; i++) {
    cumulative += probs[i];
    if (r < cumulative) return i;
  }
  return NUM_PALETTE_COLORS - 1; // fallback
}

export class SpriteEvolver {
  constructor() {
    this._session = null;
    this._ready = false;
    this._loading = false;
    this._backend = null;
  }

  isReady() { return this._ready; }
  getBackend() { return this._backend; }

  /**
   * Load the ONNX model. Prefers WebGPU, falls back to WASM.
   */
  async init(modelUrl = './data/pixellm_int8.onnx') {
    if (this._loading || this._ready) return;
    this._loading = true;

    try {
      // Try WebGPU first
      try {
        this._session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ['webgpu'],
        });
        this._backend = 'webgpu';
      } catch {
        // Fall back to WASM
        this._session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ['wasm'],
        });
        this._backend = 'wasm';
      }
      this._ready = true;
      console.log(`SpriteEvolver: loaded on ${this._backend}`);
    } catch (err) {
      console.error('SpriteEvolver: failed to load model', err);
      this._loading = false;
      throw err;
    }
  }

  /**
   * Run the model on input_ids tensor, return logits for last token.
   * @param {BigInt64Array} inputIds - shape [1, seqLen]
   * @returns {Float32Array} logits for last position, shape [VOCAB_SIZE]
   */
  async _forward(inputIds) {
    const tensor = new ort.Tensor('int64', inputIds, [1, inputIds.length]);
    const results = await this._session.run({ input_ids: tensor });
    const logits = results.logits.data;
    // logits shape: [1, seqLen, VOCAB_SIZE] — get last position
    const seqLen = inputIds.length;
    const offset = (seqLen - 1) * VOCAB_SIZE;
    return logits.slice(offset, offset + VOCAB_SIZE);
  }

  /**
   * Generate a complete sprite from scratch using autoregressive sampling.
   * @param {number} zone - zone index (0-5)
   * @param {number} category - model category index (0-5)
   * @param {number} temperature - sampling temperature
   * @param {number} topK - top-k filtering
   * @returns {Uint8Array} NUM_PIXELS palette indices (SPRITE_SIZE x SPRITE_SIZE row-major)
   */
  async generateSprite(zone = MODEL_ZONE, category = 0, temperature = 0.5, topK = 16) {
    if (!this._ready) throw new Error('Model not loaded');

    // Build prefix: [BOS, ZONE, CAT]
    const sequence = [BigInt(TOK_BOS), BigInt(TOK_ZONE_0 + zone), BigInt(TOK_CAT_0 + category)];
    const result = new Uint8Array(NUM_PIXELS);

    for (let i = 0; i < NUM_PIXELS; i++) {
      const inputIds = new BigInt64Array(sequence);
      const logits = await this._forward(inputIds);
      const token = sampleToken(logits, temperature, topK);
      result[i] = token;
      sequence.push(BigInt(token));

      // Yield every 128 steps to keep UI responsive
      if (i % 128 === 0) await new Promise(r => setTimeout(r, 0));
    }

    return result;
  }

  /**
   * Breed two sprites — mask fraction of parentA, seed with parentB, regenerate.
   * JS port of Python breed_sprites().
   *
   * @param {Uint8Array} parentA - NUM_PIXELS palette indices (row-major)
   * @param {Uint8Array} parentB - NUM_PIXELS palette indices (row-major)
   * @param {number} zone
   * @param {number} category - model category index
   * @param {number} maskFraction - fraction of pixels to regenerate (0.3-0.5)
   * @param {number} temperature
   * @param {number} topK
   * @returns {Uint8Array} offspring sprite (NUM_PIXELS palette indices)
   */
  async breedSprites(parentA, parentB, zone = MODEL_ZONE, category = 0,
                     maskFraction = 0.4, temperature = 0.5, topK = 16) {
    if (!this._ready) throw new Error('Model not loaded');

    const nMask = Math.floor(NUM_PIXELS * maskFraction);

    // Randomly select positions to mask
    const allPositions = Array.from({ length: NUM_PIXELS }, (_, i) => i);
    for (let i = allPositions.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [allPositions[i], allPositions[j]] = [allPositions[j], allPositions[i]];
    }
    const maskSet = new Set(allPositions.slice(0, nMask));

    // Start from parentA, seed masked positions with parentB's colors
    const base = new Uint8Array(parentA);
    for (const pos of maskSet) {
      base[pos] = parentB[pos];
    }

    // Autoregressive pass: teacher-force unmasked, sample masked
    const sequence = [BigInt(TOK_BOS), BigInt(TOK_ZONE_0 + zone), BigInt(TOK_CAT_0 + category)];
    const result = new Uint8Array(NUM_PIXELS);

    for (let i = 0; i < NUM_PIXELS; i++) {
      const inputIds = new BigInt64Array(sequence);
      const logits = await this._forward(inputIds);

      if (maskSet.has(i)) {
        // Sample from model at masked positions
        const token = sampleToken(logits, temperature, topK);
        result[i] = token;
        sequence.push(BigInt(token));
      } else {
        // Teacher-force: use the known pixel from parentA
        result[i] = parentA[i];
        sequence.push(BigInt(parentA[i]));
      }

      // Yield periodically
      if (i % 128 === 0) await new Promise(r => setTimeout(r, 0));
    }

    return result;
  }

  /**
   * Convert viewer category name to model category index.
   */
  static categoryToIndex(category) {
    return MODEL_CATEGORY_MAP[category] ?? 0;
  }
}
