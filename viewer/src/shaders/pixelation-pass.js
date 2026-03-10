import * as THREE from 'three';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

/**
 * Pixelation Pass — Prodeus-style retro 3D effect.
 *
 * Renders the scene at a lower resolution via nearest-neighbor downsampling,
 * creating uniform pixel density across creatures AND environment.
 *
 * Insert AFTER bloom, BEFORE OutputPass in the post-processing chain.
 *
 * Toggle via URL param: ?pixelate=true
 * Configurable resolution: ?pixelRes=480 (target height in pixels)
 */
export class PixelationPass extends Pass {
  /**
   * @param {number} targetHeight - Target render height in pixels (default 360)
   */
  constructor(targetHeight = 360) {
    super();
    this.needsSwap = true;
    this._targetHeight = targetHeight;
    this._enabled = true;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        resolution: { value: new THREE.Vector2(1, 1) },
        pixelSize: { value: new THREE.Vector2(1, 1) },
      },
      vertexShader: /* glsl */`
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform sampler2D tDiffuse;
        uniform vec2 resolution;
        uniform vec2 pixelSize;
        varying vec2 vUv;
        void main() {
          // Snap UV to pixel grid for nearest-neighbor effect
          vec2 snappedUv = floor(vUv * resolution / pixelSize) * pixelSize / resolution;
          // Sample at pixel center
          snappedUv += pixelSize / resolution * 0.5;
          gl_FragColor = texture2D(tDiffuse, snappedUv);
        }
      `,
      depthTest: false,
      depthWrite: false,
    });

    this.fsQuad = new FullScreenQuad(this.material);
  }

  get targetHeight() { return this._targetHeight; }
  set targetHeight(v) {
    this._targetHeight = v;
    this._updatePixelSize();
  }

  setSize(width, height) {
    this.material.uniforms.resolution.value.set(width, height);
    this._updatePixelSize();
  }

  _updatePixelSize() {
    const res = this.material.uniforms.resolution.value;
    if (res.y <= 0) return;
    const scale = Math.max(1, Math.round(res.y / this._targetHeight));
    this.material.uniforms.pixelSize.value.set(scale, scale);
  }

  render(renderer, writeBuffer, readBuffer) {
    this.material.uniforms.tDiffuse.value = readBuffer.texture;

    if (this.renderToScreen) {
      renderer.setRenderTarget(null);
    } else {
      renderer.setRenderTarget(writeBuffer);
    }
    this.fsQuad.render(renderer);
  }

  dispose() {
    this.material.dispose();
  }
}
