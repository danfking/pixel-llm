import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

import { createUnderwaterPass } from './shaders/underwater-pass.js';
import { GodRaysPass } from './shaders/god-rays-pass.js';
import { createRimLightPass } from './shaders/rim-light-pass.js';
import { PixelationPass } from './shaders/pixelation-pass.js';

/**
 * DepthCopyPass — copies depth from the RenderPass output into a standalone
 * render target. This avoids WebGL feedback loops that occur when a depth
 * texture attached to a ping-pong framebuffer is also sampled as a uniform.
 * needsSwap=false so it doesn't disturb the ping-pong order.
 */
class DepthCopyPass extends Pass {
  constructor(depthCopyRT, consumers) {
    super();
    this.needsSwap = false;
    this.depthCopyRT = depthCopyRT;
    this.consumers = consumers; // [{pass, uniformName}]

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDepth: { value: null },
      },
      vertexShader: /* glsl */`
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */`
        uniform sampler2D tDepth;
        varying vec2 vUv;
        void main() {
          float d = texture2D(tDepth, vUv).r;
          gl_FragColor = vec4(d, 0.0, 0.0, 1.0);
        }
      `,
      depthTest: false,
      depthWrite: false,
    });
    this.fsQuad = new FullScreenQuad(this.material);
  }

  render(renderer, _writeBuffer, readBuffer) {
    // readBuffer was just written by RenderPass — its depthTexture has scene depth
    this.material.uniforms.tDepth.value = readBuffer.depthTexture;

    // Copy depth into standalone RT (not part of the ping-pong)
    renderer.setRenderTarget(this.depthCopyRT);
    this.fsQuad.render(renderer);

    // Wire the standalone depth copy to all consuming passes
    const tex = this.depthCopyRT.texture;
    for (const { pass, uniformName } of this.consumers) {
      pass.uniforms[uniformName].value = tex;
    }
  }

  setSize(width, height) {
    this.depthCopyRT.setSize(width, height);
  }

  dispose() {
    this.depthCopyRT.dispose();
    this.material.dispose();
  }
}

/**
 * Create the full post-processing pipeline.
 *
 * Pass ordering:
 *   0. RenderPass         — scene -> color + depth
 *   1. DepthCopyPass      — copies depth to standalone RT for later passes
 *   2. UnderwaterPass     — Beer-Lambert extinction + depth fog
 *   3. GodRaysPass        — occlusion render + radial blur (additive)
 *   4. RimLightPass       — depth Sobel edge -> rim glow
 *   5. UnrealBloomPass    — luminosity threshold 0.7, strength 0.4, radius 0.8
 *   6. PixelationPass     — (optional) Prodeus-style retro pixelation (?pixelate=true)
 *   7. OutputPass         — ACES tone mapping + sRGB conversion
 */
export function createPostProcessing(renderer, scene, camera, dirLight) {
  const size = renderer.getSize(new THREE.Vector2());
  const pixelRatio = renderer.getPixelRatio();
  const w = Math.floor(size.x * pixelRatio);
  const h = Math.floor(size.y * pixelRatio);

  // Render target with depth texture for the RenderPass
  const rt = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType });
  rt.depthTexture = new THREE.DepthTexture(w, h, THREE.UnsignedIntType);

  const composer = new EffectComposer(renderer, rt);
  // The clone (renderTarget2) gets its own depth texture automatically

  // --- Standalone depth copy target (not part of ping-pong) ---
  const depthCopyRT = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.FloatType,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RedFormat,
  });

  // --- Passes ---
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  // Create passes that need depth
  const underwaterPass = createUnderwaterPass(camera);
  const rimLightPass = createRimLightPass(camera);
  rimLightPass.uniforms.resolution.value.set(w, h);

  // Depth copy wires a standalone depth texture to consuming passes
  const depthCopyPass = new DepthCopyPass(depthCopyRT, [
    { pass: underwaterPass, uniformName: 'tDepth' },
    { pass: rimLightPass, uniformName: 'tDepth' },
  ]);
  composer.addPass(depthCopyPass);

  composer.addPass(underwaterPass);

  const godRaysPass = new GodRaysPass(scene, camera, dirLight);
  godRaysPass.setSize(w, h);
  composer.addPass(godRaysPass);

  composer.addPass(rimLightPass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(w, h),
    0.4,  // strength
    0.8,  // radius
    0.7   // threshold
  );
  composer.addPass(bloomPass);

  // --- Optional Pixelation Pass (?pixelate=true) ---
  const urlParams = new URLSearchParams(window.location.search);
  const pixelateEnabled = urlParams.has('pixelate');
  const pixelRes = parseInt(urlParams.get('pixelRes') || '360', 10);
  let pixelationPass = null;

  if (pixelateEnabled) {
    pixelationPass = new PixelationPass(pixelRes);
    pixelationPass.setSize(w, h);
    composer.addPass(pixelationPass);
  }

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  return {
    update(_dt, _elapsed) {
      composer.render();
    },

    resize(width, height) {
      const pr = renderer.getPixelRatio();
      const pw = Math.floor(width * pr);
      const ph = Math.floor(height * pr);
      composer.setSize(width, height);
      depthCopyPass.setSize(pw, ph);
      godRaysPass.setSize(pw, ph);
      rimLightPass.uniforms.resolution.value.set(pw, ph);
      if (pixelationPass) pixelationPass.setSize(pw, ph);
    },
  };
}
