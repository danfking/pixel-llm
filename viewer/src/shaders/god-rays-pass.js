import * as THREE from 'three';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

/**
 * Volumetric god rays via occlusion + radial blur.
 * Step 1: Render scene at 1/4 res with overrideMaterial=black, background=white
 * Step 2: Radial blur from projected light position + additive blend onto color
 */

const NUM_SAMPLES = 60;

const CompositeShader = {
  uniforms: {
    tDiffuse: { value: null },
    tOcclusion: { value: null },
    lightScreenPos: { value: new THREE.Vector2(0.5, 0.8) },
    density: { value: 0.8 },
    decay: { value: 0.97 },
    weight: { value: 0.015 },
    exposure: { value: 0.45 },
    rayColor: { value: new THREE.Vector3(0.6, 0.8, 1.0) },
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
    uniform sampler2D tOcclusion;
    uniform vec2 lightScreenPos;
    uniform float density;
    uniform float decay;
    uniform float weight;
    uniform float exposure;
    uniform vec3 rayColor;
    varying vec2 vUv;

    void main() {
      vec4 color = texture2D(tDiffuse, vUv);

      // Radial blur from pixel toward light
      vec2 deltaUV = (vUv - lightScreenPos) * density / ${NUM_SAMPLES}.0;
      vec2 sampleUV = vUv;
      float illumination = 0.0;
      float currentDecay = 1.0;

      for (int i = 0; i < ${NUM_SAMPLES}; i++) {
        sampleUV -= deltaUV;
        // Clamp to [0,1] to avoid border artifacts
        vec2 clamped = clamp(sampleUV, 0.0, 1.0);
        float occlusion = texture2D(tOcclusion, clamped).r;
        illumination += occlusion * currentDecay * weight;
        currentDecay *= decay;
      }

      color.rgb += rayColor * illumination * exposure;
      gl_FragColor = color;
    }
  `,
};

export class GodRaysPass extends Pass {
  constructor(scene, camera, dirLight) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.dirLight = dirLight;
    this.needsSwap = true;

    // Quarter-res occlusion render target
    this.occlusionRT = new THREE.WebGLRenderTarget(1, 1);

    // Black override material for occlusion
    this.blackMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    this.whiteBg = new THREE.Color(1, 1, 1);

    // Composite fullscreen quad
    const mat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.clone(CompositeShader.uniforms),
      vertexShader: CompositeShader.vertexShader,
      fragmentShader: CompositeShader.fragmentShader,
      depthTest: false,
      depthWrite: false,
    });
    this.compositeUniforms = mat.uniforms;
    this.fsQuad = new FullScreenQuad(mat);

    this._lightClip = new THREE.Vector3();
  }

  setSize(width, height) {
    // Quarter resolution for occlusion
    const qw = Math.max(1, Math.floor(width / 4));
    const qh = Math.max(1, Math.floor(height / 4));
    this.occlusionRT.setSize(qw, qh);
  }

  render(renderer, writeBuffer, readBuffer) {
    // Project light to screen space
    this._lightClip.copy(this.dirLight.position).project(this.camera);

    // If light is behind camera, skip rays
    if (this._lightClip.z > 1.0) {
      // Pass through: copy readBuffer to writeBuffer
      this.compositeUniforms.tDiffuse.value = readBuffer.texture;
      this.compositeUniforms.tOcclusion.value = null;
      if (this.renderToScreen) {
        renderer.setRenderTarget(null);
      } else {
        renderer.setRenderTarget(writeBuffer);
      }
      this.fsQuad.render(renderer);
      return;
    }

    this.compositeUniforms.lightScreenPos.value.set(
      this._lightClip.x * 0.5 + 0.5,
      this._lightClip.y * 0.5 + 0.5
    );

    // --- Occlusion render ---
    const savedBg = this.scene.background;
    const savedOverride = this.scene.overrideMaterial;
    const savedFog = this.scene.fog;

    this.scene.background = this.whiteBg;
    this.scene.overrideMaterial = this.blackMat;
    this.scene.fog = null;

    renderer.setRenderTarget(this.occlusionRT);
    renderer.clear();
    renderer.render(this.scene, this.camera);

    this.scene.background = savedBg;
    this.scene.overrideMaterial = savedOverride;
    this.scene.fog = savedFog;

    // --- Composite: radial blur + additive blend ---
    this.compositeUniforms.tDiffuse.value = readBuffer.texture;
    this.compositeUniforms.tOcclusion.value = this.occlusionRT.texture;

    if (this.renderToScreen) {
      renderer.setRenderTarget(null);
    } else {
      renderer.setRenderTarget(writeBuffer);
    }
    this.fsQuad.render(renderer);
  }

  dispose() {
    this.occlusionRT.dispose();
    this.blackMat.dispose();
    this.fsQuad.material.dispose();
  }
}
