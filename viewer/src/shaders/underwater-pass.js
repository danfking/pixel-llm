import * as THREE from 'three';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

/**
 * Beer-Lambert depth extinction + exponential depth fog.
 * Per-channel absorption kills red first (like real water), then blends toward deep blue-green scatter.
 */

const UnderwaterShader = {
  uniforms: {
    tDiffuse: { value: null },
    tDepth: { value: null },
    cameraNear: { value: 0.1 },
    cameraFar: { value: 150 },
    absorptionR: { value: 0.08 },
    absorptionG: { value: 0.03 },
    absorptionB: { value: 0.012 },
    scatterColor: { value: new THREE.Color(0.04, 0.23, 0.36) },
    fogDensity: { value: 0.012 },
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
    uniform sampler2D tDepth;
    uniform float cameraNear;
    uniform float cameraFar;
    uniform float absorptionR;
    uniform float absorptionG;
    uniform float absorptionB;
    uniform vec3 scatterColor;
    uniform float fogDensity;
    varying vec2 vUv;

    float linearizeDepth(float d) {
      return cameraNear * cameraFar / (cameraFar - d * (cameraFar - cameraNear));
    }

    void main() {
      vec4 color = texture2D(tDiffuse, vUv);
      float depth = texture2D(tDepth, vUv).r;

      // Far plane (background): deep water color
      if (depth >= 0.999) {
        gl_FragColor = vec4(scatterColor * 0.3, 1.0);
        return;
      }

      float linearDepth = linearizeDepth(depth);

      // Beer-Lambert per-channel absorption (red dies first)
      vec3 absorption = vec3(absorptionR, absorptionG, absorptionB);
      vec3 transmittance = exp(-absorption * linearDepth);
      color.rgb *= transmittance;

      // Exponential depth fog toward scatter color
      float fogFactor = 1.0 - exp(-fogDensity * linearDepth);
      color.rgb = mix(color.rgb, scatterColor, fogFactor);

      gl_FragColor = color;
    }
  `,
};

export function createUnderwaterPass(camera) {
  const pass = new ShaderPass(UnderwaterShader);
  pass.material.depthTest = false;
  pass.material.depthWrite = false;
  pass.uniforms.cameraNear.value = camera.near;
  pass.uniforms.cameraFar.value = camera.far;
  return pass;
}
