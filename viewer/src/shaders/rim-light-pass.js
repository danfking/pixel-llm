import * as THREE from 'three';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

/**
 * Depth-edge rim glow via Sobel edge detection on the depth buffer.
 * Adds blue-white rim at depth discontinuities (creature silhouettes).
 */

const RimLightShader = {
  uniforms: {
    tDiffuse: { value: null },
    tDepth: { value: null },
    resolution: { value: new THREE.Vector2(1, 1) },
    cameraNear: { value: 0.1 },
    cameraFar: { value: 150 },
    rimColor: { value: new THREE.Vector3(0.5, 0.7, 1.0) },
    rimIntensity: { value: 0.25 },
    rimThreshold: { value: 0.5 },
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
    uniform vec2 resolution;
    uniform float cameraNear;
    uniform float cameraFar;
    uniform vec3 rimColor;
    uniform float rimIntensity;
    uniform float rimThreshold;
    varying vec2 vUv;

    float linearizeDepth(float d) {
      return cameraNear * cameraFar / (cameraFar - d * (cameraFar - cameraNear));
    }

    void main() {
      vec4 color = texture2D(tDiffuse, vUv);

      // Skip far plane
      float rawDepth = texture2D(tDepth, vUv).r;
      if (rawDepth >= 0.999) {
        gl_FragColor = color;
        return;
      }

      vec2 texel = 1.0 / resolution;

      // 3x3 Sobel on linearized depth
      float d00 = linearizeDepth(texture2D(tDepth, vUv + vec2(-texel.x, -texel.y)).r);
      float d01 = linearizeDepth(texture2D(tDepth, vUv + vec2(    0.0, -texel.y)).r);
      float d02 = linearizeDepth(texture2D(tDepth, vUv + vec2( texel.x, -texel.y)).r);
      float d10 = linearizeDepth(texture2D(tDepth, vUv + vec2(-texel.x,     0.0)).r);
      float d11 = linearizeDepth(texture2D(tDepth, vUv).r);
      float d12 = linearizeDepth(texture2D(tDepth, vUv + vec2( texel.x,     0.0)).r);
      float d20 = linearizeDepth(texture2D(tDepth, vUv + vec2(-texel.x,  texel.y)).r);
      float d21 = linearizeDepth(texture2D(tDepth, vUv + vec2(    0.0,  texel.y)).r);
      float d22 = linearizeDepth(texture2D(tDepth, vUv + vec2( texel.x,  texel.y)).r);

      float sobelX = d00 * -1.0 + d02 * 1.0 + d10 * -2.0 + d12 * 2.0 + d20 * -1.0 + d22 * 1.0;
      float sobelY = d00 * -1.0 + d01 * -2.0 + d02 * -1.0 + d20 * 1.0 + d21 * 2.0 + d22 * 1.0;
      float edge = sqrt(sobelX * sobelX + sobelY * sobelY);

      // Depth-adaptive threshold: distant edges need less threshold
      float adaptiveThreshold = rimThreshold * (1.0 + d11 * 0.05);
      float rim = smoothstep(adaptiveThreshold, adaptiveThreshold * 2.0, edge) * rimIntensity;

      color.rgb += rimColor * rim;
      gl_FragColor = color;
    }
  `,
};

export function createRimLightPass(camera) {
  const pass = new ShaderPass(RimLightShader);
  pass.material.depthTest = false;
  pass.material.depthWrite = false;
  pass.uniforms.cameraNear.value = camera.near;
  pass.uniforms.cameraFar.value = camera.far;
  return pass;
}
