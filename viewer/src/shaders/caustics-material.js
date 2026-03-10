import * as THREE from 'three';

/**
 * Seabed ShaderMaterial with Lambert lighting + animated Voronoi caustics.
 * Two overlapping noise layers create the classic intersecting caustic net.
 */

export function createCausticsMaterial(baseColorHex) {
  const uniforms = THREE.UniformsUtils.merge([
    THREE.UniformsLib.lights,
    {
      baseColor: { value: new THREE.Color(baseColorHex) },
      time: { value: 0 },
      causticScale: { value: 0.3 },
      causticIntensity: { value: 0.6 },
    },
  ]);

  return new THREE.ShaderMaterial({
    uniforms,
    lights: true,

    vertexShader: /* glsl */`
      varying vec3 vWorldPosition;
      varying vec3 vNormal;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPosition = worldPos.xyz;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,

    fragmentShader: /* glsl */`
      #include <common>
      #include <lights_pars_begin>

      uniform vec3 baseColor;
      uniform float time;
      uniform float causticScale;
      uniform float causticIntensity;

      varying vec3 vWorldPosition;
      varying vec3 vNormal;

      vec2 hash22(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.xx + p3.yz) * p3.zy);
      }

      float voronoiDist(vec2 uv, float t) {
        vec2 i = floor(uv);
        vec2 f = fract(uv);
        float md = 8.0;
        for (int x = -1; x <= 1; x++) {
          for (int y = -1; y <= 1; y++) {
            vec2 neighbor = vec2(float(x), float(y));
            vec2 point = hash22(i + neighbor);
            point = 0.5 + 0.5 * sin(t + 6.283 * point);
            vec2 diff = neighbor + point - f;
            md = min(md, dot(diff, diff));
          }
        }
        return sqrt(md);
      }

      void main() {
        vec3 normal = normalize(vNormal);

        // Lambert diffuse from all light sources
        vec3 diffuse = ambientLightColor;

        #if NUM_DIR_LIGHTS > 0
        for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
          float NdotL = max(dot(normal, directionalLights[i].direction), 0.0);
          diffuse += directionalLights[i].color * NdotL;
        }
        #endif

        #if NUM_HEMI_LIGHTS > 0
        for (int i = 0; i < NUM_HEMI_LIGHTS; i++) {
          float hemiDot = dot(normal, hemisphereLights[i].direction) * 0.5 + 0.5;
          diffuse += mix(hemisphereLights[i].groundColor, hemisphereLights[i].skyColor, hemiDot);
        }
        #endif

        // Two-layer Voronoi caustics on world XZ
        vec2 cuv = vWorldPosition.xz * causticScale;
        float c1 = voronoiDist(cuv, time * 0.5);
        float c2 = voronoiDist(cuv * 1.3 + vec2(1.7, 3.2), time * 0.3);

        // Bright where both layers have small distance (cell edges intersect)
        float caustic = pow(1.0 - c1, 3.0) * pow(1.0 - c2, 3.0) * causticIntensity;

        vec3 color = baseColor * diffuse + vec3(caustic);
        gl_FragColor = vec4(color, 1.0);
      }
    `,
  });
}
