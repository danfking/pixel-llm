/**
 * Environment Visual Effects — visual feedback for environmental pressure events.
 *
 * - Coral bleaching: desaturates coral meshes + white tint
 * - Temperature shifts: warm/cool ambient light color
 * - Algae bloom: green fog tint
 * - Reef health bar: top-right indicator
 */

import * as THREE from 'three';

const _hsl = {};

export class EnvEffects {
  constructor(scene, ambient, hemi) {
    this._scene = scene;
    this._ambient = ambient;
    this._hemi = hemi;

    // Store original light colors for blending
    this._ambientBaseColor = ambient.color.clone();
    this._hemiSkyBase = hemi.color.clone();
    this._hemiGroundBase = hemi.groundColor.clone();

    // Fog reference (added dynamically for algae bloom)
    this._fog = null;

    // Health bar DOM
    this._healthBar = null;
    this._eventLabel = null;
    this._container = null;
    this._visible = false;

    // Coral groups for bleaching effect
    this._coralGroups = [];

    // Current env state cache
    this._lastEnv = null;
  }

  /** Register coral creature groups for bleaching desaturation */
  addCoralGroup(group) {
    this._coralGroups.push(group);
  }

  create() {
    this._container = document.createElement('div');
    this._container.id = 'evo-env-hud';
    this._container.innerHTML = `
      <style>
        #evo-env-hud {
          position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
          z-index: 510; display: none; align-items: center; gap: 10px;
          font-family: 'Courier New', monospace; font-size: 11px;
          background: rgba(5, 10, 20, 0.8); padding: 4px 12px;
          border: 1px solid #00ff8833; border-radius: 4px;
          backdrop-filter: blur(4px);
        }
        #evo-env-hud.visible { display: flex; }
        #env-health-label { color: #88aabb; }
        #env-health-bar-bg {
          width: 80px; height: 8px; background: #0d1a2a;
          border: 1px solid #00ff8833; border-radius: 3px;
          overflow: hidden;
        }
        #env-health-bar {
          height: 100%; background: #00ff88;
          transition: width 0.3s, background 0.3s;
        }
        #env-event-label {
          color: #ffcc44; font-weight: bold; font-size: 10px;
          min-width: 80px; text-align: center;
        }
        #env-temp-indicator {
          width: 12px; height: 12px; border-radius: 50%;
          border: 1px solid #ffffff33; transition: background 0.3s;
        }
      </style>
      <span id="env-health-label">REEF</span>
      <div id="env-health-bar-bg">
        <div id="env-health-bar"></div>
      </div>
      <span id="env-event-label"></span>
      <div id="env-temp-indicator" title="Temperature"></div>
    `;
    document.body.appendChild(this._container);

    this._healthBar = document.getElementById('env-health-bar');
    this._eventLabel = document.getElementById('env-event-label');
  }

  show() {
    this._visible = true;
    this._container.classList.add('visible');
  }

  hide() {
    this._visible = false;
    this._container.classList.remove('visible');
  }

  /**
   * Update environment visual effects based on current env state.
   * @param {{ coralHealth: number, temperature: number, algaeBloom: number, activeEvent: string|null }} envState
   */
  update(envState) {
    if (!envState) return;
    this._lastEnv = envState;

    // --- Reef health bar ---
    if (this._healthBar) {
      const healthPct = (envState.coralHealth * 100).toFixed(0);
      this._healthBar.style.width = `${healthPct}%`;

      if (envState.coralHealth > 0.7) {
        this._healthBar.style.background = '#00ff88';
      } else if (envState.coralHealth > 0.4) {
        this._healthBar.style.background = '#ffcc44';
      } else {
        this._healthBar.style.background = '#ff4444';
      }
    }

    // --- Event label ---
    if (this._eventLabel) {
      this._eventLabel.textContent = envState.activeEvent || '';
    }

    // --- Temperature indicator ---
    const tempEl = document.getElementById('env-temp-indicator');
    if (tempEl) {
      // 0 = cold blue, 0.5 = neutral, 1 = hot red
      const t = envState.temperature;
      if (t < 0.35) {
        tempEl.style.background = '#4488ff';
      } else if (t > 0.65) {
        tempEl.style.background = '#ff6644';
      } else {
        tempEl.style.background = '#88aacc';
      }
    }

    // --- Temperature shift: ambient light color ---
    this._applyTemperatureShift(envState.temperature);

    // --- Algae bloom: green fog tint ---
    this._applyAlgaeBloom(envState.algaeBloom);

    // --- Coral bleaching: desaturate coral meshes ---
    this._applyCoralBleaching(envState.coralHealth);
  }

  _applyTemperatureShift(temperature) {
    // Blend ambient light: cold = bluer, hot = warmer/redder
    const warmth = (temperature - 0.5) * 2; // -1 to 1

    const targetColor = this._ambientBaseColor.clone();
    targetColor.getHSL(_hsl);

    if (warmth > 0) {
      // Warm: shift toward orange
      _hsl.h = THREE.MathUtils.lerp(_hsl.h, 0.08, warmth * 0.3);
      _hsl.s = Math.min(1, _hsl.s + warmth * 0.1);
    } else {
      // Cool: shift toward blue
      _hsl.h = THREE.MathUtils.lerp(_hsl.h, 0.6, Math.abs(warmth) * 0.3);
      _hsl.s = Math.min(1, _hsl.s + Math.abs(warmth) * 0.1);
    }

    this._ambient.color.setHSL(_hsl.h, _hsl.s, _hsl.l);
  }

  _applyAlgaeBloom(bloomIntensity) {
    if (bloomIntensity > 0.1) {
      // Add green-tinted fog
      if (!this._fog) {
        this._fog = new THREE.FogExp2(0x1a3a1a, 0);
        this._scene.fog = this._fog;
      }
      this._fog.density = bloomIntensity * 0.015;
      // Green tint proportional to bloom
      const g = Math.floor(0x1a + bloomIntensity * 0x40);
      this._fog.color.setHex((0x1a << 16) | (g << 8) | 0x1a);
    } else if (this._fog) {
      this._fog.density = 0;
      this._scene.fog = null;
      this._fog = null;
    }
  }

  _applyCoralBleaching(coralHealth) {
    // Desaturate coral meshes when health is low
    for (const group of this._coralGroups) {
      group.traverse((child) => {
        if (!child.isMesh || !child.material || !child.material.color) return;

        const mat = child.material;
        mat.color.getHSL(_hsl);

        if (coralHealth < 0.8) {
          // Desaturate + whiten proportional to bleaching
          const bleachFactor = (0.8 - coralHealth) / 0.3; // 0-1
          _hsl.s *= (1 - bleachFactor * 0.7);
          _hsl.l = THREE.MathUtils.lerp(_hsl.l, 0.85, bleachFactor * 0.4);
          mat.color.setHSL(_hsl.h, _hsl.s, _hsl.l);
        }
      });
    }
  }
}
