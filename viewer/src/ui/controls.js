/**
 * Speed Controls — Pause/1x/10x/100x buttons with keyboard shortcuts.
 *
 * Space: toggle pause
 * 1: 1x speed
 * 2: 10x speed
 * 3: 100x speed
 */

const SPEED_OPTIONS = [
  { label: 'Pause', value: 0, key: ' ' },
  { label: '1x', value: 1, key: '1' },
  { label: '10x', value: 10, key: '2' },
  { label: '100x', value: 100, key: '3' },
];

export class SpeedControls {
  constructor() {
    this._container = null;
    this._buttons = [];
    this._speed = 1;
    this._prevSpeed = 1; // for toggle pause
    this._onChange = null;
    this._visible = false;
  }

  getSpeed() { return this._speed; }

  /** Set callback for speed changes */
  onChange(fn) { this._onChange = fn; }

  create() {
    this._container = document.createElement('div');
    this._container.id = 'evo-speed-controls';
    this._container.innerHTML = `
      <style>
        #evo-speed-controls {
          position: fixed; bottom: 62px; left: 50%; transform: translateX(-50%);
          z-index: 510; display: none; gap: 4px; align-items: center;
          font-family: 'Courier New', monospace;
          background: rgba(5, 10, 20, 0.85); padding: 4px 8px;
          border: 1px solid #00ff8844; border-radius: 4px;
          backdrop-filter: blur(4px);
        }
        #evo-speed-controls.visible { display: flex; }
        .evo-speed-btn {
          background: #0d1a2a; color: #88aabb; border: 1px solid #00ff8833;
          padding: 3px 10px; font-family: inherit; font-size: 11px;
          cursor: pointer; border-radius: 3px; transition: all 0.15s;
        }
        .evo-speed-btn:hover { background: #1a2e3e; color: #00ff88; }
        .evo-speed-btn.active {
          background: #00ff8822; color: #00ff88; border-color: #00ff88;
          font-weight: bold;
        }
        .evo-speed-hint {
          font-size: 9px; color: #556677; margin-left: 6px;
        }
      </style>
    `;

    for (const opt of SPEED_OPTIONS) {
      const btn = document.createElement('button');
      btn.className = 'evo-speed-btn';
      btn.textContent = opt.label;
      btn.dataset.speed = opt.value;
      btn.addEventListener('click', () => this._setSpeed(opt.value));
      this._container.appendChild(btn);
      this._buttons.push(btn);
    }

    const hint = document.createElement('span');
    hint.className = 'evo-speed-hint';
    hint.textContent = 'Space/1/2/3';
    this._container.appendChild(hint);

    document.body.appendChild(this._container);
    this._updateActive();

    // Keyboard shortcuts — listen on window, only when controls are visible
    window.addEventListener('keydown', (e) => {
      if (!this._visible) return;
      // Don't capture if typing in an input
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

      if (e.key === ' ') {
        e.preventDefault();
        this._togglePause();
      } else if (e.key === '1') {
        this._setSpeed(1);
      } else if (e.key === '2') {
        this._setSpeed(10);
      } else if (e.key === '3') {
        this._setSpeed(100);
      }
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

  _togglePause() {
    if (this._speed === 0) {
      this._setSpeed(this._prevSpeed || 1);
    } else {
      this._prevSpeed = this._speed;
      this._setSpeed(0);
    }
  }

  _setSpeed(value) {
    if (value !== 0) this._prevSpeed = value;
    this._speed = value;
    this._updateActive();
    if (this._onChange) this._onChange(value);
  }

  _updateActive() {
    for (const btn of this._buttons) {
      const btnSpeed = Number(btn.dataset.speed);
      btn.classList.toggle('active', btnSpeed === this._speed);
    }
  }
}
