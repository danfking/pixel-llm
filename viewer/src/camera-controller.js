import * as THREE from 'three';

/**
 * First-person camera controller with pointer lock.
 * WASD movement, mouse look, shift for sprint.
 */
export class CameraController {
  constructor(camera, canvas) {
    this._camera = camera;
    this._canvas = canvas;
    this.active = false;
    this.locked = false;

    this._yaw = 0;
    this._pitch = 0;
    this._keys = {};
    this._speed = 8;
    this._sensitivity = 0.002;

    this._euler = new THREE.Euler(0, 0, 0, 'YXZ');
    this._direction = new THREE.Vector3();

    window.addEventListener('keydown', (e) => { this._keys[e.code] = true; });
    window.addEventListener('keyup', (e) => { this._keys[e.code] = false; });
    canvas.addEventListener('mousemove', (e) => this._onMouseMove(e));
  }

  _onMouseMove(e) {
    if (!this.active || !this.locked) return;
    this._yaw -= e.movementX * this._sensitivity;
    this._pitch -= e.movementY * this._sensitivity;
    this._pitch = Math.max(-Math.PI * 85 / 180, Math.min(Math.PI * 85 / 180, this._pitch));
  }

  update(dt) {
    if (!this.active) return;

    // Apply rotation
    this._euler.set(this._pitch, this._yaw, 0, 'YXZ');
    this._camera.quaternion.setFromEuler(this._euler);

    // Movement
    const speed = this._keys['ShiftLeft'] || this._keys['ShiftRight']
      ? this._speed * 2
      : this._speed;

    this._direction.set(0, 0, 0);

    if (this._keys['KeyW'] || this._keys['ArrowUp']) this._direction.z -= 1;
    if (this._keys['KeyS'] || this._keys['ArrowDown']) this._direction.z += 1;
    if (this._keys['KeyA'] || this._keys['ArrowLeft']) this._direction.x -= 1;
    if (this._keys['KeyD'] || this._keys['ArrowRight']) this._direction.x += 1;

    if (this._direction.lengthSq() > 0) {
      this._direction.normalize();
      this._direction.applyQuaternion(this._camera.quaternion);
      this._camera.position.addScaledVector(this._direction, speed * dt);
    }

    // Vertical movement
    if (this._keys['Space']) this._camera.position.y += speed * dt;
    if (this._keys['KeyC']) this._camera.position.y -= speed * dt;
  }
}
