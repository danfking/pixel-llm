/**
 * EventLog — scrolling natural language log of ecosystem events.
 * Togglable with 'E' key. Right-aligned panel below NEAT panel.
 */

const MAX_ENTRIES = 50;

export class EventLog {
  constructor() {
    this._entries = [];
    this._container = null;
    this._list = null;
    this._visible = true;
    this._generation = 0;
  }

  /** Set current generation for log prefix */
  setGeneration(gen) { this._generation = gen; }

  create() {
    this._container = document.createElement('div');
    this._container.id = 'event-log';
    this._container.innerHTML = `
      <style>
        #event-log {
          position: fixed; right: 10px; top: 340px; z-index: 550;
          width: 260px; max-height: 240px; overflow-y: auto;
          background: rgba(5, 10, 20, 0.8);
          border: 1px solid #00ff8833; border-radius: 6px;
          padding: 8px 10px;
          font-family: 'Courier New', monospace; font-size: 10px;
          color: #88bbaa; line-height: 1.5;
          pointer-events: auto; user-select: text;
          backdrop-filter: blur(4px);
          scrollbar-width: thin;
          scrollbar-color: #00ff8833 transparent;
        }
        #event-log.hidden { display: none; }
        #event-log .ev-title {
          color: #00ccff; font-size: 11px; font-weight: bold;
          margin-bottom: 4px; border-bottom: 1px solid #00ff8822;
          padding-bottom: 3px;
        }
        #event-log .ev-entry { margin: 2px 0; opacity: 1; transition: opacity 0.5s; }
        #event-log .ev-entry.old { opacity: 0.5; }
        #event-log .ev-gen { color: #556677; }
        #event-log .ev-event { color: #ffcc44; }
        #event-log .ev-birth { color: #66ff99; }
        #event-log .ev-death { color: #ff6666; }
        #event-log .ev-evolve { color: #cc88ff; }
        #event-log .ev-hunt { color: #ff8844; }
      </style>
      <div class="ev-title">Ecosystem Log (E)</div>
    `;

    this._list = document.createElement('div');
    this._container.appendChild(this._list);
    document.body.appendChild(this._container);

    // Toggle with E key
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'e' || e.key === 'E') {
        this._visible = !this._visible;
        this._container.classList.toggle('hidden', !this._visible);
      }
    });
  }

  /**
   * Add a message to the log.
   * @param {string} message - plain text message
   * @param {string} [type] - 'event'|'birth'|'death'|'evolve'|'hunt' for color coding
   */
  add(message, type = '') {
    const entry = document.createElement('div');
    entry.className = 'ev-entry';

    const genSpan = this._generation > 0
      ? `<span class="ev-gen">[Gen ${this._generation}]</span> `
      : '';

    const cssClass = type ? `ev-${type}` : '';
    entry.innerHTML = `${genSpan}<span class="${cssClass}">${message}</span>`;

    this._entries.push(entry);
    this._list.appendChild(entry);

    // Trim old entries
    while (this._entries.length > MAX_ENTRIES) {
      const old = this._entries.shift();
      old.remove();
    }

    // Fade older entries
    const count = this._entries.length;
    for (let i = 0; i < count; i++) {
      if (i < count - 10) {
        this._entries[i].classList.add('old');
      } else {
        this._entries[i].classList.remove('old');
      }
    }

    // Auto-scroll
    this._container.scrollTop = this._container.scrollHeight;
  }

  show() { this._visible = true; this._container.classList.remove('hidden'); }
  hide() { this._visible = false; this._container.classList.add('hidden'); }
}
