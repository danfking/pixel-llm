/**
 * Lineage Panel — L key toggle, ancestry visualization, trait change indicators.
 * Shows creature family tree with generation markers and trait deltas.
 */

import { getGenerationHistory } from '../evolution/evolve-runner.js';

export class LineagePanel {
  constructor() {
    this._container = null;
    this._content = null;
    this._visible = false;
    this._selectedCreature = null; // agent reference for closest creature
    this._agentRecords = null;     // Map reference from evolve-runner
  }

  /** Provide the agentRecords map from evolve-runner */
  setRecords(records) {
    this._agentRecords = records;
  }

  create() {
    this._container = document.createElement('div');
    this._container.id = 'evo-lineage';
    this._container.innerHTML = `
      <style>
        #evo-lineage {
          position: fixed; top: 60px; left: 10px; width: 280px;
          max-height: calc(100vh - 140px); overflow-y: auto;
          background: rgba(5, 10, 20, 0.9); border: 1px solid #00ccff44;
          border-radius: 6px; padding: 12px;
          z-index: 550; display: none;
          font-family: 'Courier New', monospace; font-size: 11px;
          color: #b0ddee;
          backdrop-filter: blur(6px);
        }
        #evo-lineage.visible { display: block; }
        #evo-lineage h4 {
          margin: 0 0 8px; color: #00ccff; font-size: 12px;
          border-bottom: 1px solid #00ccff33; padding-bottom: 4px;
        }
        .lineage-row {
          display: flex; align-items: center; gap: 6px;
          padding: 3px 0; border-bottom: 1px solid #ffffff08;
        }
        .lineage-gen { color: #556677; min-width: 36px; text-align: right; }
        .lineage-cat { color: #00ff88; min-width: 60px; }
        .lineage-traits { display: flex; gap: 3px; flex: 1; }
        .trait-bar {
          height: 8px; border-radius: 2px; min-width: 2px;
          position: relative;
        }
        .trait-bar.speed { background: #ff884488; }
        .trait-bar.camo { background: #44ff8888; }
        .trait-bar.size { background: #4488ff88; }
        .trait-delta { font-size: 9px; margin-left: 2px; }
        .trait-delta.up { color: #00ff88; }
        .trait-delta.down { color: #ff6666; }
        .lineage-empty { color: #445566; font-style: italic; padding: 8px 0; }
        .lineage-id { color: #778899; font-size: 9px; }
        .lineage-fitness { color: #ffcc00; min-width: 40px; text-align: right; }
        .lineage-hint {
          font-size: 9px; color: #445566; margin-top: 6px;
          text-align: center;
        }
      </style>
      <h4>LINEAGE</h4>
      <div id="lineage-content"></div>
      <div class="lineage-hint">Press L to toggle</div>
    `;
    document.body.appendChild(this._container);
    this._content = document.getElementById('lineage-content');

    // L key toggle
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'l' || e.key === 'L') {
        this.toggle();
      }
    });
  }

  toggle() {
    this._visible = !this._visible;
    this._container.classList.toggle('visible', this._visible);
    if (this._visible) this._render();
  }

  show() {
    this._visible = true;
    this._container.classList.add('visible');
    this._render();
  }

  hide() {
    this._visible = false;
    this._container.classList.remove('visible');
  }

  /** Update the selected creature (called from proximity label system) */
  setSelectedCreature(agent) {
    this._selectedCreature = agent;
    if (this._visible) this._render();
  }

  _render() {
    if (!this._content) return;

    // If we have a selected creature, show its lineage
    if (this._selectedCreature && this._agentRecords) {
      const record = this._agentRecords.get(this._selectedCreature);
      if (record) {
        this._renderCreatureLineage(record);
        return;
      }
    }

    // Otherwise show population overview from generation history
    this._renderPopulationOverview();
  }

  _renderCreatureLineage(record) {
    const history = getGenerationHistory();
    let html = `
      <div class="lineage-row">
        <span class="lineage-cat">${record.category}</span>
        <span class="lineage-id">#${record.id}</span>
        <span class="lineage-fitness">F:${record.fitness.toFixed(1)}</span>
      </div>
    `;

    // Show current traits
    html += this._renderTraitBars(record.traits, null);

    // Show parent info if available
    if (record.parentIds && record.parentIds.length > 0) {
      html += `<div style="color: #556677; margin: 6px 0 2px; font-size: 10px;">Parents: ${record.parentIds.map(id => '#' + id).join(', ')}</div>`;
    }

    // Show generation snapshots for this creature's category
    if (history.length > 0) {
      html += `<div style="color: #556677; margin: 8px 0 4px; font-size: 10px;">Category History:</div>`;
      const lastSnapshots = history.slice(-6);
      let prevTraits = null;

      for (const snap of lastSnapshots) {
        const catCreatures = snap.creatures.filter(c => c.category === record.category);
        if (catCreatures.length === 0) continue;

        // Average traits across category
        const avgTraits = { speed: 0, camouflage: 0, size: 0, pattern: 0 };
        let count = 0;
        for (const c of catCreatures) {
          if (c.traits) {
            avgTraits.speed += c.traits.speed;
            avgTraits.camouflage += c.traits.camouflage;
            avgTraits.size += c.traits.size;
            avgTraits.pattern += c.traits.pattern;
            count++;
          }
        }
        if (count > 0) {
          avgTraits.speed /= count;
          avgTraits.camouflage /= count;
          avgTraits.size /= count;
          avgTraits.pattern /= count;
        }

        const avgFitness = catCreatures.reduce((s, c) => s + (c.fitness || 0), 0) / catCreatures.length;

        html += `<div class="lineage-row">`;
        html += `<span class="lineage-gen">G${snap.gen}</span>`;
        html += this._renderTraitBarsInline(avgTraits, prevTraits);
        html += `<span class="lineage-fitness">${avgFitness.toFixed(1)}</span>`;
        html += `</div>`;

        prevTraits = avgTraits;
      }
    }

    this._content.innerHTML = html;
  }

  _renderPopulationOverview() {
    const history = getGenerationHistory();
    if (history.length === 0) {
      this._content.innerHTML = '<div class="lineage-empty">No evolution data yet. Start evolving to see lineage.</div>';
      return;
    }

    let html = '';
    const categories = ['Fish', 'Invertebrate', 'Predator', 'Coral'];
    const lastSnapshots = history.slice(-8);

    for (const cat of categories) {
      html += `<div style="color: #00ccff; margin: 6px 0 2px; font-size: 10px;">${cat}</div>`;
      let prevTraits = null;

      for (const snap of lastSnapshots) {
        const catCreatures = snap.creatures.filter(c => c.category === cat);
        if (catCreatures.length === 0) continue;

        const avgTraits = { speed: 0, camouflage: 0, size: 0 };
        let count = 0;
        for (const c of catCreatures) {
          if (c.traits) {
            avgTraits.speed += c.traits.speed;
            avgTraits.camouflage += c.traits.camouflage;
            avgTraits.size += c.traits.size;
            count++;
          }
        }
        if (count > 0) {
          avgTraits.speed /= count;
          avgTraits.camouflage /= count;
          avgTraits.size /= count;
        }

        html += `<div class="lineage-row">`;
        html += `<span class="lineage-gen">G${snap.gen}</span>`;
        html += this._renderTraitBarsInline(avgTraits, prevTraits);
        html += `</div>`;

        prevTraits = avgTraits;
      }
    }

    this._content.innerHTML = html;
  }

  _renderTraitBars(traits, prevTraits) {
    if (!traits) return '';
    const items = [
      { key: 'speed', label: 'SPD', color: '#ff8844' },
      { key: 'camouflage', label: 'CAM', color: '#44ff88' },
      { key: 'size', label: 'SIZ', color: '#4488ff' },
    ];

    let html = '<div style="margin: 4px 0;">';
    for (const item of items) {
      const val = traits[item.key] || 0;
      const pct = (val * 100).toFixed(0);
      let deltaHtml = '';
      if (prevTraits) {
        const diff = val - (prevTraits[item.key] || 0);
        if (Math.abs(diff) > 0.01) {
          const cls = diff > 0 ? 'up' : 'down';
          const sign = diff > 0 ? '+' : '';
          deltaHtml = `<span class="trait-delta ${cls}">${sign}${(diff * 100).toFixed(0)}%</span>`;
        }
      }
      html += `<div style="display: flex; align-items: center; gap: 4px; margin: 2px 0;">`;
      html += `<span style="color: ${item.color}; min-width: 28px; font-size: 9px;">${item.label}</span>`;
      html += `<div style="flex: 1; background: #0d1a2a; height: 6px; border-radius: 2px;">`;
      html += `<div style="width: ${pct}%; height: 100%; background: ${item.color}88; border-radius: 2px;"></div>`;
      html += `</div>`;
      html += `<span style="font-size: 9px; color: #88aabb; min-width: 28px;">${pct}%</span>`;
      html += deltaHtml;
      html += `</div>`;
    }
    html += '</div>';
    return html;
  }

  _renderTraitBarsInline(traits, prevTraits) {
    if (!traits) return '';
    const items = [
      { key: 'speed', cls: 'speed' },
      { key: 'camouflage', cls: 'camo' },
      { key: 'size', cls: 'size' },
    ];

    let html = '<span class="lineage-traits">';
    for (const item of items) {
      const val = traits[item.key] || 0;
      const w = Math.max(2, Math.round(val * 40));
      html += `<span class="trait-bar ${item.cls}" style="width: ${w}px;" title="${item.key}: ${(val * 100).toFixed(0)}%"></span>`;

      if (prevTraits) {
        const diff = val - (prevTraits[item.key] || 0);
        if (Math.abs(diff) > 0.02) {
          const cls = diff > 0 ? 'up' : 'down';
          const arrow = diff > 0 ? '+' : '-';
          html += `<span class="trait-delta ${cls}">${arrow}</span>`;
        }
      }
    }
    html += '</span>';
    return html;
  }
}
